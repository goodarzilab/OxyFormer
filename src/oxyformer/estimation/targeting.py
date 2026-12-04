"""Pooled scalar CV-TMLE on frozen OOF predictions (plan section 4.4).

No model or optimizer enters this module. Outcomes are already on the declared
endpoint scale; for Poisson they are rates Y*=D/N, never counts. Population
exposure N and target mass w remain separate. All arithmetic is FP64.
"""
from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from oxyformer.contracts import Estimate, EstimandSpec, OOFNuisances, SplitManifest
from oxyformer.data.loaders import LoadedData, join_outcomes
from oxyformer.design.policies import ShiftOrStayPolicy, fp64_vector, origin_weights
from oxyformer.estimation.influence import normalized_weights
from oxyformer.provenance import require


@dataclass(frozen=True)
class Fluctuation:
    """Numerical result for one endpoint/seed, in the input observation order.

    ``moment`` is sum(w*r*(Y-mu*))/W, the negative loss derivative.
    ``score_gap`` is the corrected-score mean minus the plug-in contrast.
    Both should vanish, and sum(influence) equals score_gap up to rounding.
    Infinite epsilon denotes a documented Bernoulli/Poisson boundary optimum;
    zero ratios keep their initial prediction in that limit.
    """
    epsilon: float
    mu_a: tuple[float, ...]
    mu_d: tuple[float, ...]
    value: float
    scores: tuple[float, ...]
    influence: tuple[float, ...]
    moment: float
    score_gap: float
    iterations: int
    status: str


@dataclass(frozen=True)
class TargetingResult:
    estimate: Estimate
    # Seed labels are explicit; diagnostics never imply additional observations.
    by_seed: tuple[tuple[int, Fluctuation], ...]


def _inputs(mu, ratios, outcomes, weights, likelihood, population):
    require(likelihood in ("identity", "logistic", "poisson"), "unknown likelihood")
    mu = fp64_vector(mu, "mu_a")
    r = fp64_vector(ratios, "r_a", len(mu))
    y = fp64_vector(outcomes, "outcomes", len(mu))
    q = normalized_weights(weights, len(mu))
    require(bool((r >= 0).all()), "negative density ratio")
    if likelihood == "logistic":
        require(bool(((mu > 0) & (mu < 1)).all()), "logistic initial means must lie in (0,1)")
        require(bool(((y == 0) | (y == 1)).all()), "binary outcomes must be 0 or 1")
    if likelihood == "poisson":
        require(bool((mu > 0).all()) and bool((y >= 0).all()), "positive rates and nonnegative outcomes required")
        require(population is not None, "Poisson population exposure required separately from target weights")
        n = fp64_vector(population, "population exposure", len(mu))
        require(bool((n > 0).all()), "population exposure must be positive")
    else:
        require(population is None, "population exposure is only used with Poisson rates")
    return mu, r, y, q


def logistic_residual(outcomes, eta):
    """``y - expit(eta)`` as ``y expit(-eta) - (1 - y) expit(eta)``: exact near both ends of (0, 1).

    ``1 - expit(eta)`` rounds to 0.0 once ``expit(eta) > 1 - 2^-54`` (``eta > ~37``), which makes a
    logistic score discontinuous and its value lose every term with ``y = 1``.
    """
    return outcomes * expit(-eta) - (1.0 - outcomes) * expit(eta)


def logistic_slope(eta):
    """``d expit / d eta = expit(eta) expit(-eta)`` (never ``p (1 - p)``, which is 0 once ``p`` rounds to 1)."""
    return expit(eta) * expit(-eta)


def _residual(y, mu, ratio, epsilon, likelihood):
    """``y - mu*`` with ``mu* = link^{-1}(link(mu) + epsilon ratio)``; logistic via :func:`logistic_residual`."""
    if likelihood == "logistic" and np.isfinite(epsilon):
        return logistic_residual(y, logit(mu) + epsilon * ratio)
    return y - _updated(mu, ratio, epsilon, likelihood)


def _updated(mu, ratio, epsilon, likelihood):
    if likelihood == "identity":
        return mu + epsilon * ratio
    if np.isinf(epsilon):
        result = mu.copy()
        result[ratio > 0] = 0.0 if epsilon < 0 else 1.0
        return result
    eta = (logit(mu) if likelihood == "logistic" else np.log(mu)) + epsilon * ratio
    with np.errstate(over="ignore", under="ignore"):
        return expit(eta) if likelihood == "logistic" else np.exp(eta)


def fluctuation_loss(epsilon, mu_a, r_a, outcomes, weights, likelihood, *, population=None):
    """Weighted proper loss / W, omitting constants independent of epsilon.

    Identity uses half squared error; logistic uses Bernoulli cross entropy.
    For Poisson, (w/N)*ell(D,N*lambda), D=N*Y*, reduces to
    w*(lambda-Y*log(lambda)) plus epsilon-independent offset/factorial terms.
    N is validated separately and never substituted for w or multiplied into it.
    Initial rate predictions and Y* must use the same per-person exposure unit.
    """
    require(np.isfinite(epsilon), "loss evaluation requires finite epsilon")
    mu, r, y, q = _inputs(mu_a, r_a, outcomes, weights, likelihood, population)
    active = q > 0
    mu, r, y, q = mu[active], r[active], y[active], q[active]
    if likelihood == "identity":
        loss = 0.5 * (y - mu - epsilon * r)**2
    else:
        eta = (logit(mu) if likelihood == "logistic" else np.log(mu)) + epsilon * r
        loss = (np.logaddexp(0, eta) if likelihood == "logistic" else np.exp(eta)) - y * eta
    return float(q @ loss)


def fit_fluctuation(mu_a, mu_d, r_a, r_d, outcomes, weights, likelihood, *,
                    population=None, identity=False, tolerance=1e-10) -> Fluctuation:
    """Solve one pooled moment, then evaluate with the *shifted* clever covariate.

    The tolerance is relative to max(1, weighted absolute r*Y and r*mu*).
    A finite optimizer is never fabricated for a boundary optimum. A flat loss
    (all positive-mass factual ratios zero) retains epsilon=0 and is flagged.
    Identity is a property of the frozen policy, not the observed moved fraction.
    """
    # Identity contrasts are known without fitting a likelihood, including at
    # saturated initial means where a finite logit would be unavailable.
    if identity:
        mu = fp64_vector(mu_a, "mu_a")
        for values, name in ((mu_d, "mu_d"), (r_a, "r_a"), (r_d, "r_d"), (outcomes, "outcomes")):
            fp64_vector(values, name, len(mu))
        origin_weights(weights, len(mu))
        zero = (0.0,) * len(mu)
        return Fluctuation(0.0, tuple(mu), tuple(mu), 0.0, zero, zero, 0.0, 0.0, 0, "identity")
    mu, r, y, q = _inputs(mu_a, r_a, outcomes, weights, likelihood, population)
    md = fp64_vector(mu_d, "mu_d", len(mu))
    rd = fp64_vector(r_d, "r_d", len(mu))
    require(bool((rd >= 0).all()), "negative shifted density ratio")
    require(np.isfinite(tolerance) and 0 < tolerance < 1, "invalid targeting tolerance")
    if likelihood == "logistic":
        require(bool(((md > 0) & (md < 1)).all()), "logistic shifted means must lie in (0,1)")
    if likelihood == "poisson":
        require(bool((md > 0).all()), "positive shifted rates required")
    active = (q > 0) & (r > 0)
    iterations, status = 0, "converged"
    # Scale the scalar optimization coordinate to avoid squaring large ratios.
    scale = float(r[active].max()) if active.any() else 1.0
    h = r[active] / scale
    qa, ya, ma = q[active], y[active], mu[active]

    def moment(t):
        return float((qa * h) @ _residual(ya, ma, h, t, likelihood))

    if not active.any():
        epsilon, status = 0.0, "flat"
    elif likelihood == "identity":
        epsilon = float(((qa * h) @ (ya - ma)) / ((qa * h) @ h) / scale)
    elif np.all(ya == 0):
        epsilon, status = -np.inf, "boundary"
    elif likelihood == "logistic" and np.all(ya == 1):
        epsilon, status = np.inf, "boundary"
    elif moment(0.0) == 0:
        epsilon = 0.0
    else:
        # The residual moment is monotone decreasing. Bracket the global optimum.
        lo, hi = -1.0, 1.0
        for _ in range(1024):
            if moment(lo) >= 0 and moment(hi) <= 0:
                break
            if moment(lo) < 0:
                lo *= 2
            if moment(hi) > 0:
                hi *= 2
        else:
            raise ValueError("could not bracket targeting moment")
        root, info = brentq(moment, lo, hi, xtol=1e-13, rtol=1e-14, maxiter=1000, full_output=True)
        epsilon, iterations = root / scale, info.iterations
    factual = _updated(mu, r, epsilon, likelihood)
    shifted = _updated(md, rd, epsilon, likelihood)
    require(bool(np.isfinite(factual).all() & np.isfinite(shifted).all()), "nonfinite targeted predictions")
    # Stable residuals (logistic: y expit(-eta) - (1 - y) expit(eta)) in the moment, the correction and the value.
    correction = r * _residual(y, mu, r, epsilon, likelihood)
    contrast = -_residual(y, md, rd, epsilon, likelihood)           # mu_d* - Y
    value = float(q @ contrast)
    scores = contrast + correction
    influence = q * (scores - value)
    residual = float(q @ correction)
    size = max(1.0, float(q @ (r * np.abs(y))), float(q @ (r * np.abs(factual))))
    require(abs(residual) <= tolerance * size, "targeting residual exceeds tolerance")
    require(np.isfinite(value) and bool(np.isfinite(scores).all() & np.isfinite(influence).all()),
            "nonfinite targeted scores")
    return Fluctuation(float(epsilon), tuple(factual), tuple(shifted), value,
                       tuple(scores), tuple(influence), residual, float(q @ scores - value),
                       iterations, status)


def logistic_boundary_ratio(num_coef, num_base, num_rate, den_coef, den_base, den_rate, direction):
    """Exact limit of ``sum c p_i'(eps) / sum c' p_j'(eps)`` as ``eps -> direction * inf`` (logistic).

    Each term is ``p(eps) = expit(logit(base) + eps * rate)`` with ``rate > 0`` and
    ``p' = p (1 - p)``. As ``eps -> -inf``, ``p (1 - p) ~ odds(base) exp(eps rate)``; as
    ``eps -> +inf``, ``~ exp(-eps rate) / odds(base)``. Only the terms with the smallest rate
    survive: the limit is ``sum_{rate = m} c t / sum_{rate = m'} c' t'`` when the two smallest
    rates agree (``t = odds`` or ``1 / odds``), ``0`` when the numerator decays faster and
    ``inf`` when it decays more slowly. Terms with a zero coefficient or rate are ignored;
    an empty numerator gives ``0`` and an empty denominator ``1`` (no correction to scale).
    """
    def leading(coef, base, rate):
        coef, base, rate = (np.asarray(v, dtype=np.float64) for v in (coef, base, rate))
        live = (coef > 0) & (rate > 0)
        if not live.any():
            return None, 0.0
        odds = base[live] / (1.0 - base[live])
        t = odds if direction < 0 else 1.0 / odds
        m = float(rate[live].min())
        tie = rate[live] == m
        return m, float(coef[live][tie] @ t[tie])

    m_num, s_num = leading(num_coef, num_base, num_rate)
    m_den, s_den = leading(den_coef, den_base, den_rate)
    if m_den is None:
        return 1.0
    if m_num is None or m_num > m_den:
        return 0.0
    return s_num / s_den if m_num == m_den else float("inf")


def fit_weighted_intercept(mu_a, mu_d, r_a, outcomes, weights, likelihood="logistic", *,
                           clip=1e-6, tolerance=1e-10, max_newton=100) -> Fluctuation:
    """Weighted-intercept TMLE fluctuation (Diaz et al. 2023, JASA; ``lmtp``).

    One intercept ``eps`` on the link scale is fitted by weighted regression of ``Y`` on
    the offset ``link(mu_a)`` with weights ``q * r_a``, i.e. it solves the score equation

        sum_i q_i r_a,i (Y_i - link^{-1}(link(mu_a,i) + eps)) = 0,

    and the targeted shifted means are ``mu_d* = link^{-1}(link(mu_d) + eps)``. The shifted
    ratio ``r_d`` is never evaluated, so no clever covariate is extrapolated off support,
    and the logistic update stays inside ``(0, 1)``. The value is ``sum q (mu_d* - Y)``
    (the same contrast as :func:`fit_fluctuation`).

    ``scores`` / ``influence`` are the exact linearisation of this estimator with the
    nuisances held fixed (implicit differentiation of the score equation):
    ``phi = (mu_d* - Y) + kappa_w r_a (Y - mu_a*)`` with
    ``kappa_w = sum q mu_d*' / sum q r_a mu_a*'`` (``mu' = 1`` for identity, ``mu (1 - mu)``
    for logistic), and ``influence = q (phi - value)``. Under the identity link
    ``kappa_w = 1 / sum q r_a``, which is the Hajek influence
    ``(mu_d - mu_a) + (r_a / r_bar)(Y - mu_a - eps) - (Y - mu_a)`` (centred); for a
    calibrated ratio ``kappa_w -> 1`` and ``phi`` is the efficient influence function. At a
    logistic boundary optimum ``mu (1 - mu)`` underflows, so ``kappa_w`` takes its exact limit
    (:func:`logistic_boundary_ratio`, every rate 1): ``sum q odds(mu_d) / sum q r_a odds(mu_a)`` as
    ``eps -> -inf`` and the same with ``1 / odds`` as ``eps -> +inf``, on the clipped inputs; it is
    the directional derivative towards a zero-weight row with the other outcome.

    ``likelihood='logistic'`` needs 0/1 outcomes; ``mu_a`` and ``mu_d`` are clipped into
    ``[clip, min(1 - clip, nextafter(1, 0))]`` before ``logit`` (``1 - clip`` rounds to 1.0 once
    ``clip < 2**-54``, and the upper end must stay below 1). The score residual is evaluated as
    ``y expit(-eta) - (1 - y) expit(eta)`` (the value's and scores' ``mu_d* - Y`` likewise) and
    ``mu*'`` as ``expit(eta) expit(-eta)``, never as
    ``y - expit(eta)`` or ``p (1 - p)``: near ``mu* = 1`` the complement ``1 - expit(eta)`` rounds to
    0.0 and would make the score discontinuous (with ``clip = 1e-17`` its root is lost). The root of
    the strictly decreasing score is
    found on the regression weights normalised to unit total, ``h = q r_a / sum q r_a``, so
    rescaling ``q r_a`` by any positive constant changes neither the optimum nor any stopping
    rule: Newton from ``eps = 0`` is accepted only when ``|sum h (Y - mu_a*)| <= 0.01 * tolerance *
    max(1, sum h |Y|, sum h |mu_a*|)`` (the final guard's own scale) and its own step has vanished
    (``|delta eps| <= 1e-10 max(1, |eps|)``, also scale-free); otherwise (or with
    ``max_newton=0``) Brent solves it on a doubling bracket. When every
    positive-mass outcome is 0 (or 1) the optimum is ``eps = -inf`` (``+inf``), reported as
    ``status='boundary'`` without a fabricated finite value. ``likelihood='identity'`` has
    the closed form ``eps = sum q r_a (Y - mu_a) / sum q r_a``, which makes the value
    exactly the Hajek one-step. A flat score (no positive-mass ratio) keeps ``eps = 0``.
    """
    require(likelihood in ("identity", "logistic"), "weighted-intercept TMLE supports identity or logistic")
    require(np.isfinite(clip) and 0 < clip < 0.5, "clip must lie in (0, 0.5)")
    require(np.isfinite(tolerance) and 0 < tolerance < 1, "invalid targeting tolerance")
    mu = fp64_vector(mu_a, "mu_a")
    md = fp64_vector(mu_d, "mu_d", len(mu))
    r = fp64_vector(r_a, "r_a", len(mu))
    y = fp64_vector(outcomes, "outcomes", len(mu))
    q = normalized_weights(weights, len(mu))
    require(bool((r >= 0).all()), "negative density ratio")
    if likelihood == "logistic":
        require(bool(((y == 0) | (y == 1)).all()), "binary outcomes must be 0 or 1")
        upper = min(1.0 - clip, float(np.nextafter(1.0, 0.0)))   # 1 - 1e-17 == 1.0 in float64: keep logit finite
        mu, md = np.clip(mu, clip, upper), np.clip(md, clip, upper)
    active = (q > 0) & (r > 0)
    total = float((q * r)[active].sum())
    h = q * r / total if total > 0 else q * r          # unit-total regression weights: scale-free stopping
    iterations, status = 0, "converged"

    def update(base, eps):
        if likelihood == "identity":
            return base + eps
        if np.isinf(eps):
            return np.full_like(base, 0.0 if eps < 0 else 1.0)
        return expit(logit(base) + eps)

    def score_residual(base, eps, yy):
        """``Y - mu*``; logistic: :func:`logistic_residual`, so ``1 - expit(eta)`` never rounds to 0."""
        if likelihood == "identity" or np.isinf(eps):
            return yy - update(base, eps)
        return logistic_residual(yy, logit(base) + eps)

    def derivative(base, eps):
        """``d mu* / d eps``: 1 (identity) or :func:`logistic_slope`, accurate at both ends of (0, 1)."""
        if likelihood == "identity":
            return np.ones_like(base)
        if np.isinf(eps):
            return np.zeros_like(base)
        return logistic_slope(logit(base) + eps)

    def moment(eps):
        return float(h[active] @ score_residual(mu[active], eps, y[active]))

    def guard(eps):
        """The acceptance quantities on unit-total weights: ``sum h (Y - mu_a*)`` and its scale."""
        factual = update(mu, eps)
        return (float(h @ score_residual(mu, eps, y)), max(1.0, float(h @ np.abs(y)), float(h @ np.abs(factual))))

    if not active.any():
        epsilon, status = 0.0, "flat"
    elif likelihood == "identity":
        epsilon = float(h[active] @ (y[active] - mu[active]) / h[active].sum())
    elif np.all(y[active] == 0):
        epsilon, status = -np.inf, "boundary"
    elif np.all(y[active] == 1):
        epsilon, status = np.inf, "boundary"
    else:
        epsilon, converged = 0.0, False
        iterations = 0                             # max_newton=0 skips Newton and goes straight to Brent
        for step_number in range(1, int(max_newton) + 1):
            iterations = step_number
            residual_now, size_now = guard(epsilon)
            slope = float(h[active] @ derivative(mu[active], epsilon))
            step = residual_now / slope if slope > 0 else float("nan")
            # Accept only at the root: a small residual *and* a vanishing Newton step (both invariant to
            # rescaling q r_a), so near-clip flat scores cannot stop far from the root Brent would find.
            if abs(residual_now) <= 0.01 * tolerance * size_now and (
                    residual_now == 0.0 or (np.isfinite(step) and abs(step) <= 1e-10 * max(1.0, abs(epsilon)))):
                converged = True
                break
            if not np.isfinite(step) or step == 0.0 or abs(step) > 50.0:
                break
            epsilon += step
        if converged:
            residual_now, size_now = guard(epsilon)
            converged = abs(residual_now) <= tolerance * size_now
        if not converged:
            lo, hi = -1.0, 1.0
            for _ in range(1024):
                if moment(lo) >= 0 and moment(hi) <= 0:
                    break
                if moment(lo) < 0:
                    lo *= 2
                if moment(hi) > 0:
                    hi *= 2
            else:
                raise ValueError("could not bracket the weighted-intercept score")
            epsilon, info = brentq(moment, lo, hi, xtol=1e-14, rtol=4 * np.finfo(float).eps, maxiter=1000,
                                   full_output=True)
            iterations += info.iterations
            status = "converged_brent"
    factual, shifted = update(mu, epsilon), update(md, epsilon)
    require(bool(np.isfinite(factual).all() & np.isfinite(shifted).all()), "nonfinite targeted predictions")
    correction = r * score_residual(mu, epsilon, y)
    contrast = -score_residual(md, epsilon, y)          # mu_d* - Y, as stably as the score residual
    value = float(q @ contrast)
    d_factual, d_shifted = derivative(mu, epsilon), derivative(md, epsilon)
    denominator = float(q @ (r * d_factual))
    # dvalue/deps over deps/dP: the exact linearisation; at a logistic boundary optimum its exact limit.
    if status == "boundary" and likelihood == "logistic":
        ones = np.ones_like(mu)
        kappa_w = logistic_boundary_ratio(q, md, ones, q * r, mu, ones, np.sign(epsilon))
    else:
        kappa_w = float(q @ d_shifted) / denominator if denominator > 0 else 1.0
    scores = contrast + kappa_w * correction
    influence = q * (scores - value)
    residual = float(q @ correction)
    if status not in ("boundary", "flat"):
        normalised, size = guard(epsilon)
        require(abs(normalised) <= tolerance * size, "targeting residual exceeds tolerance")
    return Fluctuation(float(epsilon), tuple(factual), tuple(shifted), value, tuple(scores), tuple(influence),
                       residual, float(q @ scores - value), int(iterations), status)


def fit_weighted_intercept_logistic(mu_a, mu_d, r_a, outcomes, weights, *, clip=1e-6,
                                    tolerance=1e-10) -> Fluctuation:
    """Bounded logistic weighted-intercept TMLE for binary endpoints (LBW, VLBW): :func:`fit_weighted_intercept`."""
    return fit_weighted_intercept(mu_a, mu_d, r_a, outcomes, weights, "logistic", clip=clip, tolerance=tolerance)


def cv_tmle(nuisances: OOFNuisances, outcomes: LoadedData, weights: Mapping[str, float],
            likelihood: str, spec: EstimandSpec, *, split: SplitManifest,
            policy: ShiftOrStayPolicy, population: Mapping[str, float] | None = None) -> TargetingResult:
    """Join labels once; pool folds within each seed; average by original ID.

    Returns the merged Estimate contract plus seed-specific numerical diagnostics.
    ``population`` is required only for rates, keyed by original ID. It declares
    exposure denominators for the already rate-scale LoadedData outcomes; it is
    not an outcome conversion. Endpoint adapters own the denominator validation.
    Scores are residual-corrected H*, while value is the requested plug-in
    contrast. Their numerical difference is retained in each seed's diagnostics.
    """
    spec.assert_compatible(nuisances.spec)
    require(spec.policy_id == policy.policy_id, "policy_id mismatch")
    require(split.level == "outer", "CV-TMLE requires outer held-out predictions")
    y = np.asarray(join_outcomes(nuisances, outcomes, split, spec), dtype=np.float64)
    ids = split.original_ids
    require(set(weights) == set(ids), "weight observation IDs mismatch")
    w = origin_weights([weights[oid] for oid in ids], len(ids))
    by_id = dict(zip(ids, w))
    require(all(by_id[oid] == weight for oid, weight in zip(nuisances.original_ids, nuisances.origin_weights)),
            "origin weight mismatch")
    if population is not None:
        require(set(population) == set(ids), "population observation IDs mismatch")
    rows = {(oid, seed): i for i, (oid, seed) in enumerate(zip(nuisances.original_ids, nuisances.seed_ids))}
    predictions = [np.asarray(getattr(nuisances, field), dtype=np.float64)
                   for field in ("mu_a", "mu_d", "r_a", "r_d")]
    results = []
    for seed in split.seed_ids:
        indices = [rows[oid, seed] for oid in ids]
        result = fit_fluctuation(*(v[indices] for v in predictions), y[indices], w, likelihood,
                                 population=None if population is None else [population[oid] for oid in ids],
                                 identity=policy.is_identity)
        results.append((seed, result))
    scores = np.mean([r.scores for _, r in results], axis=0, dtype=np.float64)
    influence = np.mean([r.influence for _, r in results], axis=0, dtype=np.float64)
    value = float(np.mean([r.value for _, r in results], dtype=np.float64))
    lineage = replace(nuisances.lineage, unit_ids=ids,
                      parent_hashes=(nuisances.content_hash, outcomes.content_hash,
                                     split.content_hash, policy.content_hash),
                      model_hash=None, seed=None, parameter_count=None)
    estimate = Estimate(spec=spec, method="cv_tmle_" + likelihood, value=value, standard_error=None,
                        original_ids=ids, scores=tuple(scores.tolist()), influence=tuple(influence.tolist()),
                        seed_ids=split.seed_ids, lineage=lineage)
    return TargetingResult(estimate, tuple(results))
