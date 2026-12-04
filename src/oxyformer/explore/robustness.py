"""Exploratory robustness diagnostics: targeted estimators, leave-one-group-out, confounding bounds.

Exploratory; certifies no release criterion.

Pure NumPy/SciPy checks attached to the exploratory one-step readouts (plan sections
4.4 and 6.5; Milestone D audit items C3 and C4):

* :func:`weighted_intercept_tmle` is the canonical Diaz et al. (2023) / ``lmtp``
  weighted-intercept TMLE (:func:`oxyformer.estimation.targeting.fit_weighted_intercept`):
  the bounded logistic fluctuation for binary endpoints, and for identity-link
  endpoints exactly the Hajek one-step;
* :func:`cv_tmle_confirmation` is the legacy ``r_d``-clever-covariate CV-TMLE
  (:func:`oxyformer.estimation.targeting.fit_fluctuation`). Its identity-link gap to the
  one-step is ``P_q(r_a e) * kappa``, so it is labelled ``diagnostic_only`` and carries
  the outcome-blind ``kappa`` / ``uLSIF``; it never confirms an estimate;
* :func:`leave_one_group_out_audit` recomputes the weighted estimate exactly with
  each group (state, county, department, ...) removed and reports each group's
  influence share ``s_g`` and the concentration ``G_eff``;
* :func:`compute_dml_ovb_bounds` gives the Chernozhukov, Cinelli, Newey, Sharma &
  Syrgkanis (2026, *REStat*) nonparametric DML/Riesz-representer omitted-variable-bias
  robustness values, only for estimates whose ratio passed the outcome-blind gate.
  The former ``bounds_from_inference`` (OLS Cinelli-Hazlett values from a cluster-robust
  ``t`` and ``df_eff - 1``) is deleted: that regression identity does not hold for these
  estimators and inflated the values 10-36x. :func:`unmeasured_confounding_bounds`
  remains only as the OLS formula for a genuine OLS coefficient and is never emitted
  as a bound by the exploratory runners.

Per-mmHg conventions. ``delivered_shift`` divides every estimate. When the optional
``row_shifts`` (``delta * moved`` per row) are given, the estimand is the ratio
``beta = psi / s_bar`` with ``s_bar = sum q s`` (the anchors' convention): the influence
is ``q (score - beta s) / s_bar`` and leave-one-group-out re-estimates ``s_bar`` without
the group. Without them every row is taken to receive ``delivered_shift`` (the
within-state SE convention), which gives the same point estimates.
"""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
import math
from typing import Any, Literal

import numpy as np
from scipy.special import logit
from scipy.stats import t as student_t

from oxyformer.estimation.influence import normalized_weights
from oxyformer.estimation.targeting import (fit_fluctuation, fit_weighted_intercept, logistic_boundary_ratio,
                                            logistic_residual, logistic_slope)
from oxyformer.explore.within_state import Z95, compute_state_cluster_inference, riesz_diagnostics
from oxyformer.provenance import require

Likelihood = Literal['identity', 'logistic']


def _vector(values: Any, name: str, n: int | None = None) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    require(v.ndim == 1 and v.size > 0 and (n is None or v.size == n), f'{name} must be a nonempty aligned vector')
    require(bool(np.isfinite(v).all()), f'nonfinite {name}')
    return v


def _raw_weights(weights: Any, n: int) -> np.ndarray:
    w = np.ones(n) if weights is None else _vector(weights, 'weights', n)
    require(bool((w >= 0).all() and (w > 0).any()), 'weights must be nonnegative with a positive sum')
    return w


def _group_codes(values: Any, name: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Integer group codes and display labels, keyed by ``(type, value)``.

    NumPy scalars are first unwrapped (``np.int64(1)`` and ``1`` are one group) but values
    of different types never merge (``1`` and ``'1'`` are two groups). Groups are ordered
    by ``(str(value), type name)``, so all-string labels keep their sorted order. A label
    is ``str(value)`` when all groups have distinct string forms; if any two groups share
    ``str(value)``, every group is labeled ``'<type>:<repr>#<i>'`` (with its unique group
    index ``i``) so display labels are strictly unique for all Python objects.
    """
    if isinstance(values, np.ndarray):
        require(values.ndim == 1 and len(values) == n, f'{name} are misaligned')
        items = values.tolist()
    else:
        require(not isinstance(values, (str, bytes)), f'{name} must be a sequence of group labels')
        items = list(values)
        require(len(items) == n, f'{name} are misaligned')
    keys = [(type(v), v) for v in (x.item() if isinstance(x, np.generic) else x for x in items)]
    unique = sorted(set(keys), key=lambda k: (str(k[1]), k[0].__name__, id(k[0])))
    index = {k: i for i, k in enumerate(unique)}
    text = [str(v) for _, v in unique]
    if len(set(text)) == len(text):
        labels = text
    else:
        labels = [f'{k[0].__name__}:{k[1]!r}#{i}' for i, k in enumerate(unique)]
    return np.fromiter((index[k] for k in keys), dtype=np.int64, count=n), np.asarray(labels, dtype=object)


def _shifts(row_shifts: Any, delivered_shift: float, q: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-row shift ``s`` and ``s_bar = sum q s``; ``row_shifts=None`` gives every row ``delivered_shift``."""
    require(np.isfinite(delivered_shift) and delivered_shift > 0, 'delivered shift must be positive')
    if row_shifts is None:
        return np.full(len(q), float(delivered_shift)), float(delivered_shift)
    s = _vector(row_shifts, 'row_shifts', len(q))
    require(bool((s >= 0).all()), 'row shifts must be nonnegative')
    s_bar = float(q @ s)
    require(abs(s_bar - delivered_shift) <= 1e-9 * max(1.0, delivered_shift),
            'delivered shift differs from the weighted mean row shift')
    return s, s_bar


def _group_shares(u: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """``U_g = sum_{i in g} u_i``, ``s_g = U_g^2 / sum U^2`` (0 when the sum is 0), ``s_max`` and ``G_eff``.

    The definitions of ``within_state.compute_conley_inference``, without its distance matrix.
    """
    U = np.bincount(codes, weights=u)
    return (U,) + _shares(U)


def _shares(U: np.ndarray) -> tuple[np.ndarray, float, float]:
    """``s_g = U_g^2 / sum U^2`` (0 when all ``U`` are 0), ``s_max`` and ``G_eff = 1 / sum s_g^2``.

    ``U`` is divided by ``max |U_g|`` before squaring (shares are scale-free), so no finite
    ``U`` overflows or underflows to a spurious share.
    """
    peak = float(np.max(np.abs(U))) if len(U) else 0.0
    if peak == 0.0:
        return np.zeros_like(U), 0.0, 0.0
    scaled = U / peak
    shares = scaled ** 2 / float(np.sum(scaled ** 2))
    return shares, float(shares.max()), float(1.0 / np.sum(shares ** 2))


def _all_but_one(totals: np.ndarray) -> np.ndarray:
    """``sum_{h != g} totals_h`` for every ``g`` as ``prefix[g] + suffix[g + 1]``, without subtraction.

    ``total - totals_g`` cancels catastrophically when the totals span many orders of
    magnitude (``1e20 + 1 - 1e20 == 0``); the prefix and suffix sums never subtract.
    """
    zero = np.zeros(1)
    prefix = np.concatenate([zero, np.cumsum(totals)[:-1]])
    suffix = np.concatenate([np.cumsum(totals[::-1])[::-1][1:], zero])
    return prefix + suffix


def _all_but_one_max(values: np.ndarray) -> np.ndarray:
    """``max_{h != g} values_h`` for every ``g`` from prefix and suffix maxima (``-inf`` when empty)."""
    edge = np.full(1, -np.inf)
    prefix = np.concatenate([edge, np.maximum.accumulate(values)[:-1]])
    suffix = np.concatenate([np.maximum.accumulate(values[::-1])[::-1][1:], edge])
    return np.maximum(prefix, suffix)


def _shares_from_log(log_abs_u: np.ndarray) -> tuple[np.ndarray, float, float]:
    """:func:`_shares` from ``log |U_g|`` (``-inf`` for zero), so ``U`` never needs to be representable."""
    top = float(np.max(2.0 * log_abs_u))
    if top == -np.inf:
        return np.zeros_like(log_abs_u), 0.0, 0.0
    e = np.exp(2.0 * log_abs_u - top)
    shares = e / float(np.sum(e))
    return shares, float(shares.max()), float(1.0 / np.sum(shares ** 2))


def cv_tmle_confirmation(
    y: Any, mu_a: Any, mu_d: Any, r_a: Any, r_d: Any, *, delivered_shift: float, weights: Any = None,
    likelihood: Likelihood = 'identity', clusters: Any = None, states: Any = None, row_shifts: Any = None,
    clip_eps: float = 1e-6,
) -> dict:
    """Legacy pooled ``r_d``-covariate CV-TMLE on frozen OOF nuisances (``diagnostic_only``).

    Audit C3: under the identity link this value minus the one-step equals
    ``P_q(r_a e) * kappa`` exactly, so it adds nothing beyond the outcome-blind
    ``kappa = E_q[r_d] / E_q[r_a^2] - 1`` and ``uLSIF`` reported beside it, and it can flip
    sign on binary endpoints. Every result carries ``diagnostic_only=True``; the reported
    targeted estimators are :func:`weighted_intercept_tmle` (binary) and the Hajek one-step
    (identity link).

    ``fit_fluctuation(mu_a, mu_d, r_a, r_d, y, w, likelihood)`` targets ``mu`` along the
    clever covariate ``r_a`` and evaluates with the shifted covariate ``r_d``; its value
    ``sum q (mu_d* - y)`` is the CV-TMLE. The one-step reference is
    ``sum q ((mu_d - mu_a) + (r_a - 1)(y - mu_a))`` on the inputs as given, with
    ``q = w / sum w`` (``weights`` default 1; nonnegative with a positive sum).

    ``likelihood='logistic'`` needs 0/1 outcomes. Predictions at or beyond 0 or 1 (e.g.
    a constant binary Q) are clipped into ``[clip_eps, 1 - clip_eps]`` for targeting
    only and counted; interior predictions are never changed.

    Influence. ``score`` is the exact linearisation of this estimator with the nuisances held
    fixed (implicit differentiation of the targeting moment), not ``fit_fluctuation``'s
    plug-in EIF: ``score = (mu_d* - Y) + kappa_r r_a (Y - mu_a*)`` with
    ``kappa_r = sum q r_d mu_d*' / sum q r_a^2 mu_a*'`` (``mu' = 1`` identity, ``mu (1 - mu)``
    logistic; identity gives ``kappa_r = 1 + kappa``), reported as ``linearisation_factor``. A flat
    fluctuation (no positive-weight row has ``r_a > 0``) with some ``r_a > 0`` row is discontinuous
    in the weights, so its inference is withheld as ``'flat_fluctuation_discontinuous'``.
    The per-mmHg influence is ``u = q (score - beta s) / s_bar`` (see the module notes; without
    ``row_shifts`` it is ``q (score - value) / delivered_shift``). ``clusters`` give
    ``U_g = sum_{i in g} u_i`` cluster SEs; when ``kappa_r`` is infinite (a logistic boundary
    where the estimator is not differentiable) no linearisation-based SE, interval or state
    block is reported (``None``, ``inference_withheld_reason='infinite_boundary_derivative'``);
    ``states`` give ``CR1 + t`` intervals from ``within_state.compute_state_cluster_inference``
    on ``n u`` with design-based ``df`` (target weights and ``r_a``) and the cluster SE as floor.
    """
    require(likelihood in ('identity', 'logistic'), f'unsupported likelihood {likelihood!r}')
    require(np.isfinite(clip_eps) and 0.0 < clip_eps < 0.5, 'clip_eps must lie in (0, 0.5)')
    y = _vector(y, 'y')
    n = len(y)
    mu_a, mu_d, r_a, r_d = (_vector(v, name, n) for v, name in ((mu_a, 'mu_a'), (mu_d, 'mu_d'),
                                                               (r_a, 'r_a'), (r_d, 'r_d')))
    require(bool((r_a >= 0).all() and (r_d >= 0).all()), 'density ratios must be nonnegative')
    q = normalized_weights(_raw_weights(weights, n), n)
    s, s_bar = _shifts(row_shifts, delivered_shift, q)
    target_a, target_d = mu_a, mu_d
    n_clip_a = n_clip_d = 0
    if likelihood == 'logistic':
        require(bool(np.isin(y, (0.0, 1.0)).all()), 'logistic CV-TMLE requires 0/1 outcomes')
        out_a, out_d = (mu_a <= 0) | (mu_a >= 1), (mu_d <= 0) | (mu_d >= 1)
        n_clip_a, n_clip_d = int(out_a.sum()), int(out_d.sum())
        upper = min(1.0 - clip_eps, float(np.nextafter(1.0, 0.0)))   # never 1.0, even for clip_eps < 2**-54
        target_a = np.where(out_a, np.clip(mu_a, clip_eps, upper), mu_a)
        target_d = np.where(out_d, np.clip(mu_d, clip_eps, upper), mu_d)
    fluct = fit_fluctuation(target_a, target_d, r_a, r_d, y, q, likelihood)
    psi_one = float(q @ ((mu_d - mu_a) + (r_a - 1.0) * (y - mu_a)))
    beta, beta_one = fluct.value / s_bar, psi_one / s_bar
    kappa_r, scores = _cv_tmle_linearisation(fluct, target_a, target_d, r_a, r_d, y, q, likelihood)
    withheld = (None if np.isfinite(kappa_r) else 'infinite_boundary_derivative') or _flat_discontinuity(fluct, r_a)
    se = ci = g_eff = s_max = state_cr1 = None
    if withheld is None:                       # an infinite derivative leaves no valid linearisation-based SE
        centred = np.zeros(n)                                     # zero-weight rows carry no influence
        centred[q > 0] = q[q > 0] * (scores[q > 0] - fluct.value)
        u = (centred - beta * q * (s - s_bar)) / s_bar
        se, ci, g_eff, s_max, state_cr1 = _targeted_inference(u, beta, q, r_a, clusters, states)
    diff = beta - beta_one
    return dict(estimator='r_d_clever_covariate_cv_tmle', diagnostic_only=True,
                **riesz_diagnostics(r_a, r_d, _raw_weights(weights, n)),
                linearisation_factor=kappa_r if np.isfinite(kappa_r) else None,
                linearisation_boundary=fluct.status == 'boundary', inference_withheld_reason=withheld,
                likelihood=likelihood, n=n, delivered_shift_mmhg=s_bar, psi=float(fluct.value),
                psi_one_step=psi_one, cv_tmle_per_mmhg=beta, one_step_per_mmhg=beta_one,
                abs_diff_per_mmhg=abs(diff), diff_over_se_cluster=diff / se if se else None,
                epsilon=float(fluct.epsilon) if np.isfinite(fluct.epsilon) else None,
                moment=float(fluct.moment), score_gap=float(fluct.score_gap), iterations=int(fluct.iterations),
                status=fluct.status, n_clipped_mu_a=n_clip_a, n_clipped_mu_d=n_clip_d,
                se_cluster_per_mmhg=se, ci95_cluster_per_mmhg=ci, g_eff_cluster=g_eff, s_max_cluster=s_max,
                state_cr1=state_cr1)


def _cv_tmle_linearisation(fluct: Any, base_a: np.ndarray, base_d: np.ndarray, r_a: np.ndarray, r_d: np.ndarray,
                           y: np.ndarray, q: np.ndarray, likelihood: str) -> tuple[float, np.ndarray]:
    """``kappa_r`` and the exact linearised scores of an ``r_d``-covariate fluctuation (nuisances fixed).

    The targeted means are ``mu_a* = link^{-1}(link(mu_a) + eps r_a)`` and
    ``mu_d* = link^{-1}(link(mu_d) + eps r_d)`` with ``eps`` solving ``sum q r_a (Y - mu_a*) = 0``, so
    ``d eps = r_a (Y - mu_a*) / sum q r_a^2 mu_a*'`` and ``d value = (mu_d* - Y - value) + sum q r_d
    mu_d*' d eps``. At a logistic boundary optimum (``eps = +-inf``) ``mu* (1 - mu*)`` underflows and
    ``kappa_r`` takes its exact limit from the fluctuation's inputs ``base_a`` / ``base_d``
    (:func:`oxyformer.estimation.targeting.logistic_boundary_ratio`): each term decays like
    ``exp(eps r)``, so with equal smallest rates the limit is ``sum q r_d odds(mu_d) /
    sum q r_a^2 odds(mu_a)`` over those rows (``1 / odds`` for ``eps -> +inf``), ``0`` when the
    numerator's smallest rate is larger and ``inf`` (the estimator is not differentiable there)
    when it is smaller. A zero correction is never multiplied by an infinite ``kappa_r``.
    """
    factual, shifted = np.asarray(fluct.mu_a, dtype=np.float64), np.asarray(fluct.mu_d, dtype=np.float64)
    contrast, residual_a = shifted - y, y - factual
    if likelihood == 'logistic' and fluct.status == 'boundary':
        kappa_r = logistic_boundary_ratio(q * r_d, base_d, r_d, q * r_a ** 2, base_a, r_a, np.sign(fluct.epsilon))
    else:
        if likelihood == 'identity':
            d_factual, d_shifted = np.ones_like(factual), np.ones_like(shifted)
        else:                  # on the link scale: p (1 - p) and y - p lose everything once p rounds to 1
            eta_a = logit(base_a) + fluct.epsilon * r_a
            eta_d = logit(base_d) + fluct.epsilon * r_d
            d_factual, d_shifted = logistic_slope(eta_a), logistic_slope(eta_d)
            residual_a, contrast = logistic_residual(y, eta_a), -logistic_residual(y, eta_d)
        denominator = float(q @ (r_a ** 2 * d_factual))
        kappa_r = float(q @ (r_d * d_shifted)) / denominator if denominator > 0 else 1.0
    correction = r_a * residual_a
    with np.errstate(invalid='ignore'):
        scaled = np.where(correction == 0.0, 0.0, kappa_r * correction)
    return kappa_r, contrast + scaled


def _targeted_inference(u: np.ndarray, beta: float, q: np.ndarray, r_a: np.ndarray, clusters: Any,
                        states: Any) -> tuple[Any, ...]:
    """Cluster SE / Z interval and the design-based, cluster-floored state ``CR1 + t`` block of ``u``."""
    n = len(u)
    se = ci = g_eff = s_max = None
    if clusters is not None:
        U, _, s_max, g_eff = _group_shares(u, _group_codes(clusters, 'clusters', n)[0])
        se = float(np.sqrt(np.sum(U ** 2)))
        ci = [beta - Z95 * se, beta + Z95 * se]
    state_cr1 = None
    if states is not None:
        inf = compute_state_cluster_inference(n * u, _group_codes(states, 'states', n)[0],   # codes: no merging
                                              weights=q, r_a=r_a, se_floor=se)
        se_s, t_s = inf['se_state_cr1'], inf['t_crit']
        state_cr1 = dict(se_state_cr1_per_mmhg=se_s, se_state_cr1_unfloored_per_mmhg=inf['se_state_cr1_unfloored'],
                         se_cluster_floor_per_mmhg=se, t_crit_state_cr1=t_s, df_state=inf['df'],
                         df_eff_state=inf['df_eff'], g_star_design=inf['g_star_design'],
                         g_eff_state_realized=inf['g_eff_state_realized'], df_source=inf['df_source'],
                         n_states=inf['n_states'],
                         ci95_state_cr1_t_per_mmhg=None if se_s is None else [beta - t_s * se_s, beta + t_s * se_s])
    return se, ci, g_eff, s_max, state_cr1


def weighted_intercept_tmle(
    y: Any, mu_a: Any, mu_d: Any, r_a: Any, *, delivered_shift: float, weights: Any = None,
    likelihood: Likelihood = 'logistic', clusters: Any = None, states: Any = None, row_shifts: Any = None,
    clip_eps: float = 1e-6, r_d: Any = None,
) -> dict:
    """Weighted-intercept TMLE (Diaz et al. 2023 / ``lmtp``) on frozen OOF nuisances, per delivered mmHg.

    :func:`oxyformer.estimation.targeting.fit_weighted_intercept` solves
    ``sum q r_a (Y - link^{-1}(link(mu_a) + eps)) = 0`` for one intercept ``eps``; the targeted
    shifted means are ``link^{-1}(link(mu_d) + eps)``, so ``r_d`` is never evaluated and a
    logistic fit stays inside ``(0, 1)``. ``likelihood='logistic'`` (binary 0/1 endpoints such
    as LBW / VLBW) clips ``mu_a`` and ``mu_d`` into ``[clip_eps, 1 - clip_eps]`` and counts the
    clipped predictions; ``'identity'`` reproduces the Hajek one-step exactly.

    Inference follows :func:`cv_tmle_confirmation`: the per-mmHg ratio influence
    ``u = q (score - beta s) / s_bar`` gives cluster SEs, where ``score`` is the exact
    linearisation of the targeted estimator (:func:`fit_weighted_intercept`): for the identity
    link the residual term is divided by ``r_bar = sum q r_a``, i.e. the Hajek influence
    ``(mu_d - mu_a) + (r_a / r_bar)(y - mu_a - eps) - (y - mu_a)``, centred, and the design-based, cluster-floored
    state ``CR1 + t`` interval. ``r_d`` (optional) only adds the outcome-blind ``kappa`` /
    ``uLSIF`` diagnostics. The returned dict keeps the ``cv_tmle_per_mmhg`` key of the legacy
    dict for downstream readers, with ``diagnostic_only=False``.
    """
    require(likelihood in ('identity', 'logistic'), f'unsupported likelihood {likelihood!r}')
    require(np.isfinite(clip_eps) and 0.0 < clip_eps < 0.5, 'clip_eps must lie in (0, 0.5)')
    y = _vector(y, 'y')
    n = len(y)
    mu_a, mu_d, r_a = (_vector(v, name, n) for v, name in ((mu_a, 'mu_a'), (mu_d, 'mu_d'), (r_a, 'r_a')))
    require(bool((r_a >= 0).all()), 'density ratios must be nonnegative')
    q = normalized_weights(_raw_weights(weights, n), n)
    s, s_bar = _shifts(row_shifts, delivered_shift, q)
    n_clip_a = n_clip_d = 0
    if likelihood == 'logistic':
        require(bool(np.isin(y, (0.0, 1.0)).all()), 'logistic weighted-intercept TMLE requires 0/1 outcomes')
        upper = min(1.0 - clip_eps, float(np.nextafter(1.0, 0.0)))
        n_clip_a = int(((mu_a < clip_eps) | (mu_a > upper)).sum())
        n_clip_d = int(((mu_d < clip_eps) | (mu_d > upper)).sum())
    fluct = fit_weighted_intercept(mu_a, mu_d, r_a, y, q, likelihood, clip=clip_eps)
    psi_one = float(q @ ((mu_d - mu_a) + (r_a - 1.0) * (y - mu_a)))
    beta, beta_one = fluct.value / s_bar, psi_one / s_bar
    withheld = (None if np.isfinite(fluct.influence).all() else 'infinite_boundary_derivative') or _flat_discontinuity(fluct, r_a)
    se = ci = g_eff = s_max = state_cr1 = None
    if withheld is None:
        u = (np.asarray(fluct.influence) - beta * q * (s - s_bar)) / s_bar
        se, ci, g_eff, s_max, state_cr1 = _targeted_inference(u, beta, q, r_a, clusters, states)
    diff = beta - beta_one
    riesz = riesz_diagnostics(r_a, _vector(r_d, 'r_d', n), _raw_weights(weights, n)) if r_d is not None else {}
    return dict(estimator=f'weighted_intercept_{likelihood}_tmle', diagnostic_only=False,
                reference='Diaz, Williams, Hoffman & Schenck (2023, JASA) / lmtp', **riesz,
                likelihood=likelihood, n=n, delivered_shift_mmhg=s_bar, psi=float(fluct.value), psi_one_step=psi_one,
                cv_tmle_per_mmhg=beta, tmle_per_mmhg=beta, one_step_per_mmhg=beta_one, abs_diff_per_mmhg=abs(diff),
                diff_over_se_cluster=diff / se if se else None,
                epsilon=float(fluct.epsilon) if np.isfinite(fluct.epsilon) else None,
                moment=float(fluct.moment), score_gap=float(fluct.score_gap), iterations=int(fluct.iterations),
                status=fluct.status, n_clipped_mu_a=n_clip_a, n_clipped_mu_d=n_clip_d,
                se_cluster_per_mmhg=se, ci95_cluster_per_mmhg=ci, g_eff_cluster=g_eff, s_max_cluster=s_max,
                state_cr1=state_cr1, inference_withheld_reason=withheld)


def _flat_discontinuity(fluct: Any, r_a: np.ndarray) -> str | None:
    """``'flat_fluctuation_discontinuous'`` when no positive-weight row has ``r_a > 0`` but some row does.

    The fluctuation is then flat (``eps = 0``), yet giving that zero-weight row any weight
    makes the score equation solvable and moves the contrast by a finite jump, so no
    linearisation-based SE or interval is valid. With ``r_a == 0`` everywhere the estimator is
    the plug-in for every weighting and its influence stands.
    """
    return 'flat_fluctuation_discontinuous' if fluct.status == 'flat' and bool(np.any(r_a > 0)) else None


def leave_one_group_out_audit(eif_scores: Any, groups: Any, *, delivered_shift: float, weights: Any = None,
                              row_shifts: Any = None, top_k: int = 10) -> dict:
    """Exact weighted leave-one-group-out estimates and group influence shares.

    ``eif_scores`` are row scores ``phi_i`` with ``psi = sum q phi``, ``q = w / W``. For
    each group ``g`` with total weight ``0 < W_g < W``:
    ``psi_{-g} = sum_{h != g} num_h / sum_{h != g} W_h`` with ``num_h = sum_{i in h} w phi``, divided by the delivered
    shift (re-estimated without ``g`` when ``row_shifts`` are given; ``None`` when no
    weighted mover remains). ``U_g = sum_{i in g} q_i (phi_i - beta s_i)`` (``q (phi - psi)``
    up to scale without ``row_shifts``), ``s_g = U_g^2 / sum_h U_h^2`` and
    ``G_eff = 1 / sum s_g^2``. At least two groups must carry positive weight. The
    remaining-group sums use :func:`_all_but_one`, so weights spanning many orders of
    magnitude never cancel to a spurious zero. With ``shift_h = sum_{i in h} w s``, ``U_g`` is
    evaluated as ``num_g shift_{-g} - shift_g num_{-g}`` (``= S (num_g - beta shift_g)``, since
    the ``num_g shift_g`` terms cancel identically), so ``beta`` is never subtracted.

    Scaling: ``phi`` and ``s`` are divided by their maxima; each group's weights by the
    group's largest weight ``c_g`` (so a group is active exactly when a raw weight is
    positive); the complements of group ``g`` are taken relative to ``max_{h != g} c_h``;
    shares are formed from ``log |U_g|``. No positive weight underflows, no partial sum
    overflows, and the outputs equal the unscaled formulas.
    """
    phi = _vector(eif_scores, 'eif_scores')
    n = len(phi)
    inverse, names = _group_codes(groups, 'groups', n)
    w = _raw_weights(weights, n)
    require(isinstance(top_k, (int, np.integer)) and top_k >= 0, 'top_k must be a nonnegative integer')
    q = w / w.max()
    s, _ = _shifts(row_shifts, delivered_shift, q / q.sum())
    G = len(names)
    c = np.zeros(G)
    np.maximum.at(c, inverse, w)                   # largest raw weight per group
    active = c > 0
    require(int(active.sum()) >= 2, 'leave-one-group-out needs at least two groups with positive weight')
    wt = w / np.where(active, c, 1.0)[inverse]      # within-group scaled weights, max 1 per active group
    phi_scale, s_scale = float(np.max(np.abs(phi))) or 1.0, float(np.max(s))
    W_t, N_t, S_t, abs_N_t = (np.bincount(inverse, weights=v, minlength=G)
                              for v in (wt, wt * (phi / phi_scale), wt * (s / s_scale), wt * (np.abs(phi) / phi_scale)))
    log_c = np.full(G, -np.inf)
    log_c[active] = np.log(c[active])
    log_cm = _all_but_one_max(log_c)               # finite: at least two groups are active
    c_active = np.where(active, c, 0.0)
    cm = _all_but_one_max(c_active)
    N_c, S_c, abs_N_c = np.zeros(G), np.zeros(G), np.zeros(G)
    for scale in np.unique(cm[active]):            # at most two positive values: largest and second-largest c
        m = active & (cm == scale)
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            ratio = np.where(c_active >= scale, 1.0, c_active / scale)
        a = np.where(active, ratio, 0.0)           # exact linear scaling; no exp(log) drift, zero overflow
        N_c[m], S_c[m], abs_N_c[m] = _all_but_one(a * N_t)[m], _all_but_one(a * S_t)[m], _all_but_one(a * abs_N_t)[m]
    unit = phi_scale / s_scale
    defined = active & (S_c > 0)
    loo = np.where(defined, N_c / np.where(defined, S_c, 1.0) * unit, np.nan)
    c_max = float(c_active.max())
    a = np.where(active, c_active / c_max, 0.0)
    beta = float(a @ N_t) / float(a @ S_t) * unit
    # Exact Fraction recheck whenever signed cancellation leaves |numerator| or |cross-product| << sum(|terms|).
    cancel_g = np.flatnonzero(defined & (np.abs(N_c) <= 1e-8 * abs_N_c) & (abs_N_c > 0))
    cancel_full = abs(float(a @ N_t)) <= 1e-8 * float(a @ abs_N_t) and float(a @ abs_N_t) > 0
    cancel_grp = bool(np.any(active & (np.abs(N_t) <= 1e-8 * abs_N_t) & (abs_N_t > 0)))
    cancel_u = bool(np.any(active & (np.abs(N_t * S_c - S_t * N_c) <= 1e-8 * (abs_N_t * S_c + S_t * abs_N_c))))
    exact_log_u: np.ndarray | None = None
    if len(cancel_g) > 0 or cancel_full or cancel_grp or cancel_u:
        from fractions import Fraction
        grp_num = [Fraction(0)] * G
        grp_den = [Fraction(0)] * G
        for i in range(n):
            g_i = int(inverse[i])
            if not active[g_i] or w[i] == 0.0:
                continue
            wf = Fraction.from_float(float(w[i]))
            grp_num[g_i] += wf * Fraction.from_float(float(phi[i]))
            grp_den[g_i] += wf * Fraction.from_float(float(s[i]))
        tot_num = sum(grp_num, Fraction(0))
        tot_den = sum(grp_den, Fraction(0))
        if cancel_full and tot_den > 0:
            beta = float(tot_num / tot_den)
        for g_i in cancel_g.tolist():
            rem_den = tot_den - grp_den[g_i]
            if rem_den > 0:
                loo[g_i] = float((tot_num - grp_num[g_i]) / rem_den)
        exact_log_u = np.full(G, -np.inf)
        for g_i in np.flatnonzero(active).tolist():
            u_g = grp_num[g_i] * (tot_den - grp_den[g_i]) - grp_den[g_i] * (tot_num - grp_num[g_i])
            if u_g != 0:
                exact_log_u[g_i] = math.log(abs(u_g.numerator)) - math.log(u_g.denominator)
    W_share = a * W_t / float(a @ W_t)
    if exact_log_u is not None:
        log_u = exact_log_u
    else:
        with np.errstate(divide='ignore'):
            log_u = log_c + log_cm + np.log(np.abs(N_t * S_c - S_t * N_c))
    shares, s_max, g_eff = _shares_from_log(log_u)
    n_obs = np.bincount(inverse, minlength=len(names))
    idx = np.flatnonzero(defined)                  # names are sorted, so argmin/argmax ties go to the first label
    lo, hi = idx[np.argmin(loo[idx])], idx[np.argmax(loo[idx])]
    opt = lambda v: None if not np.isfinite(v) else float(v)  # noqa: E731
    order = sorted(np.flatnonzero(active).tolist(), key=lambda i: (-shares[i], names[i]))[:int(top_k)]
    return dict(n_groups=int(active.sum()), n_undefined_loo=int((active & ~defined).sum()), full_per_mmhg=beta,
                min_loo_per_mmhg=float(loo[lo]), max_loo_per_mmhg=float(loo[hi]),
                min_group=str(names[lo]), max_group=str(names[hi]),
                sign_flips_on_any_drop=bool(beta != 0 and np.any(np.sign(loo[idx]) == -np.sign(beta))),
                g_eff=g_eff, s_max=s_max,
                top_influential=[dict(group=str(names[i]), n_obs=int(n_obs[i]), weight_share=float(W_share[i]),
                                      s_g=float(shares[i]), loo_per_mmhg=opt(loo[i]),
                                      shift_per_mmhg=opt(loo[i] - beta)) for i in order])


def _robustness_value(f: float) -> float:
    """``0.5 (sqrt(f^4 + 4 f^2) - f^2)`` for ``f > 0``, else 0, without overflow for any finite ``f``.

    ``f >= 1``: ``2 / (hypot(1, 2 / f) + 1)``; ``f < 1``: ``0.5 f (hypot(f, 2) - f)``.
    """
    f = float(f)
    if f <= 0.0:
        return 0.0
    return 2.0 / (math.hypot(1.0, 2.0 / f) + 1.0) if f >= 1.0 else 0.5 * f * (math.hypot(f, 2.0) - f)


def _partial_r2(f: float) -> float:
    """``f^2 / (1 + f^2)`` without overflow: ``1 / (1 + (1 / f)^2)`` for ``f >= 1``."""
    f = float(f)
    if f >= 1.0:
        inv = 1.0 / f
        return 1.0 / (1.0 + inv * inv)
    return f * f / (1.0 + f * f)


def _extreme_rv(f_q: float, f_crit: float) -> float:
    """``(f_q^2 - f_crit^2) / (1 + f_q^2)`` without overflow; divides through by ``f_q^2`` when ``f_q >= 1``."""
    if f_q >= 1.0:
        ratio, inv = f_crit / f_q, 1.0 / f_q
        return float((1.0 - ratio * ratio) / (1.0 + inv * inv))
    return float((f_q * f_q - f_crit * f_crit) / (1.0 + f_q * f_q))


_LOG_FLOAT_MAX = float(np.log(np.finfo(np.float64).max))


def _log_e_value(log_rr: float) -> float:
    """``log(RR + sqrt(RR (RR - 1)))`` for ``RR = exp(log_rr) >= 1``, without forming ``RR``."""
    return float(log_rr + np.log1p(np.sqrt(max(0.0, -np.expm1(-log_rr)))))


def _exp_or_none(log_value: float) -> float | None:
    """``exp(log_value)``, or ``None`` when it would overflow float64."""
    return float(np.exp(log_value)) if log_value < _LOG_FLOAT_MAX else None


def _standardised(effect: float, shift: float, sd: float) -> float:
    """``effect * shift / sd`` correctly rounded, with no intermediate overflow or underflow."""
    if effect == 0.0:
        return 0.0
    require(math.log(effect) + math.log(shift) - math.log(sd) < _LOG_FLOAT_MAX - 1e-6,
            'standardised effect overflows float64')
    return float(Fraction(effect) * Fraction(shift) / Fraction(sd))


def unmeasured_confounding_bounds(
    estimate_per_mmhg: float, se_per_mmhg: float, *, df: float, alpha: float = 0.05,
    outcome_residual_sd: float | None = None, delivered_shift_mmhg: float = 1.0,
    benchmarks: Mapping[str, float] | None = None,
) -> dict:
    """Cinelli & Hazlett (2020) robustness values plus an approximate continuous E-value.

    OLS only: ``t`` must be an OLS coefficient's t-statistic and ``df`` its residual degrees
    of freedom. It is never applied to a cluster-robust ``t`` with ``df_eff - 1`` (audit C4);
    the exploratory runners report :func:`compute_dml_ovb_bounds` instead.

    With ``t = |estimate| / se`` and partial Cohen's ``f_q = t / sqrt(df)``:

    * ``rv_q1 = 0.5 (sqrt(f_q^4 + 4 f_q^2) - f_q^2)``: the equal partial ``R^2`` of an
      unmeasured ``U`` with residual ``A`` and residual ``Y`` that brings the estimate to 0;
    * ``rv_q1_alpha``: the same for the ``(1 - alpha)`` interval to reach 0, as in
      ``sensemakr::robustness_value``: ``f_crit = t*_{alpha/2, df-1} / sqrt(df - 1)``,
      ``f_qa = f_q - f_crit``; ``0`` when ``f_qa <= 0``; the extreme value
      ``(f_q^2 - f_crit^2) / (1 + f_q^2)`` when ``f_q > 1 / f_crit``; else the formula above
      at ``f_qa``. ``df`` must exceed 1;
    * ``r2_ya_given_x = f_q^2 / (1 + f_q^2)`` (partial ``R^2`` of ``A`` with ``Y``): the
      least ``R^2_{A~U|X}`` that zeroes the estimate when ``U`` explains all residual outcome
      variance.

    With ``outcome_residual_sd``, ``d = |estimate * delivered_shift| / sd``,
    ``RR = exp(0.91 d)`` and ``E = RR + sqrt(RR (RR - 1))``; the interval value uses
    ``max(0, |estimate| - t_crit se)`` with ``t_crit = t_{1 - alpha/2}(df)`` and is 1 when the
    interval crosses 0. E-values are computed in log space,
    ``log E = log RR + log1p(sqrt(-expm1(-log RR)))``; an E-value beyond float64 is ``None``
    with ``e_value_overflowed=True`` and its finite ``log_e_value_*`` kept, so every
    returned float is finite. ``benchmarks`` maps an observed covariate-block drop to its
    alternative estimate per mmHg.
    """
    est, se = float(estimate_per_mmhg), float(se_per_mmhg)
    require(np.isfinite(est), 'estimate must be finite')
    require(np.isfinite(se) and se > 0, 'standard error must be positive')
    require(np.isfinite(df) and df > 1, 'degrees of freedom must exceed 1')
    require(np.isfinite(alpha) and 0 < alpha < 1, 'alpha must lie in (0, 1)')
    t_stat = abs(est) / se
    require(np.isfinite(t_stat), 'estimate / se overflows float64')
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df))
    f_q = float(t_stat / np.sqrt(df))
    f_crit = float(student_t.ppf(1.0 - alpha / 2.0, df - 1.0) / np.sqrt(df - 1.0))
    f_qa = f_q - f_crit
    if f_qa > 0 and f_q * f_crit > 1.0:            # f_q > 1 / f_crit without dividing by f_crit
        rv_alpha, rv_alpha_case = _extreme_rv(f_q, f_crit), 'extreme'
    else:
        rv_alpha, rv_alpha_case = _robustness_value(f_qa), 'binding' if f_qa > 0 else 'interval_crosses_zero'
    e_value = None
    if outcome_residual_sd is not None:
        sd, shift = float(outcome_residual_sd), float(delivered_shift_mmhg)
        require(np.isfinite(sd) and sd > 0, 'outcome residual SD must be positive')
        require(np.isfinite(shift) and shift > 0, 'delivered shift must be positive')

        lower = max(0.0, abs(est) - t_crit * se)
        d_point, d_ci = _standardised(abs(est), shift, sd), _standardised(lower, shift, sd)
        log_point, log_ci = _log_e_value(0.91 * d_point), _log_e_value(0.91 * d_ci)
        point, ci = _exp_or_none(log_point), _exp_or_none(log_ci)
        e_value = dict(method='approximate_continuous_e_value', reference='VanderWeele & Ding (2017)',
                       outcome_residual_sd=sd, delivered_shift_mmhg=shift, d_point=d_point, e_value_point=point,
                       log_e_value_point=log_point, d_ci=d_ci, e_value_ci=ci, log_e_value_ci=log_ci,
                       e_value_overflowed=point is None or ci is None)
    drops = None
    if benchmarks is not None:
        drops = {}
        for name, alt in benchmarks.items():
            alt = float(alt)
            require(np.isfinite(alt), f'benchmark {name} must be finite')
            drops[str(name)] = dict(alt_estimate_per_mmhg=alt, shift_from_primary_per_mmhg=alt - est,
                                    abs_shift_over_primary_estimate=abs(alt - est) / abs(est) if est else None)
    return dict(method='cinelli_hazlett_2020', estimate_per_mmhg=est, se_per_mmhg=se, df=float(df),
                alpha=float(alpha), t_stat=t_stat, t_crit=t_crit, partial_f=float(f_q), f_crit=float(f_crit),
                rv_q1=_robustness_value(f_q), rv_q1_alpha=rv_alpha, rv_q1_alpha_case=rv_alpha_case,
                r2_ya_given_x=_partial_r2(f_q), approximate_continuous_e_value=e_value,
                observed_block_drops=drops)


DML_OVB_REFERENCE = ('Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2026, Review of Economics and Statistics), '
                     '"Long story short: omitted variable bias in causal machine learning"')
CLUSTER_ADDITIVE_ASSUMPTION = (
    'assumes purely additive place-level (between-cluster) confounding: the omitted variable can explain only the '
    'between-cluster share of the residual outcome variance; Strezhnev (2026) validates cluster-level sensitivity '
    'only for linear (Cinelli-Hazlett) regression, not for this nonlinear Riesz bound')


def _rv_from_ratio(effect: float, scale: float) -> float | None:
    """``0.5 (sqrt(f^4 + 4 f^2) - f^2)`` at ``f = effect / scale``; ``None`` for a nonpositive scale."""
    if not (np.isfinite(scale) and scale > 0):
        return None
    return _robustness_value(effect / scale)


def compute_dml_ovb_bounds(
    y: Any, mu_a: Any, r_a: Any, r_d: Any, *, estimate_per_mmhg: float, delivered_shift: float,
    weights: Any = None, clusters: Any = None, ratio_gate_passed: bool = False, ci95_per_mmhg: Any = None,
    ci_source: str | None = None, outcome_kind: str = 'continuous',
) -> dict:
    """Nonparametric DML/Riesz-representer omitted-variable-bias robustness values (audit C4).

    Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2026): with ``alpha = r - 1`` the
    Riesz representer of the shift contrast, an omitted variable whose partial ``R^2``
    with the outcome is ``C_Y^2`` and with the representer is ``C_D^2`` biases the
    contrast by at most ``S * C_Y * C_D / sqrt(1 - C_D^2)`` with ``S^2 = sigma^2 nu^2``. Per
    delivered mmHg ``S = sqrt(sigma^2 nu^2) / s_bar``, and the equal-strength robustness
    value that explains away ``beta`` is ``RV = 0.5 (sqrt(f^4 + 4 f^2) - f^2)``, ``f = |beta| / S``.
    With ``q`` the normalised target weights:

    * ``sigma2 = E_q[(Y - mu_a)^2]`` (cross-fitted residual variance);
    * ``nu2_plug = E_q[(r_a - 1)^2]`` and ``nu2_orth = E_q[2 (r_d - r_a) - (r_a - 1)^2]``;
    * ``dml_rv_q1_orth`` / ``dml_rv_q1_plug`` from each; both ``None`` unless the ratio gate
      passed *and* ``nu2_orth > 0`` (a ratio that does not beat ``r == 1`` validates neither
      estimator of ``nu^2``);
    * ``rv_q1_alpha`` (orthogonal): ``None`` like the point values whenever the gate failed
      or ``nu2_orth <= 0`` (no bound is reported for an unvalidated ratio, not even ``0``);
      otherwise ``0.0`` when the calibrated interval ``ci95_per_mmhg`` crosses zero (also with
      ``sigma2 == 0``, e.g. a validated exact null ``[0, 0]``), else the value at the interval
      endpoint nearest zero (``None`` when ``S = 0``).

    With ``clusters`` on individual-level rows (more rows than clusters) it also reports the
    between-cluster residual variance share ``sigma2_between_share = Var_q(E_q[e | cluster]) /
    Var_q(e)`` and ``dml_rv_q1_cluster_additive``, the orthogonal value with ``sigma2``
    replaced by the between-cluster component, labelled by ``CLUSTER_ADDITIVE_ASSUMPTION``.
    No OLS Cinelli-Hazlett value (``t / sqrt(df_eff - 1)``) is computed or emitted.
    """
    y = _vector(y, 'y')
    n = len(y)
    mu_a, r_a, r_d = (_vector(v, name, n) for v, name in ((mu_a, 'mu_a'), (r_a, 'r_a'), (r_d, 'r_d')))
    est, shift = float(estimate_per_mmhg), float(delivered_shift)
    require(np.isfinite(est), 'estimate must be finite')
    require(np.isfinite(shift) and shift > 0, 'delivered shift must be positive')
    q = normalized_weights(_raw_weights(weights, n), n)
    e = y - mu_a
    sigma2 = float(q @ e ** 2)
    # Raw weights, as evaluate_ratio_gate passes them: the exact nu2_orth recheck then reads the same rationals
    # (not the rounded normalised q), so the gate and these bounds agree bit for bit.
    riesz = riesz_diagnostics(r_a, r_d, _raw_weights(weights, n))
    nu2_plug, nu2_orth = riesz['nu2_plug'], riesz['nu2_orth']
    if not isinstance(ratio_gate_passed, (bool, np.bool_)):    # 'False' or 0 is never coerced to a verdict
        raise TypeError('ratio_gate_passed must be a bool')
    gate = bool(ratio_gate_passed)
    s_plug = float(np.sqrt(sigma2 * nu2_plug)) / shift if nu2_plug > 0 else None
    s_orth = float(np.sqrt(sigma2 * nu2_orth)) / shift if nu2_orth > 0 else None
    validated = gate and nu2_orth > 0
    rv_orth = _rv_from_ratio(abs(est), s_orth) if validated and s_orth is not None else None
    rv_plug = _rv_from_ratio(abs(est), s_plug) if validated and s_plug is not None else None
    rv_alpha = rv_alpha_case = None
    ci = None
    if ci95_per_mmhg is not None:
        lo, hi = (float(v) for v in ci95_per_mmhg)
        require(np.isfinite(lo) and np.isfinite(hi) and lo <= hi, 'calibrated interval must be finite and ordered')
        ci = [lo, hi]
        if not validated:                           # gate failed or nu2_orth <= 0: no bound at all
            rv_alpha_case = 'withheld'
        elif lo <= 0.0 <= hi:                       # before the scale: a validated zero-variance null gives 0.0
            rv_alpha, rv_alpha_case = 0.0, 'interval_crosses_zero'
        elif rv_orth is None:                       # validated, but S = 0 leaves no finite robustness value
            rv_alpha_case = 'withheld'
        else:
            rv_alpha, rv_alpha_case = _rv_from_ratio(min(abs(lo), abs(hi)), s_orth), 'nearest_endpoint'
    cluster_block = None
    if clusters is not None:
        codes, labels = _group_codes(clusters, 'clusters', n)
        if n > len(labels):
            Q = np.bincount(codes, weights=q)
            e_bar = float(q @ e)
            means = np.bincount(codes, weights=q * e) / np.where(Q > 0, Q, 1.0)
            between = float(np.sum(Q * (means - e_bar) ** 2))
            unit = float(q @ (e - e_bar) ** 2)
            share = between / unit if unit > 0 else None
            s_between = (float(np.sqrt(between * nu2_orth)) / shift if nu2_orth > 0 and between > 0 else None)
            cluster_block = dict(n_clusters=int(len(labels)), sigma2_between=between, sigma2_unit=unit,
                                 sigma2_between_share=share,
                                 dml_rv_q1_cluster_additive=(_rv_from_ratio(abs(est), s_between)
                                                             if gate and s_between is not None else None),
                                 assumption=CLUSTER_ADDITIVE_ASSUMPTION)
    reasons = [r for r, bad in (('ratio_gate_failed', not gate), ('nu2_orth_nonpositive', nu2_orth <= 0)) if bad]
    return dict(method='dml_riesz_ovb_chernozhukov_2026', reference=DML_OVB_REFERENCE, primary_bound=True,
                ols_cinelli_hazlett_rv=None, outcome_kind=outcome_kind, estimate_per_mmhg=est,
                delivered_shift_mmhg=shift, ratio_gate_passed=gate, sigma2=sigma2, **riesz,
                s_plug_per_mmhg=s_plug, s_orth_per_mmhg=s_orth,
                f_orth=abs(est) / s_orth if s_orth else None, f_plug=abs(est) / s_plug if s_plug else None,
                dml_rv_q1_orth=rv_orth, dml_rv_q1_plug=rv_plug, rv_q1_alpha=rv_alpha, rv_q1_alpha_case=rv_alpha_case,
                ci95_per_mmhg=ci, ci_source=ci_source, withheld_reasons=reasons, cluster=cluster_block)
