"""Exploratory Suite B calibration on the real within-state USALEEP geometry (non-transformer generator).

Exploratory; certifies no release criterion.

Packages the pieces of the 2026-11-28 Suite B run (owner card
``e792405c-1b7b-5ddd-ae76-db3deceb49d2``; ``OXYFORMER_V2_PLAN.md`` sections 6.2-6.4):

* the outcome generator: an independently fitted non-transformer baseline
  ``m0(X, state)`` that never sees exposure (:func:`fit_baseline_m0`), a known
  treatment contribution ``tau(A_dev, X)`` per scenario (:func:`treatment_effect`),
  a county exponential spatial Gaussian process plus county iid effect
  (:func:`build_spatial_cholesky`) and tract noise, heteroskedastic by USALEEP
  flag in ``SB4`` (:func:`simulate_suite_b_outcome`);
* the exact truth of the shift-or-stay modified treatment policy per delivered
  mmHg (:func:`exact_mtp_truth`); ``SB1`` is an exact null;
* the ``configs/approvals.yaml#release_gates`` thresholds scored over repetitions
  under ``retain_no_retry`` (:func:`evaluate_release_gates`): a numerical failure
  stays in the denominator, counts as a non-covering interval and as a null
  rejection;
* the Milestone D interval half-width calibration gate (audit C1,
  :data:`INTERVAL_CALIBRATION_GATE`): ``mean(t_crit * se) / (z_0.975 * emp_sd)`` must lie in
  ``[0.90, 1.15]`` and ``max(t_crit) < 20``, which the SE/SD gate alone misses (it ignores
  ``t_crit``; the certified run had a ``6.15e8`` critical value).

Suite B certifies variance calibration of the interval rule under exchangeability on
the tested geometry; it is not a generic causal certification.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer

from oxyformer.explore.within_state import Z95, haversine_km
from oxyformer.provenance import require

EXPLORATORY_NOTE = 'Exploratory; certifies no release criterion.'
SUITE_B_SCENARIOS = ('SB1_null_spatial', 'SB2_nonlinear_interact', 'SB3_sign_changing',
                     'SB4_flag3_heterosked_spatial')
NULL_SCENARIO = 'SB1_null_spatial'
SIGMA_WITHIN = 2.50          # tract SD, calibrated to real USALEEP out-of-bag residuals
RELEASE_GATES = dict(       # configs/approvals.yaml#release_gates
    min_repetitions_per_scenario=1000, coverage_lower_min=0.925, null_rejection_upper_max=0.075,
    abs_bias_over_sd_target=0.10, abs_bias_over_sd_investigate_above=0.20, mean_se_over_sd_range=(0.90, 1.10),
    numerical_failure_upper_max=0.01)
# Milestone D audit gate (not in configs/approvals.yaml): interval half-width calibration and t-tail cap.
INTERVAL_CALIBRATION_GATE = dict(mean_halfwidth_over_z_sd_range=(0.90, 1.15), max_t_crit_below=20.0)


def treatment_effect(scenario: str, a_dev: np.ndarray, z_educ: np.ndarray, z_pov: np.ndarray,
                     flags: np.ndarray) -> np.ndarray:
    """Known treatment contribution ``tau(A_dev, X)``; ``A_dev`` is exposure minus its state mean."""
    a_dev = np.asarray(a_dev, dtype=np.float64)
    if scenario == 'SB1_null_spatial':
        return np.zeros_like(a_dev)
    if scenario == 'SB2_nonlinear_interact':
        return (0.045 * a_dev + 0.032 * np.tanh(a_dev / 4.0) + 0.025 * a_dev * np.clip(z_educ, -2.0, 2.0)
                - 0.0008 * a_dev ** 2)
    if scenario == 'SB3_sign_changing':
        return 0.090 * a_dev * np.tanh(z_educ) + 0.120 * np.sin(a_dev / 3.0)
    if scenario == 'SB4_flag3_heterosked_spatial':
        return (0.040 * a_dev + 0.020 * a_dev * np.clip(z_pov, -2.0, 2.0)
                + 0.015 * np.where(np.asarray(flags) == 3, np.tanh(a_dev / 5.0), 0.0))
    raise ValueError(f'unknown Suite B scenario {scenario!r}')


def exact_mtp_truth(scenario: str, a_dev: np.ndarray, z_educ: np.ndarray, z_pov: np.ndarray, flags: np.ndarray,
                    target: np.ndarray, moved: np.ndarray, delta: float) -> float:
    """``psi_true_per_mmhg = mean_target(tau(A_d) - tau(A)) / (delta * mean_target(moved))``.

    ``A_d = A + delta`` for movers and ``A`` otherwise (shift-or-stay); the baseline and
    every error term cancel, so the truth is exact and needs no Monte Carlo. The ratio is
    taken as ``sum_target(tau(A_d) - tau(A)) / (delta * #movers)`` in exact rationals on the
    float64 effects and rounded once: two separately rounded means (``0.08 / 3`` over
    ``2 / 3``) would give ``0.04000000000000001`` where the scorer's exact zero-width interval is
    ``[0.04, 0.04]``.
    """
    target, moved = np.asarray(target, dtype=bool), np.asarray(moved, dtype=bool)
    require(np.isfinite(delta) and delta > 0 and target.any(), 'delta must be positive and targets nonempty')
    n_movers = int(moved[target].sum())
    require(n_movers > 0, 'no movers among targets')
    a_dev = np.asarray(a_dev, dtype=np.float64)
    tau_0 = treatment_effect(scenario, a_dev, z_educ, z_pov, flags)
    tau_d = treatment_effect(scenario, a_dev + np.where(moved, delta, 0.0), z_educ, z_pov, flags)
    effect = (tau_d - tau_0)[target]
    require(bool(np.isfinite(effect).all()), 'treatment effects must be finite')
    # Exact sum: every float64 is n / 2^e, so the effects are integers on one dyadic scale (fast, no rounding).
    ratios = [float(v).as_integer_ratio() for v in effect.tolist()]
    top = max(d.bit_length() - 1 for _, d in ratios)
    total = Fraction(sum(num << (top - (d.bit_length() - 1)) for num, d in ratios), 1 << top)
    return float(total / (Fraction(float(delta)) * n_movers))


def build_spatial_cholesky(coords_lat_lon: np.ndarray, *, sigma_sp: float = 0.55, range_km: float = 150.0,
                           sigma_cnty_iid: float = 0.48) -> np.ndarray:
    """Lower Cholesky factor of ``sigma_sp^2 exp(-d / range_km) + (sigma_cnty_iid^2 + 1e-6) I``.

    ``d`` is the haversine distance (km) between county centroids given in degrees. The
    defaults reproduce the real USALEEP county random-effect SD ``sqrt(0.55^2 + 0.48^2) = 0.73`` y.
    """
    coords = np.asarray(coords_lat_lon, dtype=np.float64)
    require(coords.ndim == 2 and coords.shape[1] == 2 and np.isfinite(coords).all(), 'coordinates must be finite')
    require(sigma_sp >= 0 and range_km > 0 and sigma_cnty_iid >= 0, 'invalid spatial parameters')
    K = sigma_sp ** 2 * np.exp(-haversine_km(np.radians(coords)) / range_km)
    K += (sigma_cnty_iid ** 2 + 1e-6) * np.eye(len(coords))
    return np.linalg.cholesky(K)


def fit_baseline_m0(X: np.ndarray, states: np.ndarray, y: np.ndarray, *, seed: int = 20261128,
                    n_estimators: int = 100) -> np.ndarray:
    """Out-of-bag ``m0(X, state)`` from extra trees on imputed X and state one-hots; exposure never enters."""
    X_imp = SimpleImputer(strategy='median').fit_transform(np.asarray(X, dtype=np.float64))
    _, idx = np.unique(np.asarray(states), return_inverse=True)
    features = np.hstack([X_imp, np.eye(int(idx.max()) + 1)[idx]])
    model = ExtraTreesRegressor(n_estimators=n_estimators, min_samples_leaf=10, max_features=0.7, bootstrap=True,
                                oob_score=True, n_jobs=4, random_state=seed)
    model.fit(features, np.asarray(y, dtype=np.float64))
    oob_hits = np.zeros(len(features), dtype=int)
    for sample_idx in model.estimators_samples_:
        oob_mask = np.ones(len(features), dtype=bool)
        oob_mask[sample_idx] = False
        oob_hits += oob_mask
    require(bool((oob_hits > 0).all()), 'some rows lack out-of-bag predictions; increase n_estimators')
    return np.asarray(model.oob_prediction_, dtype=np.float64)


def simulate_suite_b_outcome(scenario: str, *, m0: np.ndarray, a_dev: np.ndarray, z_educ: np.ndarray,
                             z_pov: np.ndarray, flags: np.ndarray, county_index: np.ndarray, L_county: np.ndarray,
                             seed: int, sigma_within: float = SIGMA_WITHIN) -> np.ndarray:
    """One outcome draw ``m0 + tau(A_dev) + county/spatial effect + tract noise``.

    ``county_index`` maps rows to the rows of ``L_county``. In ``SB4`` flag-3 tracts get
    1.12x tract SD and 1.15x county loading, other tracts 0.90x and 0.85x.
    """
    m0, county_index = np.asarray(m0, dtype=np.float64), np.asarray(county_index)
    require(m0.shape == np.shape(a_dev) == county_index.shape, 'simulation inputs are misaligned')
    rng = np.random.default_rng(seed)
    county_effect = (L_county @ rng.standard_normal(L_county.shape[0]))[county_index]
    tau = treatment_effect(scenario, a_dev, z_educ, z_pov, flags)
    if scenario == 'SB4_flag3_heterosked_spatial':
        f3 = np.asarray(flags) == 3
        eps = (np.where(f3, 1.15, 0.85) * county_effect
               + np.where(f3, 1.12, 0.90) * sigma_within * rng.standard_normal(len(m0)))
    else:
        eps = county_effect + sigma_within * rng.standard_normal(len(m0))
    return m0 + tau + eps


def clopper_pearson_one_sided(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact one-sided ``1 - alpha`` lower and upper bounds for a binomial proportion ``k / n``."""
    require(n > 0 and 0 <= k <= n and 0 < alpha < 1, 'invalid binomial counts')
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))
    return lo, hi


def suite_b_record(score: Mapping[str, Any], psi_true_per_mmhg: float) -> dict:
    """Repetition record from a ``within_state.score_within_state_estimate`` result (one-step, per mmHg)."""
    o = score['one_step']
    t = o.get('t_crit_state_cr1')
    return dict(status='ok', psi_true=float(psi_true_per_mmhg), est=float(o['per_mmhg']),
                se=dict(state_cr1_t=o.get('se_state_cr1_per_mmhg'),
                        state_cr1_unfloored_t=o.get('se_state_cr1_unfloored_per_mmhg'),
                        state=o.get('se_state_per_mmhg'),
                        cluster=o['se_cluster_per_mmhg'], sp100=o['se_sp100_per_mmhg'],
                        fixed_dose_sp100=o.get('se_fixed_dose_sp100_per_mmhg')),
                crit=dict(state_cr1_t=t, state_cr1_unfloored_t=t),
                df=dict(state_cr1_t=o.get('df_state_cr1')))


# ``state_cr1_state_df_t`` is the pre-Milestone-D realized-df key, kept so saved records can be re-scored.
T_INTERVAL_SE_KEYS = frozenset({'state_cr1_t', 'state_cr1_unfloored_t', 'state_cr1_state_df_t'})


def _interval(rec: Mapping[str, Any], se_key: str) -> tuple[float, float, float, float] | None:
    """``(est, se, crit, psi_true)`` for a usable ok record; ``None`` makes it a numerical failure.

    Every usable repetition must carry an explicit finite ``psi_true``, and t-interval keys
    (``T_INTERVAL_SE_KEYS``) require an explicit finite positive critical value rather than
    silently falling back to ``Z95``. A finite ``se == 0`` is a valid zero-width interval (e.g. an
    exactly linear zero-noise shift under the ratio influence): it covers iff ``est == psi_true``
    and rejects the null iff ``est != 0``; only a negative or non-finite SE is a failure.
    Every field is coerced with ``float`` first: a non-numeric value (``'NA'``, a dict, ...) makes
    the record a numerical failure under ``retain_no_retry``; it never raises.
    """
    if rec.get('status') != 'ok':
        return None
    se_map = rec.get('se') if isinstance(rec.get('se'), Mapping) else {}
    crit_map = rec.get('crit') if isinstance(rec.get('crit'), Mapping) else {}
    raw = (rec.get('est'), se_map.get(se_key),
           crit_map.get(se_key) if se_key in T_INTERVAL_SE_KEYS else crit_map.get(se_key, Z95), rec.get('psi_true'))
    values = []
    for v in raw:
        try:
            value = float(v)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(value):
            return None
        values.append(value)
    est, se, crit, psi = values
    if se < 0 or crit <= 0:
        return None
    return est, se, crit, psi


def evaluate_release_gates(records: Sequence[Mapping[str, Any]], *, scenario: str, se_key: str = 'state_cr1_t',
                           min_reps: int = RELEASE_GATES['min_repetitions_per_scenario']) -> dict:
    """Score one scenario's repetitions against the release gates (``retain_no_retry``).

    A record is a numerical failure when its status is not ``'ok'`` or its ``psi_true``,
    estimate, SE or critical value (explicitly required for ``T_INTERVAL_SE_KEYS``, default
    ``Z95`` otherwise) for ``se_key`` is missing or non-finite, or its SE is negative (a zero
    SE is a valid zero-width interval). Failures stay
    in every denominator: coverage is ``covered / n_total`` and null rejections are
    ``(rejected + failures) / n_total``, both bounded by one-sided 95% Clopper-Pearson
    (``rejection_rate`` itself counts usable repetitions only).
    Hard gates: coverage lower bound, null rejection upper bound (``SB1`` only), mean SE over
    empirical SD, the failure upper bound and the interval calibration gate
    (``interval_calibration``: ``mean(crit * se) / (Z95 * emp_sd)`` in ``[0.90, 1.15]`` and
    ``max(crit) < 20`` over usable repetitions, :data:`INTERVAL_CALIBRATION_GATE`), which
    fails on any tail explosion of the critical value that SE/SD cannot see. An exact run (zero
    empirical SD and zero mean SE, e.g. a zero-noise linear shift) has SE/SD and half-width
    ratio 1 by definition, and ``|bias| / SD`` 0 when every estimate equals ``psi_true``
    (``inf`` otherwise).
    ``|bias| / SD`` above 0.10 misses the target; above 0.20 it turns a passing verdict into
    ``INVESTIGATE``. Fewer than ``min_reps`` repetitions give ``INSUFFICIENT_REPS``.
    """
    require(scenario in SUITE_B_SCENARIOS, f'unknown Suite B scenario {scenario!r}')
    n_total = len(records)
    require(n_total > 0, 'no repetitions')
    usable = [iv for iv in (_interval(r, se_key) for r in records) if iv is not None]
    n_ok, n_fail = len(usable), n_total - len(usable)
    truths = {u[3] for u in usable}
    require(len(truths) <= 1, 'repetitions disagree on psi_true')
    psi = float(next(iter(truths))) if truths else float('nan')
    est = np.asarray([u[0] for u in usable])
    covered = sum(abs(e - p) <= c * s for e, s, c, p in usable)
    rejected = sum(abs(e) > c * s for e, s, c, _ in usable)
    emp_sd = float(np.std(est, ddof=1)) if n_ok > 1 else float('nan')
    sd_ok = np.isfinite(emp_sd) and emp_sd > 0
    mean_se = float(np.mean([u[1] for u in usable])) if n_ok else float('nan')
    bias_sd = float(abs(est.mean() - psi) / emp_sd) if sd_ok else float('nan')
    se_sd = float(mean_se / emp_sd) if sd_ok else float('nan')
    crits = np.asarray([u[2] for u in usable])
    halfwidth = float(np.mean([u[1] * u[2] for u in usable]) / (Z95 * emp_sd)) if sd_ok else float('nan')
    if n_ok > 1 and bool(np.all(est == est[0])) and mean_se == 0.0:
        # An exact run: identical estimates (zero spread; np.std of equal nonzero floats can round to ~1e-17)
        # and zero-width intervals. SE and half-width are exactly calibrated to the zero spread; bias is 0
        # when every estimate equals psi_true.
        emp_sd = 0.0
        se_sd = halfwidth = 1.0
        bias_sd = 0.0 if bool(np.all(est == psi)) else float('inf')
    max_crit = float(crits.max()) if n_ok else float('nan')
    ic = INTERVAL_CALIBRATION_GATE
    cov_lb, _ = clopper_pearson_one_sided(covered, n_total)
    _, rej_ub = clopper_pearson_one_sided(rejected + n_fail, n_total)
    _, fail_ub = clopper_pearson_one_sided(n_fail, n_total)
    g = RELEASE_GATES
    is_null = scenario == NULL_SCENARIO
    gates = dict(coverage=cov_lb >= g['coverage_lower_min'],
                 null_rejection=(rej_ub <= g['null_rejection_upper_max']) if is_null else None,
                 se_over_sd=bool(g['mean_se_over_sd_range'][0] <= se_sd <= g['mean_se_over_sd_range'][1]),
                 numerical_failure=fail_ub <= g['numerical_failure_upper_max'],
                 interval_calibration=bool(ic['mean_halfwidth_over_z_sd_range'][0] <= halfwidth
                                           <= ic['mean_halfwidth_over_z_sd_range'][1]
                                           and max_crit < ic['max_t_crit_below']))
    bias_status = ('undefined' if np.isnan(bias_sd) else 'on_target' if bias_sd <= g['abs_bias_over_sd_target']
                   else 'above_target' if bias_sd <= g['abs_bias_over_sd_investigate_above'] else 'investigate')
    if n_total < min_reps:
        verdict = 'INSUFFICIENT_REPS'
    elif not all(v for v in gates.values() if v is not None):
        verdict = 'FAIL'
    else:
        verdict = 'INVESTIGATE' if bias_status in ('investigate', 'undefined') else 'PASS'
    return dict(note=EXPLORATORY_NOTE, scenario=scenario, se_key=se_key, n_total=n_total, n_ok=n_ok,
                n_numerical_failure=n_fail, psi_true=psi, mean_est=float(est.mean()) if n_ok else float('nan'),
                emp_sd=emp_sd, abs_bias_over_sd=bias_sd, bias_status=bias_status, mean_se_over_sd=se_sd,
                mean_halfwidth_over_z_sd=halfwidth, max_t_crit=max_crit,
                p95_t_crit=float(np.percentile(crits, 95)) if n_ok else float('nan'),
                coverage=covered / n_total, coverage_lb95=cov_lb, rejection_rate=rejected / n_total,
                null_rejection_ub95=rej_ub if is_null else None, numerical_failure_ub95=fail_ub, gates=gates,
                verdict=verdict, thresholds=dict(g, interval_calibration=dict(ic)))


def format_release_gate_markdown(evaluations: Sequence[Mapping[str, Any]]) -> str:
    """Scoreboard of :func:`evaluate_release_gates` results."""
    lines = ['# Suite B release-gate scoreboard', '', f'**{EXPLORATORY_NOTE}**', '',
             '| Scenario | SE | n ok / total | psi_0 | abs(bias)/SD | SE/SD | t*SE/(z*SD) | max t | Cov95 (LB95) | '
             'Rej (UB95) | Verdict |',
             '|---|---|---|---:|---:|---:|---:|---:|---|---|---|']
    for e in evaluations:
        rej = 'n/a' if e['null_rejection_ub95'] is None else f"{e['null_rejection_ub95']:.4f}"
        lines.append(f"| `{e['scenario']}` | `{e['se_key']}` | {e['n_ok']} / {e['n_total']} | {e['psi_true']:+.5f} | "
                     f"{e['abs_bias_over_sd']:.3f} | {e['mean_se_over_sd']:.3f} | "
                     f"{e['mean_halfwidth_over_z_sd']:.3f} | "
                     f"{e['max_t_crit']:.3g} | {e['coverage']:.3f} "
                     f"({e['coverage_lb95']:.4f}) | {e['rejection_rate']:.3f} ({rej}) | `{e['verdict']}` |")
    return '\n'.join(lines) + '\n'
