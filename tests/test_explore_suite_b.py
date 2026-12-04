"""Offline tests of the exploratory Suite B calibration module: CPU only, synthetic data."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.stats import binomtest
import yaml

from oxyformer.explore import suite_b as sb
from oxyformer.explore import within_state as ws
from oxyformer.provenance import ContractError

REPO = Path(__file__).resolve().parents[1]


def covariates(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    return (rng.normal(0.0, 3.0, n), rng.normal(size=n) * 1.5, rng.normal(size=n) * 1.5,
            np.where(rng.random(n) < 0.4, 3, 1))


def test_null_scenario_truth_is_exactly_zero_and_unknown_scenarios_fail():
    a, ze, zp, fl = covariates()
    moved = np.arange(len(a)) % 3 != 0
    assert sb.exact_mtp_truth('SB1_null_spatial', a, ze, zp, fl, np.ones(len(a), bool), moved, 2.0) == 0.0
    with pytest.raises(ValueError, match='unknown Suite B scenario'):
        sb.treatment_effect('SB9', a, ze, zp, fl)
    with pytest.raises(ContractError, match='no movers'):
        sb.exact_mtp_truth('SB2_nonlinear_interact', a, ze, zp, fl, np.ones(len(a), bool), np.zeros(len(a), bool), 2.0)


def test_truth_matches_analytical_derivatives_as_delta_vanishes():
    a, ze, zp, fl = covariates(1)
    everyone = np.ones(len(a), bool)
    sech2 = lambda x: 1.0 / np.cosh(x) ** 2  # noqa: E731
    derivative = {
        'SB2_nonlinear_interact': 0.045 + 0.008 * sech2(a / 4.0) + 0.025 * np.clip(ze, -2, 2) - 0.0016 * a,
        'SB3_sign_changing': 0.090 * np.tanh(ze) + 0.040 * np.cos(a / 3.0),
        'SB4_flag3_heterosked_spatial': 0.040 + 0.020 * np.clip(zp, -2, 2) + 0.003 * sech2(a / 5.0) * (fl == 3),
    }
    for scenario, d in derivative.items():
        psi = sb.exact_mtp_truth(scenario, a, ze, zp, fl, everyone, everyone, 1e-6)
        assert psi == pytest.approx(d.mean(), abs=1e-7), scenario


def test_truth_is_exact_shift_or_stay_contrast_per_delivered_mmhg():
    a, ze, zp, fl = covariates(2, n=500)
    target = np.arange(500) < 400
    moved = np.arange(500) % 4 != 0                        # 300 of the 400 targets move: delivered = 1.5
    d = np.where(moved, 2.0, 0.0)
    tau = lambda x: 0.045 * x + 0.032 * np.tanh(x / 4) + 0.025 * x * np.clip(ze, -2, 2) - 0.0008 * x ** 2  # noqa
    expected = np.mean((tau(a + d) - tau(a))[target]) / 1.5
    assert sb.exact_mtp_truth('SB2_nonlinear_interact', a, ze, zp, fl, target, moved, 2.0) == pytest.approx(expected)


def test_spatial_cholesky_is_positive_definite_and_decays_with_distance():
    coords = np.asarray([(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 3.0), (10.0, 20.0)])
    L = sb.build_spatial_cholesky(coords)
    K = L @ L.T
    assert np.allclose(L, np.tril(L)) and (np.diag(L) > 0).all() and np.linalg.eigvalsh(K).min() > 0
    km_per_deg = np.radians(1.0) * ws.EARTH_RADIUS_KM                 # along the equator
    for j, deg in ((1, 0.5), (2, 1.0), (3, 3.0)):
        assert K[0, j] == pytest.approx(0.55 ** 2 * np.exp(-deg * km_per_deg / 150.0), rel=1e-9)
    assert K[0, 0] == pytest.approx(0.55 ** 2 + 0.48 ** 2 + 1e-6)
    assert K[0, 1] > K[0, 2] > K[0, 3] > K[0, 4] > 0
    with pytest.raises(ContractError):
        sb.build_spatial_cholesky(np.asarray([(0.0, np.nan)]))


def test_simulation_is_seeded_heteroskedastic_and_baseline_ignores_exposure():
    rng = np.random.default_rng(3)
    n, G = 3000, 30
    county_index = rng.integers(0, G, n)
    L = sb.build_spatial_cholesky(np.column_stack([rng.uniform(30, 45, G), rng.uniform(-110, -80, G)]))
    a, ze, zp, fl = covariates(3, n)
    kw = dict(m0=np.zeros(n), a_dev=a, z_educ=ze, z_pov=zp, flags=fl, county_index=county_index, L_county=L)
    y1 = sb.simulate_suite_b_outcome('SB1_null_spatial', seed=11, **kw)
    np.testing.assert_array_equal(y1, sb.simulate_suite_b_outcome('SB1_null_spatial', seed=11, **kw))
    y2 = sb.simulate_suite_b_outcome('SB2_nonlinear_interact', seed=11, **kw)
    np.testing.assert_allclose(y2 - y1, sb.treatment_effect('SB2_nonlinear_interact', a, ze, zp, fl))
    y4 = sb.simulate_suite_b_outcome('SB4_flag3_heterosked_spatial', seed=11, **kw)
    tau4 = sb.treatment_effect('SB4_flag3_heterosked_spatial', a, ze, zp, fl)
    assert np.std((y4 - tau4)[fl == 3]) > 1.15 * np.std((y4 - tau4)[fl == 1])

    X = rng.normal(size=(400, 3))
    states = np.repeat(['01', '02'], 200)
    y = X[:, 0] + (states == '02') * 2.0 + rng.normal(0, 0.1, 400)
    m0 = sb.fit_baseline_m0(X, states, y, n_estimators=30)
    # One tree leaves rows without OOB predictions: sklearn warns, and the guard then refuses the fit.
    with pytest.warns(UserWarning, match='do not have OOB scores'):
        with pytest.raises(ContractError, match='lack out-of-bag predictions'):
            sb.fit_baseline_m0(np.zeros((100, 1)), np.repeat('01', 100), np.full(100, 10.0), n_estimators=1)
    assert m0.shape == (400,) and np.corrcoef(m0, y)[0, 1] > 0.8


def test_clopper_pearson_matches_exact_binomial_bounds():
    for k, n in ((0, 20), (20, 20), (950, 1000), (7, 31)):
        lo, hi = sb.clopper_pearson_one_sided(k, n)
        ci = binomtest(k, n).proportion_ci(confidence_level=0.90, method='exact')
        assert lo == pytest.approx(ci.low, abs=1e-12) and hi == pytest.approx(ci.high, abs=1e-12)
    assert sb.clopper_pearson_one_sided(0, 20)[1] == pytest.approx(1 - 0.05 ** (1 / 20))
    assert sb.clopper_pearson_one_sided(20, 20)[0] == pytest.approx(0.05 ** (1 / 20))
    with pytest.raises(ContractError):
        sb.clopper_pearson_one_sided(5, 4)


def test_release_gate_thresholds_match_approvals_yaml():
    gates = yaml.safe_load((REPO / 'configs/approvals.yaml').read_text())['owner_decisions']['release_gates']
    g = sb.RELEASE_GATES
    assert g['min_repetitions_per_scenario'] == gates['min_repetitions_per_scenario']
    assert g['coverage_lower_min'] == gates['coverage_one_sided_95_lower_bound_min']
    assert g['null_rejection_upper_max'] == gates['null_rejection_upper_bound_max']
    assert g['abs_bias_over_sd_target'] == gates['abs_bias_over_empirical_sd_target']
    assert g['abs_bias_over_sd_investigate_above'] == gates['abs_bias_over_empirical_sd_investigate_above']
    assert list(g['mean_se_over_sd_range']) == gates['mean_se_over_empirical_sd_range']
    assert g['numerical_failure_upper_max'] == gates['numerical_failure_upper_bound_max']


def records(n, psi=0.0, se=1.0, seed=0, crit=ws.Z95):
    est = psi + np.random.default_rng(seed).normal(size=n)
    out = [dict(status='ok', psi_true=psi, est=float(e), se=dict(state_cr1_t=se)) for e in est]
    if crit is not None:
        for r in out:
            r['crit'] = dict(state_cr1_t=crit)
    return out


def test_retain_no_retry_failures_count_against_coverage_and_toward_null_rejection():
    recs = [dict(status='ok', psi_true=0.0, est=0.1, se=dict(state_cr1_t=1.0), crit=dict(state_cr1_t=2.0))] * 8
    recs += [dict(status='numerical_failure', rep_id=8),
             dict(status='ok', psi_true=0.0, est=0.2, se=dict(state_cr1_t=None))]       # CR1 undefined
    ev = sb.evaluate_release_gates(recs, scenario='SB1_null_spatial', min_reps=10)
    assert ev['n_total'] == 10 and ev['n_ok'] == 8 and ev['n_numerical_failure'] == 2
    assert ev['coverage'] == 0.8 and ev['coverage_lb95'] == pytest.approx(sb.clopper_pearson_one_sided(8, 10)[0])
    assert ev['null_rejection_ub95'] == pytest.approx(sb.clopper_pearson_one_sided(2, 10)[1])
    assert ev['numerical_failure_ub95'] == pytest.approx(sb.clopper_pearson_one_sided(2, 10)[1])
    assert ev['verdict'] == 'FAIL' and ev['gates']['numerical_failure'] is False
    assert ev['note'] == sb.EXPLORATORY_NOTE


def test_release_gate_pass_fail_and_insufficient_verdicts():
    good = sb.evaluate_release_gates(records(1000, seed=1, crit=ws.Z95), scenario='SB1_null_spatial')
    assert good['verdict'] == 'PASS' and all(good['gates'].values())
    assert good['coverage_lb95'] >= 0.925 and good['null_rejection_ub95'] <= 0.075
    assert 0.9 <= good['mean_se_over_sd'] <= 1.1 and good['bias_status'] == 'on_target'
    narrow = sb.evaluate_release_gates(records(1000, psi=0.05, se=0.7, seed=1), scenario='SB2_nonlinear_interact')
    assert narrow['verdict'] == 'FAIL' and narrow['gates']['coverage'] is False
    assert narrow['gates']['se_over_sd'] is False and narrow['gates']['null_rejection'] is None
    biased = [dict(r, est=r['est'] + 0.3) for r in records(1000, seed=2)]
    inv = sb.evaluate_release_gates(biased, scenario='SB3_sign_changing', se_key='state_cr1_t')
    assert inv['bias_status'] == 'investigate' and inv['verdict'] in ('INVESTIGATE', 'FAIL')
    few = sb.evaluate_release_gates(records(50, seed=3), scenario='SB1_null_spatial')
    assert few['verdict'] == 'INSUFFICIENT_REPS'
    with pytest.raises(ContractError, match='disagree'):
        sb.evaluate_release_gates(records(5) + records(5, psi=1.0), scenario='SB2_nonlinear_interact')
    md = sb.format_release_gate_markdown([good, narrow])
    assert sb.EXPLORATORY_NOTE in md and '`PASS`' in md and '`FAIL`' in md


def test_suite_b_record_reads_state_cr1_t_from_a_within_state_score():
    rng = np.random.default_rng(6)
    n = 300
    counties = np.asarray([f'{s:02d}{c:03d}' for s, c in zip(rng.integers(1, 7, n), rng.integers(0, 5, n))])
    y, mu_a = rng.normal(size=n), np.zeros(n)
    score = ws.score_within_state_estimate('x', y, mu_a, mu_a, np.exp(rng.normal(0, 0.3, n)), np.arange(n) % 5,
                                           counties, {}, 2.0, states=np.asarray([c[:2] for c in counties]))
    rec = sb.suite_b_record(score, 0.0)
    assert rec['est'] == score['one_step']['per_mmhg']
    assert rec['se']['state_cr1_t'] == score['one_step']['se_state_cr1_per_mmhg']
    assert rec['crit']['state_cr1_t'] == score['one_step']['t_crit_state_cr1']
    assert rec['se']['state_cr1_unfloored_t'] == score['one_step']['se_state_cr1_unfloored_per_mmhg']
    assert rec['se']['state_cr1_t'] >= max(rec['se']['cluster'], rec['se']['sp100'])     # cluster/Conley floor
    assert rec['df']['state_cr1_t'] >= 1.0
    ev = sb.evaluate_release_gates([rec], scenario='SB1_null_spatial', min_reps=1)
    assert ev['n_ok'] == 1 and ev['coverage'] == float(abs(rec['est']) <= rec['crit']['state_cr1_t']
                                                       * rec['se']['state_cr1_t'])
    ev_st = sb.evaluate_release_gates([rec], scenario='SB1_null_spatial', se_key='state_cr1_unfloored_t', min_reps=1)
    assert ev_st['n_ok'] == 1 and ev_st['n_numerical_failure'] == 0


def test_evaluate_release_gates_rejects_missing_psi_true():
    """Review counterexamples: records omitting psi_true are unusable (never borrow another record's truth)."""
    recs = [{'status': 'ok', 'est': 0.0, 'se': {'state_cr1_t': 1.0}, 'crit': {'state_cr1_t': ws.Z95}} for _ in range(10)]
    ev_none = sb.evaluate_release_gates(recs, scenario='SB2_nonlinear_interact', min_reps=10)
    assert ev_none['n_ok'] == 0 and ev_none['n_numerical_failure'] == 10 and ev_none['verdict'] == 'FAIL'
    recs[0]['psi_true'] = 0.0
    ev_one = sb.evaluate_release_gates(recs, scenario='SB1_null_spatial', min_reps=10)
    assert ev_one['n_ok'] == 1 and ev_one['n_numerical_failure'] == 9 and ev_one['verdict'] == 'FAIL'
    ev_inf = sb.evaluate_release_gates(
        [{'status': 'ok', 'psi_true': 0.0, 'est': 0.0, 'se': {'state_cr1_t': 1.0}, 'crit': {'state_cr1_t': 2.0}},
         {'status': 'numerical_failure', 'psi_true': float('inf')}],
        scenario='SB1_null_spatial', min_reps=2,
    )
    assert ev_inf['n_ok'] == 1 and ev_inf['n_numerical_failure'] == 1 and ev_inf['n_total'] == 2


def test_evaluate_release_gates_rejects_missing_t_critical_value():
    """Review counterexample: missing crit for state_cr1_t marks records unusable rather than substituting Z95."""
    recs = [{'status': 'ok', 'psi_true': 0.0, 'est': e, 'se': {'state_cr1_t': 1.0}} for e in (0.0, 3.0)]
    ev = sb.evaluate_release_gates(recs, scenario='SB1_null_spatial', se_key='state_cr1_t', min_reps=2)
    assert ev['n_ok'] == 0 and ev['n_numerical_failure'] == 2 and ev['verdict'] == 'FAIL'


def test_new_modules_import_without_tabicl_torch_or_wandb():
    code = ('import sys, oxyformer.explore.suite_b, oxyformer.explore.us_lung; '
            'heavy = {"tabicl", "torch", "wandb"} & set(sys.modules); assert not heavy, heavy')
    env = dict(os.environ, PYTHONPATH=str(REPO / 'src'))
    subprocess.run([sys.executable, '-c', code], check=True, env=env)


def test_interval_calibration_gate_catches_critical_value_tail_explosions():
    """Audit C1: the SE/SD gate ignored t_crit, so df < 1 draws (max t_crit 6.15e8) passed it unnoticed."""
    base = records(1000, seed=4, crit=ws.Z95)
    ok = sb.evaluate_release_gates(base, scenario='SB2_nonlinear_interact')
    assert ok['gates']['interval_calibration'] and 0.9 <= ok['mean_halfwidth_over_z_sd'] <= 1.15
    assert ok['max_t_crit'] == pytest.approx(ws.Z95) and ok['thresholds']['interval_calibration'][
        'max_t_crit_below'] == 20.0
    exploded = [dict(r, crit=dict(state_cr1_t=6.15e8)) if i == 17 else r for i, r in enumerate(base)]
    ev = sb.evaluate_release_gates(exploded, scenario='SB2_nonlinear_interact')
    assert ev['gates']['se_over_sd'] and ev['gates']['coverage']               # what the old gates saw
    assert not ev['gates']['interval_calibration'] and ev['verdict'] == 'FAIL' and ev['max_t_crit'] == 6.15e8
    wide = [dict(r, crit=dict(state_cr1_t=12.706)) for r in base]              # every draw at df = 1
    ev_wide = sb.evaluate_release_gates(wide, scenario='SB1_null_spatial')
    assert ev_wide['max_t_crit'] < 20 and ev_wide['mean_halfwidth_over_z_sd'] > 6
    assert not ev_wide['gates']['interval_calibration'] and ev_wide['verdict'] == 'FAIL'
    md = sb.format_release_gate_markdown([ok, ev])
    assert 't*SE/(z*SD)' in md and '6.15e+08' in md


def test_exact_zero_width_intervals_are_usable_not_failures_or_rejections():
    """Review counterexample (terra): se == 0 with est == psi_true == 0 counted as a failure and a null rejection."""
    recs = records(1000, seed=9, crit=ws.Z95)
    for i in range(5):
        recs[i] = dict(status='ok', psi_true=0.0, est=0.0, se=dict(state_cr1_t=0.0), crit=dict(state_cr1_t=ws.Z95))
    ev = sb.evaluate_release_gates(recs, scenario='SB1_null_spatial')
    assert ev['n_ok'] == 1000 and ev['n_numerical_failure'] == 0
    usable = [r for r in recs if r['se']['state_cr1_t'] is not None]
    covered = sum(abs(r['est']) <= r['crit']['state_cr1_t'] * r['se']['state_cr1_t'] for r in usable)
    rejected = sum(abs(r['est']) > r['crit']['state_cr1_t'] * r['se']['state_cr1_t'] for r in usable)
    assert ev['coverage'] == covered / 1000 and ev['rejection_rate'] == rejected / 1000
    assert sb._interval(recs[0], 'state_cr1_t') == (0.0, 0.0, ws.Z95, 0.0)
    off = dict(recs[0], est=0.1)                                       # zero width but off the truth: misses
    assert sb._interval(off, 'state_cr1_t') is not None
    assert sb._interval(dict(recs[0], se=dict(state_cr1_t=-1e-9)), 'state_cr1_t') is None


def test_an_exact_zero_variance_zero_width_run_passes():
    """Review round 3 counterexample (terra): est == psi_true and se == 0 everywhere gave NaN SE/SD and FAIL."""
    exact = [dict(status='ok', psi_true=0.0, est=0.0, se=dict(state_cr1_t=0.0), crit=dict(state_cr1_t=12.7))
             for _ in range(1000)]
    ev = sb.evaluate_release_gates(exact, scenario='SB1_null_spatial')
    assert ev['emp_sd'] == 0.0 and ev['mean_se_over_sd'] == 1.0 and ev['mean_halfwidth_over_z_sd'] == 1.0
    assert ev['abs_bias_over_sd'] == 0.0 and ev['bias_status'] == 'on_target' and ev['coverage'] == 1.0
    assert all(ev['gates'].values()) and ev['verdict'] == 'PASS'
    off = [dict(r, est=0.1, psi_true=0.1) for r in exact]                # exact at a nonzero truth: still PASS
    assert sb.evaluate_release_gates(off, scenario='SB2_nonlinear_interact')['verdict'] == 'PASS'
    wrong = [dict(r, est=0.1) for r in exact]                            # zero width around the wrong value
    bad = sb.evaluate_release_gates(wrong, scenario='SB2_nonlinear_interact')
    assert bad['coverage'] == 0.0 and bad['bias_status'] == 'investigate' and bad['verdict'] == 'FAIL'
    tail = [dict(r, crit=dict(state_cr1_t=25.0)) for r in exact]         # the t-tail cap still binds
    assert not sb.evaluate_release_gates(tail, scenario='SB1_null_spatial')['gates']['interval_calibration']
    spread = [dict(r, est=e) for r, e in zip(exact, np.random.default_rng(0).normal(size=1000))]
    spread_ev = sb.evaluate_release_gates(spread, scenario='SB1_null_spatial')
    assert spread_ev['mean_se_over_sd'] == 0.0 and not spread_ev['gates']['se_over_sd']   # zero SE, real spread



def test_non_numeric_fields_are_numerical_failures_not_type_errors():
    """astra: np.isfinite('NA') raised TypeError instead of counting a retain_no_retry failure."""
    ok = dict(status='ok', est=0., psi_true=0., se={'cluster': 0.})
    ev = sb.evaluate_release_gates([ok] * 999 + [dict(ok, se={'cluster': 'NA'})], scenario='SB1_null_spatial',
                                   se_key='cluster')
    assert ev['n_numerical_failure'] == 1 and ev['n_ok'] == 999
    for bad in (dict(ok, est='NA'), dict(ok, psi_true=None), dict(ok, se='NA'), dict(ok, crit={'cluster': 'x'}),
                dict(ok, est=[1.0]), dict(ok, se={'cluster': float('nan')})):
        assert sb._interval(bad, 'cluster') is None
    assert sb._interval(dict(ok, est='0.5', psi_true='0.5'), 'cluster') == (0.5, 0.0, ws.Z95, 0.5)   # numeric text


def test_exact_truth_is_one_ratio_of_target_sums():
    """astra: mean 0.08/3 over mean 2/3, rounded separately, gave 0.04000000000000001, not the scorer's 0.04."""
    z = np.zeros(3)
    for m in ([True, False, False], [True, True, False], [True, True, True]):
        assert sb.exact_mtp_truth('SB4_flag3_heterosked_spatial', z, z, z, np.ones(3), np.ones(3, bool),
                                  np.asarray(m), 2.) == 0.04
    m = np.array([True, False, False])
    old = float(np.mean(np.where(m, 0.08, 0.0))) / float(2.0 * m.mean())
    assert old == 0.04000000000000001                                               # the separately rounded means
    y = np.zeros(3)
    s = ws.score_within_state_estimate('x', y, y, 0.08 * m, np.ones(3), np.arange(3) % 2, np.arange(3).astype(str),
                                       {}, float(2.0 * m.mean()), moved=m, delta=2)
    assert s['one_step']['per_mmhg'] == 0.04 and s['one_step']['se_cluster_per_mmhg'] == 0.0   # [0.04, 0.04]
    truth = sb.exact_mtp_truth('SB4_flag3_heterosked_spatial', z, z, z, np.ones(3), np.ones(3, bool), m, 2.)
    ev = sb.evaluate_release_gates([sb.suite_b_record(s, truth)] * 1000, scenario='SB4_flag3_heterosked_spatial',
                                   se_key='cluster')
    assert ev['verdict'] == 'PASS' and ev['coverage'] == 1.0
    stale = sb.evaluate_release_gates([sb.suite_b_record(s, old)] * 1000, scenario='SB4_flag3_heterosked_spatial',
                                      se_key='cluster')
    assert stale['coverage'] == 0.0 and stale['verdict'] != 'PASS'
