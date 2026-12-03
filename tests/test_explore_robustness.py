"""Offline tests of the exploratory robustness diagnostics and their within-state / anchor harmonisation."""
import json

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from oxyformer.estimation.targeting import fit_fluctuation, fit_weighted_intercept
from oxyformer.explore import anchors as an
from oxyformer.explore import robustness as rb
from oxyformer.explore import within_state as ws
from oxyformer.provenance import ContractError


def nuisances(seed=0, n=400, n_clusters=40, n_states=6, binary=False):
    rng = np.random.default_rng(seed)
    clusters = np.asarray([f'c{i:03d}' for i in rng.integers(0, n_clusters, n)])
    states = np.asarray([f's{int(c[1:]) % n_states}' for c in clusters])
    if binary:
        mu_a = expit(rng.normal(0.0, 1.0, n))
        mu_d = np.clip(mu_a + rng.uniform(0.0, 0.05, n), 0.01, 0.99)
        y = (rng.random(n) < mu_a).astype(float)
    else:
        mu_a = rng.normal(0.0, 1.0, n)
        mu_d = mu_a + 0.3 + rng.normal(0.0, 0.05, n)
        y = mu_a + rng.normal(0.2, 1.0, n)
    r_a, r_d = np.exp(rng.normal(0.0, 0.4, n)), np.exp(rng.normal(0.1, 0.4, n))
    return dict(y=y, mu_a=mu_a, mu_d=mu_d, r_a=r_a, r_d=r_d, clusters=clusters, states=states, rng=rng)


def call_cv(v, **kwargs):
    return rb.cv_tmle_confirmation(v['y'], v['mu_a'], v['mu_d'], v['r_a'], v['r_d'], **kwargs)


def linearised_scores(f, v, q, likelihood):
    """Independent reference: (mu_d* - y) + kappa_r r_a (y - mu_a*), kappa_r = E_q[r_d mu_d*'] / E_q[r_a^2 mu_a*']."""
    fa, fd = np.asarray(f.mu_a), np.asarray(f.mu_d)
    da, dd = (np.ones_like(fa), np.ones_like(fd)) if likelihood == 'identity' else (fa * (1 - fa), fd * (1 - fd))
    kappa_r = (q @ (v['r_d'] * dd)) / (q @ (v['r_a'] ** 2 * da))
    return fd - v['y'] + kappa_r * v['r_a'] * (v['y'] - fa), kappa_r


# ---------------------------------------------------------------------------
# cv_tmle_confirmation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('binary', [False, True])
def test_cv_tmle_is_fit_fluctuation_with_exact_cluster_and_state_inference(binary):
    v = nuisances(binary=binary)
    lik = 'logistic' if binary else 'identity'
    n, delivered = len(v['y']), 1.4
    res = call_cv(v, delivered_shift=delivered, likelihood=lik, clusters=v['clusters'], states=v['states'])
    f = fit_fluctuation(v['mu_a'], v['mu_d'], v['r_a'], v['r_d'], v['y'], np.ones(n), lik)
    assert res['likelihood'] == lik and res['status'] == f.status == 'converged'
    assert res['psi'] == f.value and res['cv_tmle_per_mmhg'] == pytest.approx(f.value / delivered, rel=1e-14)
    assert res['epsilon'] == f.epsilon and abs(res['moment']) < 1e-10
    one = np.mean((v['mu_d'] - v['mu_a']) + (v['r_a'] - 1.0) * (v['y'] - v['mu_a']))
    assert res['one_step_per_mmhg'] == pytest.approx(one / delivered, rel=1e-12)
    assert res['abs_diff_per_mmhg'] == pytest.approx(abs(f.value - one) / delivered, rel=1e-10)
    scores, kappa_r = linearised_scores(f, v, np.full(n, 1.0 / n), lik)
    assert res['linearisation_factor'] == pytest.approx(kappa_r, rel=1e-12) and kappa_r != pytest.approx(1.0)
    u = (scores - f.value) / n / delivered                         # q (score - value) per mmHg
    assert abs(u.sum()) < 1e-12
    _, inverse = np.unique(v['clusters'], return_inverse=True)
    U = np.bincount(inverse, weights=u)
    assert res['se_cluster_per_mmhg'] == pytest.approx(np.sqrt(np.sum(U ** 2)), rel=1e-10)
    conley = ws.compute_conley_inference(n * u, v['clusters'], {})
    assert res['g_eff_cluster'] == pytest.approx(conley['g_eff']) and res['s_max_cluster'] == pytest.approx(
        conley['s_max'])
    assert res['diff_over_se_cluster'] == pytest.approx(
        (res['cv_tmle_per_mmhg'] - res['one_step_per_mmhg']) / res['se_cluster_per_mmhg'])
    state = ws.compute_state_cluster_inference(n * u, v['states'], r_a=v['r_a'], se_floor=res['se_cluster_per_mmhg'])
    block = res['state_cr1']
    assert block['se_state_cr1_per_mmhg'] == pytest.approx(state['se_state_cr1'], rel=1e-10)
    assert block['se_state_cr1_per_mmhg'] >= res['se_cluster_per_mmhg']          # cluster floor
    assert block['t_crit_state_cr1'] == pytest.approx(state['t_crit'], rel=1e-10)
    assert block['g_star_design'] == pytest.approx(state['g_star_design'], rel=1e-10) and block['df_state'] >= 1
    assert block['g_eff_state_realized'] == pytest.approx(state['g_eff_state_realized'], rel=1e-10)
    assert res['diagnostic_only'] is True and res['estimator'] == 'r_d_clever_covariate_cv_tmle'
    riesz = ws.riesz_diagnostics(v['r_a'], v['r_d'])
    assert res['kappa'] == pytest.approx(riesz['kappa']) and res['ulsif'] == pytest.approx(riesz['ulsif'])
    b, se, t = res['cv_tmle_per_mmhg'], block['se_state_cr1_per_mmhg'], block['t_crit_state_cr1']
    assert block['ci95_state_cr1_t_per_mmhg'] == pytest.approx([b - t * se, b + t * se])
    assert json.loads(json.dumps(res, allow_nan=False))['likelihood'] == lik
    bare = call_cv(v, delivered_shift=delivered, likelihood=lik)
    assert bare['se_cluster_per_mmhg'] is None and bare['state_cr1'] is None and bare['diff_over_se_cluster'] is None


def test_cv_tmle_weights_scale_free_and_equal_to_row_replication():
    v = nuisances(seed=1, n=120)
    base = call_cv(v, delivered_shift=2.0, clusters=v['clusters'], states=v['states'])
    scaled = call_cv(v, delivered_shift=2.0, weights=np.full(120, 3.0), clusters=v['clusters'], states=v['states'])
    for key in ('cv_tmle_per_mmhg', 'one_step_per_mmhg', 'se_cluster_per_mmhg', 'g_eff_cluster'):
        assert scaled[key] == pytest.approx(base[key], rel=1e-12)
    reps = v['rng'].integers(1, 4, 120)
    weighted = call_cv(v, delivered_shift=2.0, weights=reps.astype(float), clusters=v['clusters'], states=v['states'])
    rep = {k: np.repeat(v[k], reps) for k in ('y', 'mu_a', 'mu_d', 'r_a', 'r_d', 'clusters', 'states')}
    replicated = call_cv(rep, delivered_shift=2.0, clusters=rep['clusters'], states=rep['states'])
    for key in ('cv_tmle_per_mmhg', 'one_step_per_mmhg', 'epsilon', 'se_cluster_per_mmhg', 'g_eff_cluster'):
        assert weighted[key] == pytest.approx(replicated[key], rel=1e-10)
    # The unscaled state SE is replication-invariant; the design df is not (weights enter as q^2, copies as q).
    assert weighted['state_cr1']['se_state_cr1_unfloored_per_mmhg'] / np.sqrt(
        weighted['state_cr1']['df_eff_state'] / weighted['state_cr1']['df_state']) == pytest.approx(
        replicated['state_cr1']['se_state_cr1_unfloored_per_mmhg'] / np.sqrt(
            replicated['state_cr1']['df_eff_state'] / replicated['state_cr1']['df_state']), rel=1e-10)
    with pytest.raises(ContractError, match='nonnegative with a positive sum'):
        call_cv(v, delivered_shift=2.0, weights=np.zeros(120))


def test_cv_tmle_equals_one_step_when_the_initial_fit_already_solves_the_moment():
    v = nuisances(seed=2)
    e = v['rng'].normal(0.0, 1.0, len(v['y']))
    e -= v['r_a'] * np.mean(v['r_a'] * e) / np.mean(v['r_a'] ** 2)       # mean(r_a (y - mu_a)) = 0
    v['mu_a'] = v['y'] - e
    res = call_cv(v, delivered_shift=1.0)
    assert abs(res['epsilon']) < 1e-12 and res['abs_diff_per_mmhg'] < 1e-12


def test_logistic_cv_tmle_clips_only_boundary_predictions_and_requires_binary_outcomes():
    v = nuisances(seed=3, binary=True)
    v['mu_a'][:3], v['mu_d'][5] = [0.0, 1.0, 1.5e-7], 1.0           # 1.5e-7 is interior: never clipped
    res = call_cv(v, delivered_shift=1.0, likelihood='logistic', clip_eps=1e-6)
    assert (res['n_clipped_mu_a'], res['n_clipped_mu_d']) == (2, 1)
    mu_a, mu_d = v['mu_a'].copy(), v['mu_d'].copy()
    mu_a[:2], mu_d[5] = [1e-6, 1 - 1e-6], 1 - 1e-6
    f = fit_fluctuation(mu_a, mu_d, v['r_a'], v['r_d'], v['y'], np.ones(len(mu_a)), 'logistic')
    assert res['psi'] == f.value
    one = np.mean((v['mu_d'] - v['mu_a']) + (v['r_a'] - 1.0) * (v['y'] - v['mu_a']))    # unclipped reference
    assert res['one_step_per_mmhg'] == pytest.approx(one, rel=1e-12)
    with pytest.raises(ContractError, match='0/1 outcomes'):
        call_cv(dict(v, y=v['y'] + 0.5), delivered_shift=1.0, likelihood='logistic')
    with pytest.raises(ContractError, match='unsupported likelihood'):
        call_cv(v, delivered_shift=1.0, likelihood='poisson')


def test_cv_tmle_row_shifts_give_the_ratio_estimand_and_its_influence():
    v = nuisances(seed=4)
    n, delta = len(v['y']), 2.0
    moved = v['rng'].random(n) < 0.6
    w = v['rng'].uniform(0.5, 2.0, n)
    q = w / w.sum()
    s = delta * moved
    s_bar = float(q @ s)
    res = call_cv(v, delivered_shift=s_bar, weights=w, row_shifts=s, clusters=v['clusters'])
    f = fit_fluctuation(v['mu_a'], v['mu_d'], v['r_a'], v['r_d'], v['y'], w, 'identity')
    beta = f.value / s_bar
    assert res['cv_tmle_per_mmhg'] == pytest.approx(beta, rel=1e-12)
    u = q * (linearised_scores(f, v, q, 'identity')[0] - beta * s) / s_bar
    _, inverse = np.unique(v['clusters'], return_inverse=True)
    assert res['se_cluster_per_mmhg'] == pytest.approx(np.sqrt(np.sum(np.bincount(inverse, weights=u) ** 2)),
                                                       rel=1e-9)
    with pytest.raises(ContractError, match='weighted mean row shift'):
        call_cv(v, delivered_shift=s_bar * 1.01, weights=w, row_shifts=s)


# ---------------------------------------------------------------------------
# leave_one_group_out_audit
# ---------------------------------------------------------------------------

def brute_force_loo(phi, groups, w, s):
    out = {}
    for g in np.unique(groups):
        keep = groups != g
        if w[~keep].sum() > 0 and (w[keep] * s[keep]).sum() > 0:
            out[g] = np.sum(w[keep] * phi[keep]) / np.sum(w[keep] * s[keep])
    return out


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize('ratio', [False, True])
def test_loo_matches_brute_force_recomputation(weighted, ratio):
    v = nuisances(seed=5, n=300, n_clusters=25)
    rng, n = v['rng'], 300
    phi = rng.normal(0.2, 1.0, n)
    w = rng.uniform(0.2, 3.0, n) if weighted else np.ones(n)
    s = 2.0 * (rng.random(n) < 0.5) if ratio else np.full(n, 1.3)
    delivered = float(w @ s / w.sum())
    res = rb.leave_one_group_out_audit(phi, v['clusters'], delivered_shift=delivered,
                                       weights=w if weighted else None, row_shifts=s if ratio else None, top_k=500)
    expected = brute_force_loo(phi, v['clusters'], w, s)
    full = float(w @ phi / (w @ s))
    assert res['full_per_mmhg'] == pytest.approx(full, rel=1e-12)
    got = {e['group']: e['loo_per_mmhg'] for e in res['top_influential']}
    assert got.keys() == expected.keys() and res['n_groups'] == len(expected)
    for g, value in expected.items():
        assert got[g] == pytest.approx(value, rel=1e-10)
    assert res['min_loo_per_mmhg'] == pytest.approx(min(expected.values()), rel=1e-10)
    assert res['max_loo_per_mmhg'] == pytest.approx(max(expected.values()), rel=1e-10)
    assert expected[res['min_group']] == pytest.approx(res['min_loo_per_mmhg'])
    for e in res['top_influential']:
        assert e['shift_per_mmhg'] == pytest.approx(e['loo_per_mmhg'] - full, abs=1e-12)
    shares = [e['s_g'] for e in res['top_influential']]
    assert shares == sorted(shares, reverse=True) and sum(shares) == pytest.approx(1.0)


def test_loo_shares_and_g_eff_match_conley_concentration():
    v = nuisances(seed=6, n=250, n_clusters=30)
    phi, w = v['rng'].normal(0.0, 1.0, 250), v['rng'].uniform(0.5, 2.0, 250)
    q = w / w.sum()
    res = rb.leave_one_group_out_audit(phi, v['clusters'], delivered_shift=1.0, weights=w, top_k=5)
    conley = ws.compute_conley_inference(250 * q * (phi - q @ phi), v['clusters'], {})
    assert res['g_eff'] == pytest.approx(conley['g_eff'], rel=1e-10)
    assert res['s_max'] == pytest.approx(conley['s_max'], rel=1e-10)
    assert [e['group'] for e in res['top_influential']] == [c['county'] for c in conley['top5_counties']]
    assert [e['s_g'] for e in res['top_influential']] == pytest.approx([c['s_g'] for c in conley['top5_counties']])


def test_loo_sign_flip_ties_zero_weight_groups_and_rejections():
    phi = np.asarray([10.0, 10.0, -1.0, -1.0, -1.0, -1.0])
    groups = np.asarray(['b', 'b', 'a', 'a', 'c', 'c'])
    res = rb.leave_one_group_out_audit(phi, groups, delivered_shift=1.0)
    assert res['full_per_mmhg'] == pytest.approx(16.0 / 6.0) and res['sign_flips_on_any_drop'] is True
    assert res['min_group'] == 'b' and res['min_loo_per_mmhg'] == pytest.approx(-1.0)
    assert res['max_group'] == 'a'                                         # tie between a and c -> first label
    assert [e['group'] for e in res['top_influential']] == ['b', 'a', 'c']   # equal s_g for a, c -> by label
    assert rb.leave_one_group_out_audit(np.ones(6), groups, delivered_shift=1.0)['sign_flips_on_any_drop'] is False
    assert rb.leave_one_group_out_audit(np.asarray([2.0, 2.0, -1.0, -1.0, -1.0, -1.0]), groups, delivered_shift=1.0)[
        'sign_flips_on_any_drop'] is False                                 # psi_full == 0
    zero = rb.leave_one_group_out_audit(phi, groups, delivered_shift=1.0, weights=[1, 1, 1, 1, 0, 0])
    assert zero['n_groups'] == 2 and {e['group'] for e in zero['top_influential']} == {'a', 'b'}
    with pytest.raises(ContractError, match='at least two groups'):
        rb.leave_one_group_out_audit(phi, np.full(6, 'a'), delivered_shift=1.0)
    with pytest.raises(ContractError, match='at least two groups'):
        rb.leave_one_group_out_audit(phi, groups, delivered_shift=1.0, weights=[1, 1, 0, 0, 0, 0])
    stays = rb.leave_one_group_out_audit(phi, groups, delivered_shift=0.5, row_shifts=[0, 0, 0, 0, 1.5, 1.5])
    assert stays['n_undefined_loo'] == 1                                   # dropping c leaves no mover
    assert next(e for e in stays['top_influential'] if e['group'] == 'c')['loo_per_mmhg'] is None


def test_loo_never_cancels_when_weights_span_many_orders_of_magnitude():
    """Review counterexample: scores [2, 3], weights [1e20, 1]; W - W_a == 0.0 made group a's LOO undefined."""
    res = rb.leave_one_group_out_audit([2.0, 3.0], ['a', 'b'], delivered_shift=1.0, weights=[1e20, 1.0], top_k=2)
    loo = {e['group']: e['loo_per_mmhg'] for e in res['top_influential']}
    assert res['n_undefined_loo'] == 0 and loo == {'a': 3.0, 'b': 2.0}
    assert (res['min_group'], res['min_loo_per_mmhg']) == ('b', 2.0)
    assert (res['max_group'], res['max_loo_per_mmhg']) == ('a', 3.0)
    moved = rb.leave_one_group_out_audit([2.0, 3.0, 5.0], ['a', 'b', 'b'], delivered_shift=1e20 / (1e20 + 2),
                                         weights=[1e20, 1.0, 1.0], row_shifts=[1.0, 0.0, 0.0])
    assert moved['n_undefined_loo'] == 1                                  # dropping a leaves no mover, exactly
    assert rb._all_but_one(np.asarray([1e20, 1.0, 1e-20])).tolist() == [1.0 + 1e-20, 1e20, 1e20 + 1.0]


def test_loo_group_influence_never_subtracts_a_rounded_beta():
    """Review counterexample: weights [1e20, 1] round beta to 2.0, which gave shares [0, 1] and G_eff 1."""
    res = rb.leave_one_group_out_audit([2.0, 3.0], ['a', 'b'], delivered_shift=1.0, weights=[1e20, 1.0], top_k=2)
    assert sorted(e['s_g'] for e in res['top_influential']) == [0.5, 0.5]
    assert res['g_eff'] == 2.0 and res['s_max'] == 0.5
    three = rb.leave_one_group_out_audit([2.0, 3.0, 7.0], ['a', 'b', 'c'], delivered_shift=1.0,
                                         weights=[1e20, 1.0, 1.0], row_shifts=[1.0, 1.0, 1.0], top_k=3)
    # U_g * S = num_g shift_{-g} - shift_g num_{-g}: -6e20, ~1e20 and ~5e20 (the old form gave a share 0)
    U = {'a': 2e20 * 2.0 - 1e20 * 10.0, 'b': 3.0 * 1e20 - 2e20, 'c': 7.0 * 1e20 - 2e20}
    total = sum(u * u for u in U.values())
    for e in three['top_influential']:
        assert e['s_g'] == pytest.approx(U[e['group']] ** 2 / total, rel=1e-12)
    huge = rb.leave_one_group_out_audit([1e300, -1e300, 2e300], ['a', 'b', 'c'], delivered_shift=1.0,
                                        weights=[1e300, 1e300, 1e300])
    assert np.isfinite(huge['g_eff']) and 1.0 <= huge['g_eff'] <= 3.0


def test_loo_extreme_exponents_keep_groups_active_and_sums_finite():
    """Review counterexamples: weights [1e200, 1e-150] underflowed b's weight; scores [1e308, 1e308] overflowed."""
    res = rb.leave_one_group_out_audit([2.0, 3.0], ['a', 'b'], delivered_shift=1.0, weights=[1e200, 1e-150], top_k=2)
    assert res['n_groups'] == 2 and res['n_undefined_loo'] == 0
    assert {e['group']: e['loo_per_mmhg'] for e in res['top_influential']} == {'a': 3.0, 'b': 2.0}
    assert sorted(e['s_g'] for e in res['top_influential']) == pytest.approx([0.5, 0.5], rel=1e-12)
    assert res['g_eff'] == pytest.approx(2.0, rel=1e-12)
    assert res['full_per_mmhg'] == 2.0                                     # (2e200 + 3e-150) / (1e200 + 1e-150)
    big = rb.leave_one_group_out_audit([1e308, 1e308], ['a', 'b'], delivered_shift=1.0)
    assert big['full_per_mmhg'] == 1e308 and big['min_loo_per_mmhg'] == big['max_loo_per_mmhg'] == 1e308
    json.dumps(big, allow_nan=False)
    assert rb._all_but_one_max(np.asarray([3.0, -np.inf, 7.0, 7.0])).tolist() == [7.0, 7.0, 7.0, 7.0]
    assert rb._all_but_one_max(np.asarray([3.0, 9.0, 1.0])).tolist() == [9.0, 3.0, 9.0]


def test_groups_of_different_types_never_merge():
    """Review counterexamples: astype(str) merged 1 and '1'; collision labels must stay unique even across same-named classes."""
    res = rb.leave_one_group_out_audit([1.0, 2.0, 3.0], np.array([1, '1', 2], dtype=object), delivered_shift=1.0,
                                       top_k=3)
    loo = {e['group']: e['loo_per_mmhg'] for e in res['top_influential']}
    assert res['n_groups'] == 3 and len(loo) == 3
    assert loo == {'int:1#0': 2.5, "str:'1'#1": 2.0, 'int:2#2': 1.5}
    coll = rb.leave_one_group_out_audit([1.0, 2.0, 3.0], np.array([1, '1', 'int:1'], dtype=object),
                                        delivered_shift=1.0, top_k=3)
    coll_loo = {e['group']: e['loo_per_mmhg'] for e in coll['top_influential']}
    assert coll['n_groups'] == 3 and len(coll_loo) == 3 and coll['min_group'] != coll['max_group']
    A = type('Region', (), {'__str__': lambda self: 'x', '__repr__': lambda self: 'x'})
    B = type('Region', (), {'__str__': lambda self: 'x', '__repr__': lambda self: 'x'})
    same_name = rb.leave_one_group_out_audit([1.0, 3.0, 2.0], np.array([A(), B(), 'x'], dtype=object),
                                             delivered_shift=1.0, top_k=3)
    assert same_name['n_groups'] == 3 and len({e['group'] for e in same_name['top_influential']}) == 3
    assert same_name['min_group'] != same_name['max_group']
    tups = rb.leave_one_group_out_audit([1.0, 2.0], [('CA', 1), ('NY', 2)], delivered_shift=1.0, top_k=2)
    assert tups['n_groups'] == 2
    assert {e['group']: e['loo_per_mmhg'] for e in tups['top_influential']} == {"('CA', 1)": 2.0, "('NY', 2)": 1.0}
    same = rb.leave_one_group_out_audit([1.0, 2.0, 3.0], np.array([np.int64(1), 1, 2], dtype=object),
                                        delivered_shift=1.0)
    assert same['n_groups'] == 2 and {e['group'] for e in same['top_influential']} == {'1', '2'}
    codes, labels = rb._group_codes(np.asarray(['b', 'a', 'b']), 'g', 3)
    assert codes.tolist() == [1, 0, 1] and labels.tolist() == ['a', 'b']
    v = nuisances(seed=9, n=60)
    mixed = np.array([1 if i % 3 == 0 else '1' if i % 3 == 1 else 2 for i in range(60)], dtype=object)
    by_type = call_cv(v, delivered_shift=1.0, clusters=mixed, states=mixed)
    by_code = call_cv(v, delivered_shift=1.0, clusters=np.arange(60) % 3, states=np.arange(60) % 3)
    assert by_type['state_cr1']['n_states'] == 3
    assert by_type['se_cluster_per_mmhg'] == by_code['se_cluster_per_mmhg']


# ---------------------------------------------------------------------------
# unmeasured_confounding_bounds
# ---------------------------------------------------------------------------

def rv(f):
    return 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2) if f > 0 else 0.0


def test_confounding_bounds_exact_cinelli_hazlett_values():
    est, se, df = 0.12, 0.04, 30.0                                        # t = 3: binding case
    res = rb.unmeasured_confounding_bounds(est, se, df=df)
    f_q = 3.0 / np.sqrt(df)
    f_crit = student_t.ppf(0.975, df - 1) / np.sqrt(df - 1)
    assert res['t_stat'] == pytest.approx(3.0) and res['t_crit'] == pytest.approx(student_t.ppf(0.975, df))
    assert res['rv_q1'] == pytest.approx(rv(f_q), rel=1e-12)
    assert res['rv_q1'] ** 2 / (1 - res['rv_q1']) == pytest.approx(f_q ** 2, rel=1e-10)   # defining identity
    assert res['rv_q1_alpha_case'] == 'binding' and res['rv_q1_alpha'] == pytest.approx(rv(f_q - f_crit), rel=1e-12)
    assert 0 < res['rv_q1_alpha'] < res['rv_q1']
    assert res['r2_ya_given_x'] == pytest.approx(9.0 / (9.0 + df), rel=1e-12)
    crossing = rb.unmeasured_confounding_bounds(-0.05, 0.04, df=df)      # t = 1.25 < t_crit
    assert crossing['rv_q1_alpha'] == 0.0 and crossing['rv_q1_alpha_case'] == 'interval_crosses_zero'
    assert crossing['rv_q1'] == pytest.approx(rv(1.25 / np.sqrt(df)))
    extreme = rb.unmeasured_confounding_bounds(6.0, 1.0, df=10.0)        # f_q > 1 / f_crit
    f_q, f_crit = 6.0 / np.sqrt(10.0), student_t.ppf(0.975, 9) / 3.0
    assert f_q > 1 / f_crit and extreme['rv_q1_alpha_case'] == 'extreme'
    assert extreme['rv_q1_alpha'] == pytest.approx((f_q ** 2 - f_crit ** 2) / (1 + f_q ** 2), rel=1e-12)
    for bad in (dict(se_per_mmhg=0.0, df=5.0), dict(se_per_mmhg=1.0, df=1.0), dict(se_per_mmhg=1.0, df=5.0, alpha=1)):
        with pytest.raises(ContractError):
            rb.unmeasured_confounding_bounds(1.0, **bad)


def test_confounding_e_values_and_observed_block_benchmarks():
    est, se, df, sd, shift = 0.3, 0.1, 40.0, 2.0, 1.5
    res = rb.unmeasured_confounding_bounds(est, se, df=df, outcome_residual_sd=sd, delivered_shift_mmhg=shift,
                                           benchmarks={'ses': 0.25, 'smoking': 0.36})
    ev = res['approximate_continuous_e_value']
    rr = np.exp(0.91 * est * shift / sd)
    assert ev['method'] == 'approximate_continuous_e_value'
    assert ev['e_value_point'] == pytest.approx(rr + np.sqrt(rr * (rr - 1)), rel=1e-12)
    lower = est - student_t.ppf(0.975, df) * se
    rr_ci = np.exp(0.91 * lower * shift / sd)
    assert ev['e_value_ci'] == pytest.approx(rr_ci + np.sqrt(rr_ci * (rr_ci - 1)), rel=1e-12)
    assert 1.0 < ev['e_value_ci'] < ev['e_value_point']
    crossing = rb.unmeasured_confounding_bounds(0.1, 0.1, df=df, outcome_residual_sd=sd)
    assert crossing['approximate_continuous_e_value']['e_value_ci'] == 1.0
    drops = res['observed_block_drops']
    assert drops['ses']['shift_from_primary_per_mmhg'] == pytest.approx(-0.05)
    assert drops['smoking']['abs_shift_over_primary_estimate'] == pytest.approx(0.2)
    assert rb.unmeasured_confounding_bounds(est, se, df=df)['approximate_continuous_e_value'] is None
    with pytest.raises(ContractError, match='residual SD'):
        rb.unmeasured_confounding_bounds(est, se, df=df, outcome_residual_sd=0.0)


def test_e_value_overflow_stays_finite_and_json_safe():
    """Review counterexample: d = 1000 gives exp(910) = inf, which strict JSON rejects."""
    res = rb.unmeasured_confounding_bounds(1.0, 0.1, df=10, outcome_residual_sd=0.001)
    json.dumps(res, allow_nan=False)
    ev = res['approximate_continuous_e_value']
    assert ev['e_value_overflowed'] is True and ev['e_value_point'] is None      # log E = 910.7: beyond float64
    assert ev['e_value_ci'] == pytest.approx(np.exp(ev['log_e_value_ci']), rel=1e-13)  # log E = 707.9: finite
    log_rr = 0.91 * 1000.0
    assert ev['log_e_value_point'] == pytest.approx(log_rr + np.log(2.0), rel=1e-15)   # sqrt(1 - e^-910) == 1
    lower = 1.0 - student_t.ppf(0.975, 10) * 0.1
    assert ev['log_e_value_ci'] == pytest.approx(0.91 * lower * 1000.0 + np.log(2.0), rel=1e-15)
    small = rb.unmeasured_confounding_bounds(0.3, 0.1, df=40, outcome_residual_sd=2.0)['approximate_continuous_e_value']
    assert small['e_value_overflowed'] is False
    assert small['e_value_point'] == pytest.approx(np.exp(small['log_e_value_point']), rel=1e-14)
    edge = rb.unmeasured_confounding_bounds(1.0, 0.1, df=10, outcome_residual_sd=0.91 / 709.5)
    assert edge['approximate_continuous_e_value']['e_value_point'] is None      # RR finite, E = ~2 RR is not
    json.dumps(edge, allow_nan=False)


def test_confounding_bounds_stay_finite_for_huge_partial_f():
    """Review counterexample: f_q ** 2 overflowed, giving inf / inf = NaN in r2_ya_given_x and rv_q1_alpha."""
    res = rb.unmeasured_confounding_bounds(1e200, 1, df=10, outcome_residual_sd=1e200)
    json.dumps(res, allow_nan=False)
    assert res['rv_q1'] == 1.0 and res['rv_q1_alpha'] == 1.0 and res['r2_ya_given_x'] == 1.0
    assert res['rv_q1_alpha_case'] == 'extreme'
    for f in (1e-300, 1e-8, 0.3, 1.0, 7.0, 1e8, 1e300):                 # stable forms equal the closed form
        exact = rv(f) if 1e-8 <= f <= 7.0 else None   # the naive form cancels beyond
        value = rb._robustness_value(f)
        assert 0.0 < value <= 1.0                                       # rounds to 1.0 once f >~ 1e8
        if exact is not None:
            assert value == pytest.approx(exact, rel=1e-12)
            assert rb._partial_r2(f) == pytest.approx(f * f / (1 + f * f), rel=1e-14)
    assert rb._robustness_value(1e-300) == pytest.approx(1e-300, rel=1e-12)      # rv ~ f for small f
    assert rb._extreme_rv(3.0, 0.5) == pytest.approx((9.0 - 0.25) / 10.0, rel=1e-14)
    assert rb._extreme_rv(0.8, 0.5) == pytest.approx((0.64 - 0.25) / 1.64, rel=1e-14)


def test_standardised_effect_has_no_intermediate_overflow():
    """Review counterexample: |estimate| * shift = 1e400 overflowed before dividing by the SD."""
    res = rb.unmeasured_confounding_bounds(1e200, 1, df=10, outcome_residual_sd=1e200, delivered_shift_mmhg=1e200)
    json.dumps(res, allow_nan=False)
    ev = res['approximate_continuous_e_value']
    assert ev['d_point'] == 1e200 and ev['e_value_point'] is None and ev['e_value_overflowed'] is True
    assert ev['log_e_value_point'] == pytest.approx(0.91 * 1e200, rel=1e-15) and np.isfinite(ev['log_e_value_ci'])
    tiny = rb.unmeasured_confounding_bounds(1e-200, 1e-201, df=10, outcome_residual_sd=1e200,
                                            delivered_shift_mmhg=1e300)['approximate_continuous_e_value']
    assert tiny['d_point'] == pytest.approx(1e-100, rel=1e-15)          # 1e-200 / 1e200 would underflow first
    with pytest.raises(ContractError, match='standardised effect overflows'):
        rb.unmeasured_confounding_bounds(1e300, 1, df=10, outcome_residual_sd=1e-10, delivered_shift_mmhg=1e10)


def test_dml_ovb_bounds_are_the_exact_riesz_formulas_and_withheld_without_the_gate():
    rng = np.random.default_rng(14)
    n = 600
    clusters = np.repeat([f'k{i:02d}' for i in range(60)], 10)
    place = np.repeat(rng.normal(0.0, 0.7, 60), 10)
    mu_a = rng.normal(0.0, 1.0, n)
    y = mu_a + place + rng.normal(0.0, 1.0, n)
    r_a = np.exp(rng.normal(0.0, 0.35, n))
    r_d = r_a * np.exp(rng.normal(0.25, 0.1, n))
    w = rng.uniform(0.5, 2.0, n)
    q = w / w.sum()
    est, shift, ci = -0.08, 1.7, [-0.12, -0.04]
    res = rb.compute_dml_ovb_bounds(y, mu_a, r_a, r_d, estimate_per_mmhg=est, delivered_shift=shift, weights=w,
                                    clusters=clusters, ratio_gate_passed=True, ci95_per_mmhg=ci, ci_source='t')
    sigma2 = q @ (y - mu_a) ** 2
    nu2_plug, nu2_orth = q @ (r_a - 1.0) ** 2, q @ (2.0 * (r_d - r_a) - (r_a - 1.0) ** 2)
    assert res['sigma2'] == pytest.approx(sigma2) and res['nu2_plug'] == pytest.approx(nu2_plug)
    assert res['nu2_orth'] == pytest.approx(nu2_orth) and nu2_orth > 0
    s_orth, s_plug = np.sqrt(sigma2 * nu2_orth) / shift, np.sqrt(sigma2 * nu2_plug) / shift
    assert res['s_orth_per_mmhg'] == pytest.approx(s_orth) and res['s_plug_per_mmhg'] == pytest.approx(s_plug)
    for key, s in (('dml_rv_q1_orth', s_orth), ('dml_rv_q1_plug', s_plug)):
        f = abs(est) / s
        assert res[key] == pytest.approx(rv(f), rel=1e-10)
        assert res[key] ** 2 / (1.0 - res[key]) == pytest.approx(f ** 2, rel=1e-8)   # S^2 RV^2/(1-RV) = beta^2
    assert res['rv_q1_alpha'] == pytest.approx(rv(0.04 / s_orth)) and res['rv_q1_alpha_case'] == 'nearest_endpoint'
    assert res['method'] == 'dml_riesz_ovb_chernozhukov_2026' and res['primary_bound'] is True
    assert res['ols_cinelli_hazlett_rv'] is None and 'df' not in res and 'rv_q1' not in res
    e = y - mu_a
    Q = np.bincount(np.unique(clusters, return_inverse=True)[1], weights=q)
    means = np.bincount(np.unique(clusters, return_inverse=True)[1], weights=q * e) / Q
    between, unit = np.sum(Q * (means - q @ e) ** 2), q @ (e - q @ e) ** 2
    cl = res['cluster']
    assert cl['sigma2_between_share'] == pytest.approx(between / unit) and 0.1 < cl['sigma2_between_share'] < 0.6
    assert cl['dml_rv_q1_cluster_additive'] == pytest.approx(rv(abs(est) / (np.sqrt(between * nu2_orth) / shift)))
    assert cl['dml_rv_q1_cluster_additive'] > res['dml_rv_q1_orth']
    assert 'purely additive place-level' in cl['assumption'] and 'Strezhnev (2026)' in cl['assumption']
    json.dumps(res, allow_nan=False)
    # Withheld when the ratio gate fails, or (orthogonal) when nu2_orth <= 0; zero when the CI crosses zero.
    failed = rb.compute_dml_ovb_bounds(y, mu_a, r_a, r_d, estimate_per_mmhg=est, delivered_shift=shift, weights=w,
                                       ratio_gate_passed=False, ci95_per_mmhg=ci)
    assert failed['dml_rv_q1_orth'] is None and failed['dml_rv_q1_plug'] is None and failed['rv_q1_alpha'] is None
    assert failed['withheld_reasons'] == ['ratio_gate_failed'] and failed['nu2_orth'] == pytest.approx(nu2_orth)
    worse = rb.compute_dml_ovb_bounds(y, mu_a, r_a, r_a / 2, estimate_per_mmhg=est, delivered_shift=shift,
                                      ratio_gate_passed=True)
    assert worse['nu2_orth'] < 0 and worse['dml_rv_q1_orth'] is None and worse['dml_rv_q1_plug'] is None
    assert worse['withheld_reasons'] == ['nu2_orth_nonpositive']
    crossing = rb.compute_dml_ovb_bounds(y, mu_a, r_a, r_d, estimate_per_mmhg=est, delivered_shift=shift,
                                         ratio_gate_passed=True, ci95_per_mmhg=[-0.15, 0.01])
    assert crossing['rv_q1_alpha'] == 0.0 and crossing['rv_q1_alpha_case'] == 'interval_crosses_zero'
    area = rb.compute_dml_ovb_bounds(y[:60], mu_a[:60], r_a[:60], r_d[:60], estimate_per_mmhg=est,
                                     delivered_shift=shift, clusters=[f'm{i}' for i in range(60)],
                                     ratio_gate_passed=True)
    assert area['cluster'] is None                                  # one row per area: no between/within split


def test_the_invalid_df_eff_minus_one_rv_adapter_is_gone():
    assert not hasattr(rb, 'bounds_from_inference')


@pytest.mark.parametrize('weighted', [False, True])
def test_weighted_intercept_identity_tmle_is_exactly_the_hajek_one_step(weighted):
    v = nuisances(seed=21)
    n = len(v['y'])
    w = v['rng'].uniform(0.5, 2.0, n) if weighted else np.ones(n)
    moved = v['rng'].random(n) < 0.6
    s = 2.0 * moved
    q = w / w.sum()
    res = rb.weighted_intercept_tmle(v['y'], v['mu_a'], v['mu_d'], v['r_a'], delivered_shift=float(q @ s),
                                     weights=w, likelihood='identity', row_shifts=s, clusters=v['clusters'],
                                     states=v['states'], r_d=v['r_d'])
    hajek, _ = an.hajek_influence(v['y'], v['mu_a'], v['mu_d'], v['r_a'], w)
    assert res['psi'] == pytest.approx(hajek, rel=1e-12, abs=1e-14)
    assert res['tmle_per_mmhg'] == res['cv_tmle_per_mmhg'] == pytest.approx(hajek / (q @ s), rel=1e-12)
    assert res['estimator'] == 'weighted_intercept_identity_tmle' and res['diagnostic_only'] is False
    assert abs(res['moment']) < 1e-12 and res['state_cr1']['se_state_cr1_per_mmhg'] >= res['se_cluster_per_mmhg']
    assert 'kappa' in res


def test_weighted_intercept_logistic_tmle_is_bounded_and_ignores_r_d():
    v = nuisances(seed=22, binary=True)
    n = len(v['y'])
    w = v['rng'].uniform(0.5, 2.0, n)
    res = rb.weighted_intercept_tmle(v['y'], v['mu_a'], v['mu_d'], v['r_a'], delivered_shift=1.0, weights=w,
                                     clusters=v['clusters'], states=v['states'])
    f = fit_weighted_intercept(v['mu_a'], v['mu_d'], v['r_a'], v['y'], w, 'logistic')
    q = w / w.sum()
    assert res['psi'] == pytest.approx(f.value, rel=1e-12) and res['estimator'] == 'weighted_intercept_logistic_tmle'
    assert abs(q @ (v['r_a'] * (v['y'] - expit(np.log(v['mu_a'] / (1 - v['mu_a'])) + f.epsilon)))) < 1e-10
    assert ((np.asarray(f.mu_d) > 0) & (np.asarray(f.mu_d) < 1)).all()
    # An inflated shifted ratio (e.g. extrapolated off support) moves the legacy r_d TMLE, never this one.
    wild = v['r_d'] * 25.0
    legacy = call_cv(dict(v, r_d=wild), delivered_shift=1.0, weights=w, likelihood='logistic')
    legacy_ok = call_cv(v, delivered_shift=1.0, weights=w, likelihood='logistic')
    again = rb.weighted_intercept_tmle(v['y'], v['mu_a'], v['mu_d'], v['r_a'], delivered_shift=1.0, weights=w,
                                       r_d=wild)
    assert again['psi'] == res['psi'] and abs(legacy['psi'] - legacy_ok['psi']) > 10 * abs(res['psi'] - res[
        'psi_one_step'])
    with pytest.raises(ContractError, match='0/1 outcomes'):
        rb.weighted_intercept_tmle(v['y'] + 0.5, v['mu_a'], v['mu_d'], v['r_a'], delivered_shift=1.0)


# ---------------------------------------------------------------------------
# within_state: r_d from one stacked evaluation
# ---------------------------------------------------------------------------

def synthetic_within_state(seed=7, n_states=3, counties=8, tracts=8):
    rng = np.random.default_rng(seed)
    rows = [(f'{s:02d}{c:03d}{t:04d}', f'{s:02d}{c:03d}', f'{s:02d}', 2.0 * s + rng.normal(0, 1))
            for s in range(n_states) for c in range(counties) for t in range(tracts)]
    ids = np.asarray([r[0] for r in rows], dtype=object)
    a = np.asarray([r[3] for r in rows])
    X = rng.normal(size=(len(rows), 2))
    y = 0.5 * a + X[:, 0] + rng.normal(0, 1, len(rows))
    return ws.WithinStateInputs(ids=ids, a=a, y=y, X=X, counties=np.asarray([r[1] for r in rows]),
                                states=np.asarray([r[2] for r in rows]), target=np.ones(len(rows), bool),
                                moved=rng.random(len(rows)) < 0.6)


def test_within_state_r_d_comes_from_the_same_fit_and_r_a_is_bit_for_bit_unchanged(monkeypatch):
    data = synthetic_within_state()
    splits = ws.make_balanced_county_folds(data.counties, data.states, data.a, 3)
    original = ws.fit_platt_calibrated_origin
    calls = []

    def spy(F0, F1, F_eval, *args, F_eval_shifted=None, **kwargs):
        out = original(F0, F1, F_eval, *args, F_eval_shifted=F_eval_shifted, **kwargs)
        alone, _ = original(F0, F1, F_eval, *args, **kwargs)
        calls.append((out[0], alone, F_eval_shifted is not None and len(out) == 3))
        return out

    monkeypatch.setattr(ws, 'fit_platt_calibrated_origin', spy)
    g_learners = [ws.GLearner('logit', lambda s: LogisticRegression(max_iter=500), 0),
                  ws.GLearner('gbm', lambda s: HistGradientBoostingClassifier(max_iter=30, random_state=s), 0),
                  ws.GLearner('old', lambda s: LogisticRegression(max_iter=500), 0, eval_mode='final_refit')]
    fit = ws.fit_cross_fitted_within_state(data, splits, delta=2.0, q_learners=[], g_learners=g_learners)
    assert len(calls) == 3 * len(g_learners)                              # one fit per fold and learner
    for ratio, alone, shifted in calls:
        assert shifted
        np.testing.assert_array_equal(ratio, alone)
    for g in g_learners:
        r_a, r_d = fit.r_a[g.name], fit.r_d[g.name]
        np.testing.assert_array_equal(r_d[~data.moved], r_a[~data.moved])
        assert np.isfinite(r_d).all() and (r_d > 0).all() and not np.allclose(r_d[data.moved], r_a[data.moved])


def test_run_within_state_attaches_robustness_blocks():
    data = synthetic_within_state(n_states=4)
    lin = ws.QLearner('A6-Q', lambda s: LinearRegression(), 0)
    logit = ws.GLearner('A7-g', lambda s: LogisticRegression(max_iter=500), 0)
    out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[lin], g_learners=[logit],
                              combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')], null_learners=([lin], [logit]))
    for label in (ws.PRIMARY_LABEL, ws.NULL_LABEL):
        res = out['results'][label]
        o, cv = res['one_step'], res['cv_tmle']
        assert cv['likelihood'] == 'identity' and cv['one_step_per_mmhg'] == pytest.approx(o['per_mmhg'], rel=1e-10)
        assert cv['se_cluster_per_mmhg'] > 0 and cv['state_cr1']['g_star_design'] > 0 and cv['diagnostic_only']
        assert res['loo_state']['n_groups'] == 4 and res['loo_county']['n_groups'] == 32
        assert res['loo_state']['full_per_mmhg'] == pytest.approx(o['per_mmhg'], rel=1e-10)
        bounds = res['confounding_bounds']
        assert bounds['method'] == 'dml_riesz_ovb_chernozhukov_2026' and bounds['ci_source'] == 'state_cr1_t'
        assert bounds['ci95_per_mmhg'] == pytest.approx(o['ci95_state_cr1_t_per_mmhg'])
        assert (bounds['dml_rv_q1_orth'] is None) == (not res['ratio_gate']['passed'] or bounds['nu2_orth'] <= 0)
    json.dumps(out['results'], allow_nan=False)
    np.testing.assert_array_equal(out['fits'].r_d['A7-g'][~data.moved], out['fits'].r_a['A7-g'][~data.moved])


# ---------------------------------------------------------------------------
# anchors: weighted inner ensemble, r_d, stratum CR1 + t, CV-TMLE routing
# ---------------------------------------------------------------------------

class NoWeightLogit:
    def __init__(self):
        self.model = LogisticRegression(C=10.0, max_iter=1000)

    def fit(self, X, y):
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def origin_design(seed=3, n=300, n_clusters=15):
    rng = np.random.default_rng(seed)
    clusters = np.asarray([f'k{c:02d}' for c in rng.integers(0, n_clusters, n)])
    F0 = rng.normal(size=(n, 2))
    return F0, F0 + np.asarray([0.5, 0.0]), rng.normal(size=(40, 2)), clusters, rng.uniform(0.2, 3.0, n)


@pytest.mark.parametrize('make', [lambda: LogisticRegression(max_iter=500), NoWeightLogit])
def test_weighted_origin_inner_ensemble_fits_no_final_model(make):
    F0, F1, F_ev, clusters, w = origin_design()
    built = []

    def factory(seed):
        built.append(seed)
        return make()

    ratio, diag = an.fit_weighted_platt_calibrated_origin(F0, F1, F_ev, clusters, w, factory, seed=20)
    assert built == [20, 21, 22] and diag['eval_mode'] == 'inner_ensemble'
    built.clear()
    legacy, legacy_diag = an.fit_weighted_platt_calibrated_origin(F0, F1, F_ev, clusters, w, factory, seed=20,
                                                                  eval_mode='final_refit')
    assert built == [20, 21, 22, 119] and legacy_diag['eval_mode'] == 'final_refit'
    assert diag['weighting'] == legacy_diag['weighting'] and diag['slope'] == legacy_diag['slope']
    assert not np.allclose(ratio, legacy)
    with_d, ratio_d, _ = an.fit_weighted_platt_calibrated_origin(F0, F1, F_ev, clusters, w, lambda s: make(),
                                                                 seed=20, F_eval_shifted=F_ev + 1)
    np.testing.assert_array_equal(with_d, ratio)
    np.testing.assert_array_equal(ratio_d, an.fit_weighted_platt_calibrated_origin(
        F0, F1, F_ev + 1, clusters, w, lambda s: make(), seed=20)[0])
    built.clear()
    _, uniform = an.fit_weighted_platt_calibrated_origin(F0, F1, F_ev, clusters, np.ones(len(F0)), factory, seed=20)
    assert built == [20, 21, 22] and uniform['eval_mode'] == 'inner_ensemble' and uniform['weighting'] == 'uniform'
    with pytest.raises(ValueError, match='unknown eval_mode'):
        an.fit_weighted_platt_calibrated_origin(F0, F1, F_ev, clusters, w, factory, seed=20, eval_mode='x')


class BatchCentred:
    """Batch-dependent classifier: P(shifted) = expit(x0 - mean(x0)) over whatever rows one call scores."""

    def fit(self, X, y):
        self.classes_ = np.asarray([0, 1])
        return self

    def predict_proba(self, X):
        p = expit(X[:, 0] - X[:, 0].mean())
        return np.column_stack([1.0 - p, p])


@pytest.mark.parametrize('eval_mode', ['inner_ensemble', 'final_refit'])
@pytest.mark.parametrize('weighted', [False, True])
def test_shifted_eval_rows_never_change_r_a_for_a_batch_dependent_classifier(weighted, eval_mode):
    F0, F1, F_ev, clusters, w = origin_design(seed=5)
    F_ev_d = F_ev + np.asarray([0.5, 0.0])
    if weighted:
        def fit(F, **kw):
            return an.fit_weighted_platt_calibrated_origin(F0, F1, F, clusters, w, lambda s: BatchCentred(), seed=4,
                                                           eval_mode=eval_mode, **kw)
    else:
        def fit(F, **kw):
            return ws.fit_platt_calibrated_origin(F0, F1, F, clusters, lambda s: BatchCentred(), seed=4,
                                                  eval_mode=eval_mode, **kw)
    alone, alone_d = fit(F_ev)[0], fit(F_ev_d)[0]
    r_a, r_d, diag = fit(F_ev, F_eval_shifted=F_ev_d)
    np.testing.assert_array_equal(r_a, alone)
    np.testing.assert_array_equal(r_d, alone_d)
    assert diag['eval_mode'] == eval_mode
    stacked = fit(np.vstack([F_ev, F_ev_d]))[0][:len(F_ev)]                # the defect separate calls avoid
    assert not np.array_equal(stacked, alone)
    with pytest.raises(ValueError, match='shifted eval rows are misaligned'):
        fit(F_ev, F_eval_shifted=F_ev_d[:-1])


def cluster_anchor(binary, seed=11):
    rng = np.random.default_rng(seed)
    ids, clusters, strata, a = [], [], [], []
    for s in range(4):
        for c in range(20):
            a_c, size = 10.0 * s + rng.uniform(0.0, 8.0), int(rng.integers(3, 8))
            for t in range(size):
                ids.append(f'S{s}C{c:02d}R{t}')
                clusters.append(f'S{s}C{c:02d}')
                strata.append(f'S{s}')
                a.append(a_c)
    a = np.asarray(a)
    X = rng.normal(size=(len(a), 2))
    lin = 0.3 * (a % 10.0) + X[:, 0]
    y = (rng.random(len(a)) < expit(lin - 1.5)).astype(float) if binary else lin + rng.normal(0, 1, len(a))
    support = an.compute_cluster_support(a, np.asarray(strata), np.asarray(clusters), delta=2.0, bin_width=2.0)
    return an.AnchorInputs(ids=np.asarray(ids, dtype=object), a=a, y=y, X=X, clusters=np.asarray(clusters),
                           strata=np.asarray(strata), target=support.supported, moved=support.moved,
                           outcome_kind='binary' if binary else 'continuous')


def test_weighted_g_cross_fit_r_d_flag_keeps_the_two_tuple_contract():
    data = cluster_anchor(False).to_within_state()
    splits = ws.make_balanced_county_folds(data.counties, data.states, data.a, 3)
    n_t = int(data.target.sum())
    w = np.random.default_rng(0).uniform(0.5, 2.0, n_t)
    kwargs = dict(delta=2.0, g_learners=[ws.GLearner('g', lambda s: LogisticRegression(max_iter=500), 0)],
                  target_weights=w, all_states=sorted(set(data.states.tolist())))
    two = an.fit_weighted_g_cross_fit(data, splits, **kwargs)
    three = an.fit_weighted_g_cross_fit(data, splits, return_r_d=True, **kwargs)
    assert len(two) == 2 and len(three) == 3
    np.testing.assert_array_equal(two[0]['g'], three[0]['g'])
    moved = data.moved[data.target]
    np.testing.assert_array_equal(three[1]['g'][~moved], three[0]['g'][~moved])
    assert not np.allclose(three[1]['g'][moved], three[0]['g'][moved])
    assert {p['eval_mode'] for p in three[2]['g']} == {'inner_ensemble'}


def test_score_anchor_stratum_cr1_t_on_the_ratio_influence():
    v = nuisances(seed=8, n=200, n_clusters=40, n_states=5)
    moved, w = v['rng'].random(200) < 0.6, v['rng'].uniform(0.5, 2.0, 200)
    args = (v['y'], v['mu_a'], v['mu_d'], v['r_a'], np.arange(200) % 5, v['clusters'], moved, 2.0, w)
    base = an.score_anchor_estimate('x', *args)
    res = an.score_anchor_estimate('x', *args, states=v['states'])
    assert 'se_stratum_cr1_per_mmhg' not in base['one_step']
    assert res['one_step']['per_mmhg'] == base['one_step']['per_mmhg']
    _, _, _, u_ratio, _ = an.per_mmhg_influence(v['y'], v['mu_a'], v['mu_d'], v['r_a'], moved, 2.0, w)
    o = res['one_step']
    st = ws.compute_state_cluster_inference(200 * u_ratio, v['states'], weights=w, r_a=v['r_a'],
                                            se_floor=o['se_cluster_per_mmhg'])
    assert o['se_stratum_cr1_per_mmhg'] == pytest.approx(st['se_state_cr1'], rel=1e-12)
    assert o['se_stratum_cr1_per_mmhg'] >= o['se_cluster_per_mmhg'] == o['se_cluster_floor_per_mmhg']
    assert o['t_crit_stratum_cr1'] == pytest.approx(st['t_crit']) and o['g_eff_stratum_realized'] == pytest.approx(
        st['g_eff_state_realized'])
    assert o['df_stratum_cr1'] >= 1.0 and o['g_star_design'] == pytest.approx(
        ws.design_cluster_dof(v['states'], weights=w, r_a=v['r_a'])['g_star_design'])
    b, se, t = o['per_mmhg'], o['se_stratum_cr1_per_mmhg'], o['t_crit_stratum_cr1']
    assert o['ci95_stratum_cr1_t_per_mmhg'] == pytest.approx([b - t * se, b + t * se])


@pytest.mark.parametrize('binary', [False, True])
def test_run_anchor_attaches_cv_tmle_loo_stratum_and_bounds(binary):
    data = cluster_anchor(binary)
    if binary:
        q = ws.QLearner('A6-Q', an.binary_q_factory(lambda s: LogisticRegression(max_iter=1000)), 0)
    else:
        q = ws.QLearner('A6-Q', lambda s: LinearRegression(), 0)
    g = ws.GLearner('A7-g', lambda s: LogisticRegression(max_iter=1000), 0)
    run = an.run_anchor(data, delta=2.0, q_learners=[q], g_learners=[g], combos=[('p', 'A6-Q', 'A7-g')],
                        null_learners=([q], [g]))
    assert set(run['r_d']) == set(run['r_a']) == {'equal_cluster', 'equal_unit'}
    for scheme, block in run['results'].items():
        for label in ('p', an.ANCHOR_NULL_LABEL):
            res = block[label]
            o, cv = res['one_step'], res['cv_tmle']
            assert cv['likelihood'] == ('logistic' if binary else 'identity')
            assert cv['estimator'] == ('weighted_intercept_logistic_tmle' if binary else 'r_d_clever_covariate_cv_tmle')
            assert cv['diagnostic_only'] is (not binary)
            assert cv['one_step_per_mmhg'] == pytest.approx(o['per_mmhg'], rel=1e-9)
            assert cv['delivered_shift_mmhg'] == pytest.approx(res['delivered_shift_mmhg'], rel=1e-12)
            assert cv['state_cr1']['n_states'] == 4 and o['stratum_inference']['n_states'] == 4
            assert res['loo_stratum']['n_groups'] == 4
            assert res['loo_stratum']['full_per_mmhg'] == pytest.approx(o['per_mmhg'], rel=1e-10)
            bounds = res['confounding_bounds']
            assert bounds['method'] == 'dml_riesz_ovb_chernozhukov_2026' and bounds['outcome_kind'] == data.outcome_kind
            assert bounds['ratio_gate_passed'] == res['ratio_gate']['passed'] and 'rv_q1' not in bounds
            assert bounds['cluster'] is not None and 0.0 <= bounds['cluster']['sigma2_between_share'] <= 1.0
    payload = an.anchor_payload('t', 'y', 'u', run)
    json.dumps(payload['results'], allow_nan=False)


def test_dml_rv_alpha_is_withheld_not_zero_when_the_gate_fails_or_nu2_orth_is_nonpositive():
    """Review counterexample (terra): a failed gate with a zero-crossing CI emitted rv_q1_alpha = 0.0."""
    v = nuisances(seed=31)
    kw = dict(estimate_per_mmhg=-0.05, delivered_shift=1.5, ci95_per_mmhg=[-0.2, 0.1])
    failed = rb.compute_dml_ovb_bounds(v['y'], v['mu_a'], v['r_a'], v['r_d'], ratio_gate_passed=False, **kw)
    assert failed['rv_q1_alpha'] is None and failed['rv_q1_alpha_case'] == 'withheld'
    assert failed['dml_rv_q1_orth'] is None and failed['dml_rv_q1_plug'] is None
    flat = rb.compute_dml_ovb_bounds(v['y'], v['mu_a'], v['r_a'], v['r_a'] / 3, ratio_gate_passed=True, **kw)
    assert flat['nu2_orth'] <= 0 and flat['rv_q1_alpha'] is None and flat['dml_rv_q1_orth'] is None
    passed = rb.compute_dml_ovb_bounds(v['y'], v['mu_a'], v['r_a'], v['r_d'], ratio_gate_passed=True, **kw)
    assert passed['nu2_orth'] > 0 and passed['rv_q1_alpha'] == 0.0     # validated ratio, CI crosses zero


def test_weighted_intercept_identity_influence_is_the_hajek_influence():
    """Review counterexample (terra): estimate 1.5, cluster SE 0.1768 (the unnormalised term gave 0.3536)."""
    res = rb.weighted_intercept_tmle([0.0, 2.0], [0.0, 0.0], [1.0, 1.0], [1.0, 3.0], delivered_shift=1.0,
                                     likelihood='identity', clusters=['a', 'b'])
    assert res['tmle_per_mmhg'] == pytest.approx(1.5) and res['se_cluster_per_mmhg'] == pytest.approx(
        np.sqrt(2.0) / 8.0, rel=1e-12)
    v = nuisances(seed=32)
    n = len(v['y'])
    w = v['rng'].uniform(0.5, 2.0, n)
    moved = v['rng'].random(n) < 0.5
    s = 2.0 * moved
    q = w / w.sum()
    out = rb.weighted_intercept_tmle(v['y'], v['mu_a'], v['mu_d'], v['r_a'], delivered_shift=float(q @ s),
                                     weights=w, likelihood='identity', clusters=v['clusters'], row_shifts=s)
    beta, _, _, u_ratio, _ = an.per_mmhg_influence(v['y'], v['mu_a'], v['mu_d'], v['r_a'], moved, 2.0, w, hajek=True)
    assert out['tmle_per_mmhg'] == pytest.approx(beta, rel=1e-12)
    assert out['se_cluster_per_mmhg'] == pytest.approx(an.cluster_influence(u_ratio, v['clusters'])['se_cluster'],
                                                       rel=1e-10)


def test_dml_plug_in_rv_is_withheld_when_nu2_orth_is_nonpositive_even_if_the_gate_passed():
    """Review round 2 counterexample (terra): nu2_orth = -1 with a passing gate still emitted dml_rv_q1_plug."""
    res = rb.compute_dml_ovb_bounds([1.0, 1.0], [0.0, 0.0], [2.0, 2.0], [2.0, 2.0], estimate_per_mmhg=1.0,
                                    delivered_shift=1.0, ratio_gate_passed=True)
    assert res['nu2_orth'] == -1.0 and res['nu2_plug'] == 1.0 and res['s_plug_per_mmhg'] == 1.0
    assert res['dml_rv_q1_plug'] is None and res['dml_rv_q1_orth'] is None and res['rv_q1_alpha'] is None
    assert res['withheld_reasons'] == ['nu2_orth_nonpositive']
    with_ci = rb.compute_dml_ovb_bounds([1.0, 1.0], [0.0, 0.0], [2.0, 2.0], [2.0, 2.0], estimate_per_mmhg=1.0,
                                        delivered_shift=1.0, ratio_gate_passed=True, ci95_per_mmhg=[0.5, 1.5])
    assert with_ci['dml_rv_q1_plug'] is None and with_ci['rv_q1_alpha'] is None


@pytest.mark.parametrize('likelihood', ['identity', 'logistic'])
def test_cv_tmle_influence_is_the_exact_linearisation_of_the_targeted_estimator(likelihood):
    """Review round 3 counterexample (terra): the epsilon-estimation factor was missing (SE 0.7071, exact 0.3536)."""
    res = rb.cv_tmle_confirmation([0.0, 2.0], [0.0, 0.0], [0.0, 0.0], [2.0, 2.0], [1.0, 1.0], delivered_shift=1.0,
                                  clusters=['a', 'b'])
    assert res['psi'] == pytest.approx(-0.5) and res['linearisation_factor'] == pytest.approx(0.25)
    assert res['se_cluster_per_mmhg'] == pytest.approx(np.sqrt(0.125), rel=1e-12)
    # Generic data: every row's influence equals w_i dpsi/dw_i by central differences (one cluster per row).
    v = nuisances(seed=41, n=60, binary=likelihood == 'logistic')
    n = len(v['y'])
    w = v['rng'].uniform(0.5, 2.0, n)
    rows = np.arange(n)
    base = call_cv(v, delivered_shift=1.0, weights=w, likelihood=likelihood, clusters=rows)
    infl = np.empty(n)
    for i in range(n):
        up, down = w.copy(), w.copy()
        up[i], down[i] = w[i] * 1.0001, w[i] * 0.9999
        infl[i] = (call_cv(v, delivered_shift=1.0, weights=up, likelihood=likelihood)['psi']
                   - call_cv(v, delivered_shift=1.0, weights=down, likelihood=likelihood)['psi']) / 2e-4
    assert base['se_cluster_per_mmhg'] == pytest.approx(np.sqrt(np.sum(infl ** 2)), rel=1e-5)
    blocks = rows % 7                                                  # and for any clustering of the rows
    grouped = call_cv(v, delivered_shift=1.0, weights=w, likelihood=likelihood, clusters=blocks)
    assert grouped['se_cluster_per_mmhg'] == pytest.approx(
        np.sqrt(np.sum(np.bincount(blocks, weights=infl) ** 2)), rel=1e-5)



@pytest.mark.parametrize('case', ['zero', 'one'])
def test_cv_tmle_boundary_linearisation_uses_the_exact_logistic_limit(case):
    """Review round 4 counterexample (terra): at eps = +-inf kappa_r must be the odds-ratio limit (16), not 1."""
    mu_a, mu_d, y = ([0.2, 0.2], [0.8, 0.8], [0.0, 1.0]) if case == 'zero' else ([0.8, 0.8], [0.2, 0.2], [1.0, 0.0])
    r = [1.0, 1.0]
    res = rb.cv_tmle_confirmation(y, mu_a, mu_d, r, r, delivered_shift=1.0, weights=[1.0, 0.0], likelihood='logistic',
                                  clusters=['a', 'b'])
    assert res['status'] == 'boundary' and res['linearisation_boundary'] is True
    assert res['linearisation_factor'] == pytest.approx(16.0)
    q = np.asarray([1.0, 0.0])
    f = fit_fluctuation(mu_a, mu_d, r, r, y, q, 'logistic')
    kappa, scores = rb._cv_tmle_linearisation(f, np.asarray(mu_a), np.asarray(mu_d), np.asarray(r), np.asarray(r),
                                              np.asarray(y), q, 'logistic')
    np.testing.assert_allclose(scores, [0.0, 15.0 if case == 'zero' else -15.0], atol=1e-12)
    h = 1e-6
    moved = rb.cv_tmle_confirmation(y, mu_a, mu_d, r, r, delivered_shift=1.0, weights=[1.0 - h, h],
                                    likelihood='logistic')
    assert (moved['psi'] - res['psi']) / h == pytest.approx(scores[1] - scores[0], rel=1e-3)
    json.dumps(res, allow_nan=False)


def test_cv_tmle_boundary_limit_with_heterogeneous_ratio_rates():
    """Terms decay like exp(eps r): only the smallest rates survive (rate tie: a ratio; else 0 or infinite)."""
    y, mu_a, mu_d = np.asarray([0.0, 0.0, 1.0]), np.asarray([0.2, 0.3, 0.2]), np.asarray([0.5, 0.4, 0.5])
    w = np.asarray([0.5, 0.5, 0.0])
    h = 1e-6
    w_h = np.asarray([0.5 * (1 - h), 0.5 * (1 - h), h])
    for r_a, r_d, expected in (([1.0, 2.0, 1.0], [1.0, 3.0, 1.0], 4.0),      # tie at rate 1: odds(.5) / odds(.2)
                               ([1.0, 2.0, 1.0], [2.0, 3.0, 1.0], 0.0)):     # numerator decays faster
        base = rb.cv_tmle_confirmation(y, mu_a, mu_d, r_a, r_d, delivered_shift=1.0, weights=w, likelihood='logistic')
        assert base['status'] == 'boundary' and base['linearisation_factor'] == pytest.approx(expected)
        moved = rb.cv_tmle_confirmation(y, mu_a, mu_d, r_a, r_d, delivered_shift=1.0, weights=w_h,
                                        likelihood='logistic')
        assert (moved['psi'] - base['psi']) / h == pytest.approx(expected - 1.0, rel=1e-3, abs=1e-3)
    # Numerator decays more slowly: not differentiable towards row 2, so no linearisation-based SE is reported.
    rough = rb.cv_tmle_confirmation(y, mu_a, mu_d, [2.0, 2.0, 1.0], [1.0, 3.0, 1.0], delivered_shift=1.0, weights=w,
                                    likelihood='logistic', clusters=['a', 'b', 'c'], states=['s', 's', 't'])
    assert rough['linearisation_factor'] is None and rough['se_cluster_per_mmhg'] is None
    assert rough['state_cr1'] is None and rough['inference_withheld_reason'] == 'infinite_boundary_derivative'
    json.dumps(rough, allow_nan=False)



def test_cv_tmle_withholds_inference_when_the_boundary_derivative_is_infinite():
    """Review round 5 counterexample (terra): kappa_r = inf gave se_cluster 0.0 and a zero-width interval."""
    kw = dict(delivered_shift=1.0, weights=[1.0, 0.0], likelihood='logistic', clusters=['a', 'b'], states=['s', 't'])
    res = rb.cv_tmle_confirmation([0.0, 1.0], [0.5, 0.5], [0.5, 0.5], [1.0, 1.0], [0.5, 0.5], **kw)
    assert res['status'] == 'boundary' and res['linearisation_factor'] is None
    assert res['inference_withheld_reason'] == 'infinite_boundary_derivative'
    assert res['se_cluster_per_mmhg'] is None and res['ci95_cluster_per_mmhg'] is None and res['state_cr1'] is None
    assert res['g_eff_cluster'] is None and res['diff_over_se_cluster'] is None and np.isfinite(res['cv_tmle_per_mmhg'])
    json.dumps(res, allow_nan=False)
    finite = rb.cv_tmle_confirmation([0.0, 1.0], [0.5, 0.5], [0.5, 0.5], [1.0, 1.0], [1.0, 1.0], **kw)
    assert finite['linearisation_factor'] == pytest.approx(1.0) and finite['inference_withheld_reason'] is None
    assert finite['se_cluster_per_mmhg'] is not None and finite['state_cr1'] is not None



def test_flat_weighted_intercept_fluctuation_withholds_inference_when_a_ratio_row_has_no_weight():
    """astra: no positive-weight row has r_a > 0, so weighting the r_a > 0 row moves the contrast by a jump."""
    res = rb.weighted_intercept_tmle([0, 0, 1], [.5] * 3, [.5] * 3, [0, 0, 1], delivered_shift=1, weights=[1, 1, 0],
                                     clusters=['a', 'b', 'c'], states=['s', 's', 't'])
    assert res['status'] == 'flat' and res['ci95_cluster_per_mmhg'] is None and res['se_cluster_per_mmhg'] is None
    assert res['state_cr1'] is None and res['inference_withheld_reason'] == 'flat_fluctuation_discontinuous'
    jump = rb.weighted_intercept_tmle([0, 0, 1], [.5] * 3, [.5] * 3, [0, 0, 1], delivered_shift=1,
                                      weights=[1, 1, 1e-9])['psi']
    assert abs(jump - res['psi']) > 0.4                                 # the discontinuity the SE would hide
    json.dumps(res, allow_nan=False)
    plug_in = rb.weighted_intercept_tmle([0, 0, 1], [.5] * 3, [.5] * 3, [0, 0, 0], delivered_shift=1,
                                         weights=[1, 1, 0], clusters=['a', 'b', 'c'])
    assert plug_in['inference_withheld_reason'] is None and plug_in['se_cluster_per_mmhg'] is not None
    legacy = rb.cv_tmle_confirmation([0, 0, 1], [.5] * 3, [.5] * 3, [0, 0, 1], [0, 0, 1], delivered_shift=1,
                                     weights=[1, 1, 0], likelihood='logistic', clusters=['a', 'b', 'c'])
    assert legacy['status'] == 'flat' and legacy['inference_withheld_reason'] == 'flat_fluctuation_discontinuous'
    assert legacy['se_cluster_per_mmhg'] is None and legacy['ci95_cluster_per_mmhg'] is None



def test_dml_bounds_require_a_genuine_boolean_gate_verdict():
    """astra: bool('False') is True, so a string verdict silently passed the gate."""
    v = nuisances(seed=51)
    for bad in ('False', 'True', 0, 1, None):
        with pytest.raises(TypeError, match='ratio_gate_passed must be a bool'):
            rb.compute_dml_ovb_bounds(v['y'], v['mu_a'], v['r_a'], v['r_d'], estimate_per_mmhg=0.1,
                                      delivered_shift=1.0, ratio_gate_passed=bad)
    ok = rb.compute_dml_ovb_bounds(v['y'], v['mu_a'], v['r_a'], v['r_d'], estimate_per_mmhg=0.1, delivered_shift=1.0,
                                   ratio_gate_passed=np.bool_(True))
    assert ok['ratio_gate_passed'] is True


# ---------------------------------------------------------------------------
# fresh deep review-gate round 1 regressions (astra)
# ---------------------------------------------------------------------------

def test_dml_bounds_and_the_ratio_gate_read_the_same_exact_nu2_orth_on_raw_weights():
    """astra: the bounds rechecked nu2_orth on the rounded normalised q (-4.2e-17, RV withheld) while the gate, on the
    raw weights [1, 5, 8], had the exact +5 * 2^-56 / 14."""
    w = np.array([1., 5., 8.])
    r = np.array([13 / 8, 7 / 8, 1.])
    d = np.array([389 / 64, np.nextafter(1 / 32, 1.), 1.])
    exact = 5 * 2.0 ** -56 / 14
    gate = ws.evaluate_ratio_gate(r, d, [100., 101., 102.], [101., 101., 102.], weights=w, platt_slopes=[1.])
    bounds = rb.compute_dml_ovb_bounds([1., 2., 4.], [0., 1., 2.], r, d, estimate_per_mmhg=0.1, delivered_shift=1.0,
                                       weights=w, ratio_gate_passed=True)
    assert gate['nu2_orth'] == bounds['nu2_orth'] == exact and gate['checks']['nu2_orth_positive']
    assert bounds['dml_rv_q1_orth'] is not None and bounds['dml_rv_q1_orth'] > 0 and bounds['withheld_reasons'] == []
    # The targeted estimators' Riesz reports read the same raw weights.
    wi = rb.weighted_intercept_tmle([1., 2., 4.], [0., 1., 2.], [0.5, 1.5, 2.5], r, delivered_shift=1.0, weights=w,
                                    likelihood='identity', r_d=d)
    cv = rb.cv_tmle_confirmation([1., 2., 4.], [0., 1., 2.], [0.5, 1.5, 2.5], r, d, delivered_shift=1.0, weights=w)
    assert wi['nu2_orth'] == cv['nu2_orth'] == exact
    huge = rb.compute_dml_ovb_bounds([1., 2., 4.], [0., 1., 2.], r, d, estimate_per_mmhg=0.1, delivered_shift=1.0,
                                     weights=w * 2.0 ** 1019, ratio_gate_passed=True)   # sum would overflow 1e308
    assert huge['nu2_orth'] == exact and huge['sigma2'] == pytest.approx(bounds['sigma2'], rel=1e-15)


def test_weighted_intercept_value_and_scores_use_the_stable_logistic_residual():
    """mu_d* - Y rounded to 0 on y = 1 rows (expit(eta) == 1.0), so the null contrast came out 1.7e-17, CI off 0."""
    from scipy.special import logit
    y = (np.arange(20) % 2).astype(float)
    f = fit_weighted_intercept(y, y, np.ones(20), y, np.ones(20), 'logistic', clip=1e-17)
    assert expit(logit(np.nextafter(1.0, 0.0)) + f.epsilon) == 1.0                # the old shifted - y on y = 1
    assert all(s == 0.0 for s in f.scores)                     # contrast + kappa_w correction cancel row by row
    res = rb.weighted_intercept_tmle(y, y, y, np.ones(20), delivered_shift=1.0, clip_eps=1e-17,
                                     clusters=np.arange(20))
    assert abs(res['tmle_per_mmhg']) <= 1e-30 and max(map(abs, res['ci95_cluster_per_mmhg'])) <= 1e-30


def test_cv_tmle_solves_the_stable_logistic_score_at_a_tiny_clip():
    """y - expit(eta) made the r_d fluctuation's score discontinuous at clip 1e-17: eps 1.7e-14, kappa 5e16."""
    from scipy.special import logit
    res = rb.cv_tmle_confirmation([1, 0], [1, 0], [.5, .5], [1, 1], [1, 1], delivered_shift=1.0,
                                  likelihood='logistic', clip_eps=1e-17)
    a, b = logit(np.nextafter(1.0, 0.0)), logit(1e-17)
    root = -(a + b) / 2                                            # 0.5 expit(-(a + e)) = 0.5 expit(b + e)
    assert res['epsilon'] == pytest.approx(root, rel=1e-12) and res['psi'] == pytest.approx(expit(root) - 0.5,
                                                                                          rel=1e-12)
    slope = lambda eta: expit(eta) * expit(-eta)                   # noqa: E731
    kappa = slope(root) / (0.5 * (slope(a + root) + slope(b + root)))
    assert res['linearisation_factor'] == pytest.approx(kappa, rel=1e-9)
    assert res['inference_withheld_reason'] is None


def test_rv_alpha_is_zero_for_a_validated_zero_variance_null():
    """sigma2 = 0 made S = 0 and rv_orth None, so a validated exact null [0, 0] was 'withheld' instead of 0.0."""
    r_a = np.array([0.8, 1.2])
    kw = dict(estimate_per_mmhg=0.0, delivered_shift=1.0, ci95_per_mmhg=[0.0, 0.0])
    res = rb.compute_dml_ovb_bounds([1.0, 1.0], [1.0, 1.0], r_a, r_a + 0.5, ratio_gate_passed=True, **kw)
    assert res['sigma2'] == 0.0 and res['nu2_orth'] > 0 and res['dml_rv_q1_orth'] is None
    assert res['rv_q1_alpha'] == 0.0 and res['rv_q1_alpha_case'] == 'interval_crosses_zero'
    failed = rb.compute_dml_ovb_bounds([1.0, 1.0], [1.0, 1.0], r_a, r_a + 0.5, ratio_gate_passed=False, **kw)
    assert failed['rv_q1_alpha'] is None and failed['rv_q1_alpha_case'] == 'withheld'        # unvalidated: none
