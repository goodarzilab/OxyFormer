"""Offline tests of the exploratory within-state runner: CPU only, no tabicl, no network, no checkpoint."""
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold

from scipy.stats import t as student_t

from oxyformer.design.support import SupportRecipe, connected_components
from oxyformer.explore import anchors as an
from oxyformer.explore import within_state as ws
from oxyformer.provenance import ContractError

LEGACY = dict(align_destination_to_target=False)     # the pre-C7 pool-occupancy mover rule


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def oracle_support(a, X, states, *, delta, caliper, bin_width=1.0, min_bin_tracts=2, zero_iqr_mode='unit_scale'):
    """Independent reference built on design.support.connected_components.

    ``'exact'`` copies design/support.py ``neighbors``: ``a == b if scale == 0`` on the raw IQR.
    """
    scales = ws.covariate_iqr(X)
    if zero_iqr_mode == 'unit_scale':
        scales = np.where(scales == 0, 1.0, scales)
    recipe = SupportRecipe(bin_width_mmhg=bin_width, min_bin_tracts=min_bin_tracts, raw_x_radius=caliper)
    missing = np.isnan(X)
    supported = np.zeros(len(a), dtype=bool)
    moved = np.zeros(len(a), dtype=bool)
    for q in range(len(a)):
        nbrs = [r for r in range(len(a)) if r != q and states[r] == states[q]
                and (missing[r] == missing[q]).all()
                and all((X[r, j] == X[q, j]) if scales[j] == 0 else abs(X[r, j] - X[q, j]) <= caliper * scales[j]
                        for j in np.flatnonzero(~missing[q]))]
        components = connected_components([a[r] for r in nbrs], nbrs, recipe)
        for lo, hi in components:
            if lo <= a[q] < hi:
                supported[q] = True
                moved[q] = a[q] + delta < hi
    return supported, moved


def line_frame(extra_a=(), extra_x=(), extra_states=()):
    """One state; base bins 0,1,1,2,2,3,(3),4 near X; queries at a = 1.0, 2.0, 1.999."""
    base_a = [0.5, 1.2, 1.5, 2.2, 2.5, 3.2, 3.5, 4.5]
    query_a = [1.0, 2.0, 1.999]
    a = np.asarray(base_a + query_a + list(extra_a), dtype=float)
    near = np.linspace(0.0, 1.0, len(base_a) + len(query_a))
    X = np.column_stack([near, near[::-1]])
    if len(extra_x):
        X = np.vstack([X, np.asarray(extra_x, dtype=float)])
    states = np.asarray(['01'] * (len(base_a) + len(query_a)) + list(extra_states))
    return a, X, states


def synthetic_inputs(seed=7, n_states=6, counties_per_state=12, tracts=15, effect=0.5, cross_state=3.0):
    """Strong cross-state confounding: state mean A drives state mean Y with slope ``cross_state``."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_states):
        a_state = 2.0 * s
        for c in range(counties_per_state):
            county = f'{s + 1:02d}{c:03d}'
            a_county = a_state + rng.normal(0.0, 0.5)
            for t in range(tracts):
                rows.append((f'{county}{t:06d}', county, f'{s + 1:02d}', a_state, a_county + rng.normal(0.0, 1.0)))
    ids = np.asarray([r[0] for r in rows], dtype=object)
    counties = np.asarray([r[1] for r in rows])
    states = np.asarray([r[2] for r in rows])
    a_state = np.asarray([r[3] for r in rows])
    a = np.asarray([r[4] for r in rows])
    X = rng.normal(size=(len(rows), 2))
    X[rng.random(len(rows)) < 0.05, 1] = np.nan
    y = cross_state * a_state + effect * (a - a_state) + X[:, 0] + np.nan_to_num(X[:, 1]) * 0.5 \
        + rng.normal(0.0, 1.0, len(rows))
    moved = rng.random(len(rows)) < 0.7
    return ws.WithinStateInputs(ids=ids, a=a, y=y, X=X, counties=counties, states=states,
                                target=np.ones(len(rows), dtype=bool), moved=moved)


def linear_q(name='lin', seed=0, cap=None):
    return ws.QLearner(name, lambda s: LinearRegression(), seed=seed, context_cap=cap)


def logistic_g(name='logit', seed=0, cap=None):
    return ws.GLearner(name, lambda s: LogisticRegression(C=1.0, max_iter=500), seed=seed, original_cap=cap)


# ---------------------------------------------------------------------------
# (a) support
# ---------------------------------------------------------------------------

def test_support_shift_or_stay_boundary_and_tails():
    a, X, states = line_frame()
    s = ws.compute_within_state_support(a, X, states, delta=2.0, caliper=1000.0, **LEGACY)
    by_a = {round(v, 3): (bool(sup), bool(mv)) for v, sup, mv in zip(a, s.supported, s.moved)}
    assert by_a[0.5] == (False, False) and by_a[4.5] == (False, False)  # first and last bins are tails
    assert by_a[1.0] == (True, True)          # a + delta = 3.0 lands in occupied bin 3
    assert by_a[1.999] == (True, True)        # 3.999 still inside the component [1, 4)
    assert by_a[2.0] == (True, False)         # 4.0 == component end: whole shift must stay inside, so stay
    assert by_a[2.5] == (True, False)         # 4.5 beyond the last interior bin
    assert by_a[3.2] == (False, False)        # its own bin holds only one other tract
    assert s.n_movers == int(s.moved.sum()) and (s.moved <= s.supported).all()
    assert s.delivered_shift == pytest.approx(2.0 * s.n_movers / s.n_targets)
    assert s.delivered_shift < 2.0
    # Audit C7: bin 3 holds only non-targets (3.2 and 3.5 are each other's sole bin-3 neighbour), so with the
    # default target-aligned rule no target may land there; the target set itself is unchanged.
    aligned = ws.compute_within_state_support(a, X, states, delta=2.0, caliper=1000.0)
    assert aligned.align_destination_to_target and not s.align_destination_to_target
    np.testing.assert_array_equal(aligned.supported, s.supported)
    np.testing.assert_array_equal(aligned.moved_unaligned, s.moved)
    assert aligned.n_movers == 0 and aligned.n_movers_unaligned == s.n_movers == 4   # 1.0, 1.2, 1.5, 1.999


def test_support_caliper_excludes_far_covariates():
    # Drop the near 3.5 replicate; bin 3 is then replicated only by a far-X row.
    a, X, states = line_frame(extra_a=[3.6], extra_x=[[100.0, 100.0]], extra_states=['01'])
    keep = a != 3.5
    a, X, states = a[keep], X[keep], states[keep]
    q = int(np.flatnonzero(a == 1.0)[0])
    tight = ws.compute_within_state_support(a, X, states, delta=2.0, caliper=3.0, **LEGACY)
    loose = ws.compute_within_state_support(a, X, states, delta=2.0, caliper=1e6, **LEGACY)
    assert tight.supported[q] and not tight.moved[q]   # far row is outside 2 IQR: bin 3 unreplicated
    assert loose.supported[q] and loose.moved[q]
    # Bin 3 is replicated only by non-targets (3.2, 3.6), so the target-aligned rule keeps q in place.
    assert not ws.compute_within_state_support(a, X, states, delta=2.0, caliper=1e6).moved[q]


def test_support_requires_exact_missingness_and_same_state():
    a, X, states = line_frame(extra_a=[3.6], extra_x=[[0.5, np.nan]], extra_states=['01'])
    keep = a != 3.5
    a, X, states = a[keep], X[keep], states[keep]
    q = int(np.flatnonzero(a == 1.0)[0])
    s = ws.compute_within_state_support(a, X, states, delta=2.0, caliper=1e6, **LEGACY)
    assert s.supported[q] and not s.moved[q]           # different missingness pattern never a neighbour
    X_obs = X.copy()
    X_obs[-1, 1] = 0.5
    assert ws.compute_within_state_support(a, X_obs, states, delta=2.0, caliper=1e6, **LEGACY).moved[q]
    other = states.copy()
    other[-1] = '02'
    assert not ws.compute_within_state_support(a, X_obs, other, delta=2.0, caliper=1e6, **LEGACY).moved[q]


def test_rows_without_exposure_never_stand_in_for_a_tail():
    # Bin 0 replicated (0.5, 0.6, 0.7): a phantom bin below it would make bin 0 interior.
    a, X, states = line_frame(extra_a=[0.6, 0.7, np.nan], extra_x=[[0.4, 0.6]] * 3, extra_states=['01'] * 3)
    finite = np.isfinite(a)
    s = ws.compute_within_state_support(a, X, states, finite, delta=2.0, caliper=1e6)
    kept = ws.compute_within_state_support(a[finite], X[finite], states[finite], delta=2.0, caliper=1e6)
    np.testing.assert_array_equal(s.supported[finite], kept.supported)
    np.testing.assert_array_equal(s.moved[finite], kept.moved)
    assert not s.supported[a == 0.5].any() and not s.supported[~finite].any()
    a_phantom = np.where(finite, a, -1e9)                  # what a NaN -> INT_MIN bin cast would do
    assert ws.compute_within_state_support(a_phantom, X, states, finite, delta=2.0, caliper=1e6).supported[a == 0.5].all()
    with pytest.raises(ContractError, match='finite exposures'):
        ws.compute_within_state_support(a, X, states, delta=2.0, caliper=1e6)


def test_support_matches_design_support_oracle():
    rng = np.random.default_rng(3)
    n = 240
    states = np.asarray(['01', '02', '03'])[rng.integers(0, 3, n)]
    a = rng.normal(5.0, 1.6, n) + (states == '02') * 2.0
    X = rng.normal(size=(n, 3))
    X[rng.random(n) < 0.15, 2] = np.nan
    query = rng.random(n) < 0.8
    for delta, caliper in ((2.0, 2.0), (1.0, 1.0), (3.0, 3.0)):
        s = ws.compute_within_state_support(a, X, states, query, delta=delta, caliper=caliper, **LEGACY)
        sup, mv = oracle_support(a, X, states, delta=delta, caliper=caliper)
        np.testing.assert_array_equal(s.supported, sup & query)
        np.testing.assert_array_equal(s.moved, mv & query)
        assert s.n_targets > 0 and 0 < s.n_movers < s.n_targets


# ---------------------------------------------------------------------------
# (b) balanced county folds
# ---------------------------------------------------------------------------

def zero_iqr_frame(value):
    """line_frame plus a zero-IQR third column; bin 3's second replicate (a = 3.6) carries ``value``."""
    a, X, states = line_frame(extra_a=[3.6], extra_x=[[0.5, 0.5]], extra_states=['01'])
    keep = a != 3.5
    a, X, states = a[keep], X[keep], states[keep]
    zero = np.zeros(len(a))
    zero[a == 3.6] = value
    return a, np.column_stack([X, zero]), states, int(np.flatnonzero(a == 1.0)[0])


def test_zero_iqr_mode_unit_scale_versus_exact_design_support_rule():
    a, X, states, q = zero_iqr_frame(0.3)
    unit = ws.compute_within_state_support(a, X, states, delta=2.0, caliper=3.0, **LEGACY)
    exact = ws.compute_within_state_support(a, X, states, delta=2.0, caliper=3.0, zero_iqr_mode='exact', **LEGACY)
    assert unit.zero_iqr_mode == 'unit_scale' and exact.zero_iqr_mode == 'exact'
    np.testing.assert_array_equal(unit.zero_iqr_columns, [False, False, True])
    assert unit.scales[2] == 1.0
    assert unit.supported[q] and unit.moved[q]          # |0.3 - 0| <= 3 * 1.0: the 3.6 replicate counts
    assert exact.supported[q] and not exact.moved[q]    # 0.3 != 0: excluded, bin 3 unreplicated
    a, X, states, q = zero_iqr_frame(0.0)
    assert ws.compute_within_state_support(a, X, states, delta=2.0, caliper=3.0, zero_iqr_mode='exact',
                                           **LEGACY).moved[q]
    with pytest.raises(ContractError, match='zero_iqr_mode'):
        ws.compute_within_state_support(a, X, states, zero_iqr_mode='nearest')


def test_zero_iqr_modes_match_design_support_oracle():
    rng = np.random.default_rng(9)
    n = 240
    states = np.asarray(['01', '02'])[rng.integers(0, 2, n)]
    a = rng.normal(5.0, 1.4, n)
    X = np.column_stack([rng.normal(size=n), rng.normal(size=n),
                         np.where(rng.random(n) < 0.15, rng.choice([0.1, 0.2], n), 0.0)])
    assert ws.covariate_iqr(X)[2] == 0.0
    found = {}
    for mode in ('unit_scale', 'exact'):
        s = ws.compute_within_state_support(a, X, states, delta=2.0, caliper=2.0, zero_iqr_mode=mode, **LEGACY)
        sup, mv = oracle_support(a, X, states, delta=2.0, caliper=2.0, zero_iqr_mode=mode)
        np.testing.assert_array_equal(s.supported, sup)
        np.testing.assert_array_equal(s.moved, mv)
        found[mode] = s
    # Exact equality only removes neighbours, so its support is a subset of the unit-scale support.
    assert (found['exact'].supported <= found['unit_scale'].supported).all()
    assert (found['exact'].moved <= found['unit_scale'].moved).all()
    assert found['exact'].n_targets < found['unit_scale'].n_targets


def test_balanced_county_folds_are_disjoint_and_elevation_balanced():
    rng = np.random.default_rng(11)
    counties, states, a = [], [], []
    for s, n_counties in enumerate((10, 15, 23, 7)):
        for c in range(n_counties):
            mean = 3.0 * s + rng.normal(0.0, 2.0)
            for _ in range(int(rng.integers(1, 6))):
                counties.append(f'{s + 1:02d}{c:03d}')
                states.append(f'{s + 1:02d}')
                a.append(mean + rng.normal(0.0, 0.3))
    counties, states, a = np.asarray(counties), np.asarray(states), np.asarray(a)
    splits = ws.make_balanced_county_folds(counties, states, a, n_splits=5)
    assert len(splits) == 5
    evaluated = np.concatenate([ev for _, ev in splits])
    assert sorted(evaluated.tolist()) == list(range(len(a)))
    for tr, ev in splits:
        assert set(counties[tr]).isdisjoint(counties[ev])
        assert len(tr) + len(ev) == len(a)
    fold_ids = ws.balanced_county_fold_ids(counties, states, a, 5)
    for s in np.unique(states):
        members = sorted(set(counties[states == s]), key=lambda c: (a[counties == c].mean(), c))
        folds = [int(fold_ids[counties == c][0]) for c in members]
        for start in range(0, len(members) - len(members) % 5, 5):
            assert sorted(folds[start:start + 5]) == [0, 1, 2, 3, 4]   # one county per exposure block
        for f in range(5):     # each fold spans the state's exposure gradient
            assert abs(sum(x == f for x in folds) - len(members) / 5) < 1


def test_county_spanning_states_is_refused():
    with pytest.raises(ContractError, match='spans more than one state'):
        ws.make_balanced_county_folds(np.asarray(['01001', '01001']), np.asarray(['01', '02']),
                                      np.asarray([1.0, 2.0]))


# ---------------------------------------------------------------------------
# (c) deterministic outcome-blind subsampling
# ---------------------------------------------------------------------------

def test_deterministic_subsample_is_stable_and_capped():
    ids = np.asarray([f'{i:011d}' for i in range(500)], dtype=object)
    first = ws.deterministic_subsample_idx(ids, 120, 'salt')
    np.testing.assert_array_equal(first, ws.deterministic_subsample_idx(ids, 120, 'salt'))
    assert len(first) == 120 and (np.diff(first) > 0).all()
    perm = np.random.default_rng(0).permutation(len(ids))
    assert set(ids[perm][ws.deterministic_subsample_idx(ids[perm], 120, 'salt')]) == set(ids[first])
    assert set(ws.deterministic_subsample_idx(ids, 120, 'other')) != set(first)
    np.testing.assert_array_equal(ws.deterministic_subsample_idx(ids[:50], 120, 'salt'), np.arange(50))
    for bad in (0, -1, 1.5):
        with pytest.raises(ContractError):
            ws.deterministic_subsample_idx(ids, bad, 'salt')


def test_learner_context_caps_bind_and_tabicl_caps_are_registered(tmp_path):
    assert ws.MAX_Q_CONTEXT_ROWS == 30_000 and 2 * ws.MAX_G_ORIGINAL_ROWS == 30_000
    q = {x.name: x for x in ws.default_q_learners(tmp_path / 'r.ckpt', 'cpu')}
    g = {x.name: x for x in ws.default_g_learners(tmp_path / 'c.ckpt', 'cpu')}
    assert q['A6-Q'].context_cap == ws.MAX_Q_CONTEXT_ROWS and g['A7-g'].original_cap == ws.MAX_G_ORIGINAL_ROWS

    data = synthetic_inputs(n_states=3, counties_per_state=8, tracts=10)
    seen = {'q': [], 'g': []}

    class RecQ(LinearRegression):
        def fit(self, X, y):
            seen['q'].append(len(X))
            return super().fit(X, y)

    class RecG(LogisticRegression):
        def fit(self, X, y):
            seen['g'].append(len(X))
            return super().fit(X, y)

    splits = ws.make_balanced_county_folds(data.counties, data.states, data.a, 5)
    ws.fit_cross_fitted_within_state(
        data, splits, delta=2.0, q_learners=[ws.QLearner('q', lambda s: RecQ(), 0, context_cap=100)],
        g_learners=[ws.GLearner('g', lambda s: RecG(max_iter=500), 0, original_cap=60)])
    assert len(seen['q']) == 5 and max(seen['q']) <= 100
    assert len(seen['g']) == 5 * 3 and max(seen['g']) <= 2 * 60        # inner_ensemble: no 4th refit


def test_module_imports_without_tabicl_or_wandb(monkeypatch, tmp_path):
    code = ('import sys, oxyformer.explore.within_state; '
            'assert "tabicl" not in sys.modules and "wandb" not in sys.modules, sorted(sys.modules)')
    env = dict(os.environ, PYTHONPATH=str(Path(ws.__file__).resolve().parents[2]))
    subprocess.run([sys.executable, '-c', code], check=True, env=env)
    make = ws.tabicl_regressor_factory(tmp_path / ws.TABICL_REGRESSOR_FILE, 'cpu')   # no import yet

    def missing(name):
        raise metadata.PackageNotFoundError(name)
    monkeypatch.setattr(ws.metadata, 'version', missing)
    with pytest.raises(ImportError, match='tabicl is required'):
        make(0)


# ---------------------------------------------------------------------------
# (d) one-hot state FE and the within-state permuted-A null
# ---------------------------------------------------------------------------

def test_state_stats_and_onehot_encoding():
    a = np.asarray([1.0, 3.0, 10.0])
    states = np.asarray(['01', '01', '02'])
    stats = ws.fit_state_stats(a, states)
    assert stats.means == {'01': 2.0, '02': 10.0}
    assert stats.sds['01'] == pytest.approx(np.sqrt(2.0)) and stats.sds['02'] == 1.0
    F = ws.encode_features_onehot(np.asarray([4.0, 11.0, 5.0]), np.zeros((3, 2)), np.asarray(['01', '02', '09']),
                                  stats, ['01', '02'])
    assert F.shape == (3, 2 + 2 + 2)
    np.testing.assert_allclose(F[:, 0], [2.0, 1.0, 5.0 - stats.global_mean])   # centred, never raw A
    np.testing.assert_array_equal(F[:, -2:], [[1, 0], [0, 1], [0, 0]])
    raw = ws.encode_features_onehot(np.asarray([4.0]), np.zeros((1, 2)), np.asarray(['01']), stats, ['01', '02'],
                                    include_raw_a=True)
    assert raw.shape == (1, 7) and raw[0, 0] == 4.0


def test_permuted_null_is_near_zero_despite_cross_state_confounding():
    data = synthetic_inputs()
    a_null, moved_null = ws.permute_within_state(data.a, data.moved, data.states, seed=5)
    a_again, _ = ws.permute_within_state(data.a, data.moved, data.states, seed=5)
    np.testing.assert_array_equal(a_null, a_again)
    np.testing.assert_array_equal(moved_null, data.moved)
    for s in np.unique(data.states):
        m = data.states == s
        assert sorted(a_null[m]) == sorted(data.a[m])
    null = ws.WithinStateInputs(ids=data.ids, a=a_null, y=data.y, X=data.X, counties=data.counties,
                                states=data.states, target=data.target, moved=moved_null)
    delivered = 2.0 * moved_null.mean()

    def estimate(inputs):
        splits = ws.make_balanced_county_folds(inputs.counties, inputs.states, inputs.a, 5)
        fit = ws.fit_cross_fitted_within_state(inputs, splits, delta=2.0, q_learners=[linear_q()],
                                               g_learners=[logistic_g()])
        return ws.score_within_state_estimate('x', inputs.y, fit.mu_a['lin'], fit.mu_d['lin'], fit.r_a['logit'],
                                              fit.fold_ids, inputs.counties, {}, delivered)

    res = estimate(null)
    assert abs(res['plugin']) < 0.1 and abs(res['one_step']['psi']) < 0.1
    assert abs(res['one_step']['per_mmhg']) < 3 * res['one_step']['se_cluster_per_mmhg'] + 0.02
    # Power check: the same data without state FE shows the 3 y/mmHg cross-state slope.
    Z = np.column_stack([np.ones(len(a_null)), a_null, np.nan_to_num(data.X)])
    slope = np.linalg.lstsq(Z, data.y, rcond=None)[0][1]
    assert slope > 2.0
    # And the unpermuted data recover the 0.5 y/mmHg within-state effect.
    real = estimate(data)
    assert real['one_step']['per_mmhg'] == pytest.approx(0.5, abs=0.15)


# ---------------------------------------------------------------------------
# (e) county-grouped inner Platt calibration
# ---------------------------------------------------------------------------

def test_platt_origin_inner_folds_are_county_atomic_and_null_odds_near_one():
    rng = np.random.default_rng(21)
    n = 900
    county_code = rng.integers(0, 30, n).astype(float)
    counties = np.asarray([f'01{int(c):03d}' for c in county_code])
    F0 = np.column_stack([county_code, rng.normal(size=(n, 3))])
    F1 = np.column_stack([county_code, rng.normal(size=(n, 3))])      # same law: balanced null
    F_ev = np.column_stack([np.full(200, -1.0), rng.normal(size=(200, 3))])
    calls = []

    class Recorder:
        def __init__(self):
            self.model, self.fit_counties, self.pred_counties = LogisticRegression(max_iter=500), set(), set()
            calls.append(self)

        def fit(self, X, y):
            self.fit_counties = set(X[:, 0].tolist())
            self.model.fit(X[:, 1:], y)
            return self

        def predict_proba(self, X):
            self.pred_counties |= set(X[:, 0].tolist())
            return self.model.predict_proba(X[:, 1:])

    ratio, diag = ws.fit_platt_calibrated_origin(F0, F1, F_ev, counties, lambda s: Recorder(), seed=0,
                                                 eval_mode='final_refit')
    assert len(calls) == 4 and diag['eval_mode'] == 'final_refit'
    for inner in calls[:3]:
        assert inner.fit_counties and inner.pred_counties
        assert inner.fit_counties.isdisjoint(inner.pred_counties)
    assert set().union(*(c.pred_counties for c in calls[:3])) == set(county_code.tolist())
    assert calls[3].fit_counties == set(county_code.tolist())
    assert [f['shared_counties'] for f in diag['inner_folds']] == [0, 0, 0]
    assert np.isfinite(ratio).all() and (ratio > 0).all()
    assert ratio.mean() == pytest.approx(1.0, abs=0.1)
    assert diag['n_pairs'] == 2 * n and np.isfinite([diag['slope'], diag['intercept']]).all()

    ids = np.asarray([f'id{i}' for i in range(n)], dtype=object)
    _, capped = ws.fit_platt_calibrated_origin(F0, F1, F_ev, counties, lambda s: Recorder(), seed=0, ids=ids, cap=150)
    assert capped['n_originals'] == 150 and capped['n_pairs'] == 300


# ---------------------------------------------------------------------------
# (f) Conley inference
# ---------------------------------------------------------------------------

def test_conley_exact_concentration():
    inf = ws.compute_conley_inference(np.asarray([1.0, 1.0, 2.0, -1.0]), np.asarray(['A', 'A', 'B', 'C']), {})
    assert inf['se_iid'] == pytest.approx(np.sqrt(7.0) / 4.0)
    assert inf['se_cluster'] == pytest.approx(0.75)
    assert inf['s_max'] == pytest.approx(4.0 / 9.0)
    assert inf['g_eff'] == pytest.approx(81.0 / 33.0)
    assert inf['loc_coverage'] == 0.0 and inf['n_counties'] == 3
    for bw in (50, 100, 250):
        assert inf[f'se_spatial_{bw}km'] == pytest.approx(inf['se_cluster'])   # no centroid: cluster only
    assert inf['top5_counties'][0]['s_g'] == pytest.approx(4.0 / 9.0)


def test_conley_monotone_under_positive_spatial_correlation_and_missing_centroids():
    n_counties = 40
    counties = np.repeat([f'01{i:03d}' for i in range(n_counties)], 5)
    eif = np.repeat(1.0 + np.sin(np.arange(n_counties) / 6.0), 5)        # smooth, positive across space
    eif = eif - eif.mean() + 0.8 * np.repeat(np.cos(np.arange(n_counties) / 9.0), 5)
    locs = {f'01{i:03d}': (35.0, -100.0 + 0.3 * i) for i in range(n_counties)}   # ~27 km spacing
    inf = ws.compute_conley_inference(eif, counties, locs)
    assert inf['loc_coverage'] == 1.0
    assert inf['se_spatial_250km'] >= inf['se_spatial_100km'] >= inf['se_spatial_50km'] >= inf['se_cluster']
    assert inf['se_spatial_250km'] > inf['se_cluster']
    partial = {k: v for i, (k, v) in enumerate(locs.items()) if i % 4}
    inf_p = ws.compute_conley_inference(eif, counties, partial)
    assert inf_p['loc_coverage'] == pytest.approx(0.75)
    assert all(np.isfinite(inf_p[f'se_spatial_{bw}km']) and inf_p[f'se_spatial_{bw}km'] >= inf_p['se_cluster']
               for bw in (50, 100, 250))
    assert inf_p['se_cluster'] == pytest.approx(inf['se_cluster'])


# ---------------------------------------------------------------------------
# (g) reporting invariants and orchestration
# ---------------------------------------------------------------------------

def test_score_reports_every_permanent_invariant():
    rng = np.random.default_rng(4)
    n = 300
    y = rng.normal(size=n)
    mu_a = y + rng.normal(0.0, 0.5, n)
    mu_d = mu_a + 0.1
    r_a = np.exp(rng.normal(0.0, 0.3, n))
    folds = np.arange(n) % 5
    counties = np.asarray([f'01{i % 30:03d}' for i in range(n)])
    flags = np.where(np.arange(n) % 2, 1, 3)
    res = ws.score_within_state_estimate('lbl', y, mu_a, mu_d, r_a, folds, counties, {}, 1.42, flags)
    for key in ('delivered_shift_mmhg', 'r2', 'wmse', 'mean_r_a', 'p99_r_a', 'max_r_a', 'landing_ess',
                'landing_ess_pct', 'plugin', 'correction', 'one_step', 'hajek_one_step', 'per_fold',
                'flag_stratified_descriptive'):
        assert key in res
    assert res['delivered_shift_mmhg'] == 1.42
    assert res['one_step']['per_mmhg'] == pytest.approx(res['one_step']['psi'] / 1.42)
    assert res['plugin'] == pytest.approx(0.1)
    assert res['one_step']['psi'] == pytest.approx(res['plugin'] + res['correction'])
    assert res['max_r_a'] == pytest.approx(r_a.max())
    for key in ('se_iid_per_mmhg', 'se_cluster_per_mmhg', 'se_sp50_per_mmhg', 'se_sp100_per_mmhg',
                'se_sp250_per_mmhg', 'ci95_sp100_per_mmhg', 'inference'):
        assert key in res['one_step']
    assert {'s_max', 'g_eff'} <= set(res['one_step']['inference'])
    assert set(res['per_fold']) == {'0', '1', '2', '3', '4'}
    for fold in res['per_fold'].values():
        assert {'n', 'plugin', 'correction', 'one_step', 'r2', 'wmse', 'mean_r_a', 'max_r_a', 'landing_ess',
                'landing_ess_pct'} <= set(fold)
        assert fold['one_step'] == pytest.approx(fold['plugin'] + fold['correction'])
    assert sum(f['n'] for f in res['per_fold'].values()) == n
    assert set(res['flag_stratified_descriptive']) == {'flag_1', 'flag_3'}
    assert res['flag_stratified_descriptive']['flag_1']['n'] == 150
    assert ws.score_within_state_estimate('x', y, mu_a, mu_d, r_a, folds, counties, {}, 1.42)[
        'flag_stratified_descriptive'] == {}
    with pytest.raises(ContractError, match='delivered shift'):
        ws.score_within_state_estimate('x', y, mu_a, mu_d, r_a, folds, counties, {}, 0.0)


def test_run_within_state_end_to_end_with_injected_learners():
    data = synthetic_inputs(n_states=4, counties_per_state=10, tracts=8)
    flags = np.where(np.arange(len(data.ids)) % 3, 1, 3)
    out = ws.run_within_state(
        data, delta=2.0, county_locs={}, q_learners=[linear_q('A6-Q'), linear_q('B0_hist_gbm')],
        g_learners=[logistic_g('A7-g'), logistic_g('B0_gbm_origin'), logistic_g('B0_logit_origin')],
        null_learners=([linear_q('A6-Q')], [logistic_g('A7-g')]), flags=flags)
    assert set(out['results']) == {label for label, _, _ in ws.DEFAULT_COMBOS} | {ws.NULL_LABEL}
    assert out['delivered_shift'] == pytest.approx(2.0 * data.moved.mean())
    assert [f['shared_counties'] for f in out['folds']] == [0] * 5
    primary = out['results'][ws.PRIMARY_LABEL]
    assert primary['delivered_shift_mmhg'] == out['delivered_shift']
    assert set(primary['flag_stratified_descriptive']) == {'flag_1', 'flag_3'}
    for flag, stratum in primary['flag_stratified_descriptive'].items():
        m = flags == int(flag[-1])
        assert stratum['delivered_shift_mmhg'] == pytest.approx(2.0 * data.moved[m].mean())
    assert abs(out['results'][ws.NULL_LABEL]['one_step']['per_mmhg']) < 0.3
    payload = dict(ws.LABELS, config=dict(census=dict(targets=out['n_targets']), zero_iqr_mode='unit_scale'),
                   delta=2.0,
                   n_targets=out['n_targets'], n_movers=out['n_movers'], delivered_shift_mmhg=out['delivered_shift'],
                   identification_disclosure='state FE only', results=out['results'], folds=out['folds'],
                   platt=out['platt'], null_platt=out['null'].platt)
    assert json.loads(json.dumps(payload))['certifies_release_criteria'] is False
    readout = ws._readout(payload, 1.0)
    assert 'certifies no release criterion' in readout and 'delivered shift' in readout
    assert all(f'`{label}`' in readout for label in out['results'])


def test_cli_defaults():
    args = ws.parse_args(['--prepared-dir', 'p', '--geography-json', 'g.json', '--out-dir', 'o'])
    assert (args.delta, args.caliper, args.wandb, args.n_splits) == (2.0, 2.0, False, 5)
    assert not args.allow_census_drift and not args.skip_null and args.zero_iqr_mode == 'unit_scale'
    assert ws.parse_args(['--prepared-dir', 'p', '--geography-json', 'g', '--out-dir', 'o',
                          '--zero-iqr-mode', 'exact']).zero_iqr_mode == 'exact'
    assert args.regressor_checkpoint.name == ws.TABICL_REGRESSOR_FILE
    assert ws.TABICL_REVISION in str(args.classifier_checkpoint)


# ---------------------------------------------------------------------------
# review-gate round 1 regressions (terra)
# ---------------------------------------------------------------------------

def test_outer_fold_without_targets_is_skipped():
    counties = np.repeat([f'01{c:03d}' for c in range(20)], 2)
    states = np.full(40, '01')
    rng = np.random.default_rng(2)
    a = np.repeat(np.arange(20, dtype=float), 2) + rng.normal(0.0, 0.1, 40)
    folds = ws.balanced_county_fold_ids(counties, states, a, 5)
    target = folds != 4                                   # targets in only 4 of the 5 folds
    data = ws.WithinStateInputs(ids=np.asarray([f'id{i}' for i in range(40)], dtype=object), a=a,
                                y=0.3 * a + rng.normal(size=40), X=rng.normal(size=(40, 2)), counties=counties,
                                states=states, target=target, moved=target & (rng.random(40) < 0.7))
    splits = ws.make_balanced_county_folds(counties, states, a, 5)
    fit = ws.fit_cross_fitted_within_state(data, splits, delta=2.0, q_learners=[linear_q()], g_learners=[logistic_g()])
    assert [f['skipped'] for f in fit.folds] == [False, False, False, False, True]
    assert fit.folds[4]['n_eval_targets'] == 0 and 4 not in set(fit.fold_ids)
    assert len(fit.fold_ids) == target.sum() and np.isfinite(fit.mu_a['lin']).all()
    assert np.isfinite(fit.r_a['logit']).all() and len(fit.platt['logit']) == 4
    res = ws.score_within_state_estimate('x', data.y[target], fit.mu_a['lin'], fit.mu_d['lin'], fit.r_a['logit'],
                                         fit.fold_ids, counties[target], {}, 2.0 * data.moved[target].mean())
    assert set(res['per_fold']) == {'0', '1', '2', '3'}


def test_null_permutation_is_independent_of_target_and_keeps_target_movers():
    # terra's counterexample: target exposures interior (1-4), non-target tails (0, 6), y = target.
    a = np.tile([1., 2., 3., 4., 0., 6., 6., 6.], 20)
    target = np.tile([True] * 4 + [False] * 4, 20)
    y = target.astype(float)
    states = np.full(len(a), '01')
    moved = target & np.tile([True, True, False, True, False, False, False, False], 20)
    a_null, moved_null = ws.permute_within_state(a, moved, states, seed=3)
    assert sorted(a_null) == sorted(a)
    assert y[a == 1].mean() == 1.0 and y[a == 6].mean() == 0.0        # confounded before permutation
    assert abs(y[a_null == 1].mean() - 0.5) < 0.25 and abs(y[a_null == 6].mean() - 0.5) < 0.15
    assert abs(np.corrcoef(a_null, y)[0, 1]) < 0.15
    np.testing.assert_array_equal(moved_null, moved)
    assert moved_null[target].sum() == moved[target].sum()

    base = synthetic_inputs(n_states=4, counties_per_state=10, tracts=8)
    rng = np.random.default_rng(13)
    target = rng.random(len(base.ids)) < 0.6
    data = ws.WithinStateInputs(ids=base.ids, a=base.a, y=base.y, X=base.X, counties=base.counties,
                                states=base.states, target=target, moved=base.moved & target)
    a_null, moved_null = ws.permute_within_state(data.a, data.moved, data.states, seed=3)
    for s in np.unique(data.states):
        m = data.states == s
        assert sorted(a_null[m]) == sorted(data.a[m])
        assert moved_null[m & target].sum() == data.moved[m & target].sum()
    out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[linear_q('A6-Q')],
                              g_learners=[logistic_g('A7-g')], combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')],
                              null_learners=([linear_q('A6-Q')], [logistic_g('A7-g')]))
    expected = 2.0 * data.moved[target].mean()
    assert out['delivered_shift'] == pytest.approx(expected)
    assert out['null_delivered_shift'] == out['delivered_shift']
    assert out['results'][ws.NULL_LABEL]['delivered_shift_mmhg'] == out['delivered_shift']


def iqr_1e13_frame(value):
    """Third column with IQR exactly 1e-13 (not zero); the bin-3 replicate (a = 3.6) carries ``value``."""
    a, X, states, q = zero_iqr_frame(0.0)
    col = np.zeros(len(a))
    col[np.isin(a, [1.2, 2.2, 2.5, 4.5])] = 1e-13
    col[a == 3.6] = value
    return a, np.column_stack([X[:, :2], col]), states, q


def test_tiny_positive_iqr_is_a_caliper_not_a_zero_iqr_column():
    for value, expect_moved in ((1e-13, True), (0.5, False)):
        a, X, states, q = iqr_1e13_frame(value)
        assert ws.covariate_iqr(X)[2] == 1e-13
        for mode in ws.ZERO_IQR_MODES:
            s = ws.compute_within_state_support(a, X, states, delta=2.0, caliper=3.0, zero_iqr_mode=mode, **LEGACY)
            assert not s.zero_iqr_columns[2] and s.scales[2] == 1e-13
            assert s.supported[q] and s.moved[q] == expect_moved, (value, mode)
            sup, mv = oracle_support(a, X, states, delta=2.0, caliper=3.0, zero_iqr_mode=mode)
            np.testing.assert_array_equal(s.supported, sup)
            np.testing.assert_array_equal(s.moved, mv)


def test_hajek_influence_accounts_for_estimated_mean_ratio():
    n = 40
    counties = np.asarray([f'01{i % 8:03d}' for i in range(n)])
    locs = {f'01{i:03d}': (35.0, -100.0 + 0.3 * i) for i in range(8)}
    r_a = np.where(np.arange(n) % 2, 1.5, 0.5)
    res = ws.score_within_state_estimate('x', np.ones(n), np.zeros(n), np.zeros(n), r_a, np.arange(n) % 5,
                                         counties, locs, 1.0)
    hj = res['hajek_one_step']
    assert hj['psi'] == 0.0
    for key in ('se_iid', 'se_cluster', 'se_spatial_50km', 'se_spatial_100km', 'se_spatial_250km'):
        assert hj['inference'][key] == 0.0, key
    assert res['one_step']['inference']['se_iid'] > 0      # the unnormalised one-step still varies

    # Generic data: the iid SE matches the jackknife SE of the Hajek estimator (nuisances fixed).
    rng = np.random.default_rng(8)
    n = 400
    y, mu_a = rng.normal(size=n), rng.normal(0.0, 0.5, n)
    mu_d, r = mu_a + rng.normal(0.2, 0.1, n), np.exp(rng.normal(0.0, 0.5, n))
    counties = np.asarray([f'01{i:03d}' for i in range(n)])
    res = ws.score_within_state_estimate('x', y, mu_a, mu_d, r, np.arange(n) % 5, counties, {}, 1.0)

    def hajek(m):
        e = y[m] - mu_a[m]
        return np.mean(mu_d[m] - mu_a[m]) + np.mean(r[m] * e) / np.mean(r[m]) - np.mean(e)
    assert res['hajek_one_step']['psi'] == pytest.approx(hajek(np.ones(n, dtype=bool)))
    loo = np.asarray([hajek(np.arange(n) != i) for i in range(n)])
    jackknife = np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))
    assert res['hajek_one_step']['inference']['se_iid'] == pytest.approx(jackknife, rel=0.03)


def test_flag_strata_divide_by_the_shift_delivered_within_each_stratum():
    # terra's counterexample: 20 flag-1 rows move 2 mmHg with mu_d = 2; 20 flag-3 rows stay.
    n = 40
    flags = np.repeat([1, 3], 20)
    moved = flags == 1
    mu_d = np.where(moved, 2.0, 0.0)
    counties = np.asarray([f'01{i % 10:03d}' for i in range(n)])
    args = (np.zeros(n), np.zeros(n), mu_d, np.ones(n), np.arange(n) % 5, counties, {}, 1.0, flags)
    res = ws.score_within_state_estimate('x', *args, moved=moved, delta=2.0)
    assert res['delivered_shift_mmhg'] == 1.0 and res['one_step']['per_mmhg'] == 1.0
    flag1, flag3 = res['flag_stratified_descriptive']['flag_1'], res['flag_stratified_descriptive']['flag_3']
    assert flag1['delivered_shift_mmhg'] == 2.0 and flag1['one_step'] == 2.0 and flag1['per_mmhg'] == 1.0
    assert flag3['delivered_shift_mmhg'] == 0.0 and flag3['one_step'] == 0.0
    assert flag3['per_mmhg'] is None and flag3['se_cluster_per_mmhg'] is None and flag3['se_sp100_per_mmhg'] is None
    uniform = ws.score_within_state_estimate('x', *args)['flag_stratified_descriptive']['flag_1']
    assert uniform['delivered_shift_mmhg'] == 1.0 and uniform['per_mmhg'] == 2.0   # without moved: overall shift
    with pytest.raises(ContractError, match='delta \\* mean\\(moved\\)'):
        ws.score_within_state_estimate('x', *args, moved=moved, delta=3.0)
    with pytest.raises(ContractError, match='together'):
        ws.score_within_state_estimate('x', *args, moved=moved)
    payload = dict(ws.LABELS, config=dict(census={}, zero_iqr_mode='unit_scale'), delta=2.0, n_targets=n,
                   n_movers=20, delivered_shift_mmhg=1.0, identification_disclosure='-', results={'x': res})
    assert 'one-step n/a y/mmHg (cluster SE n/a, Sp-100 SE n/a)' in ws._readout(payload, 0.0)


# ---------------------------------------------------------------------------
# (g) A7-g inner-ensemble eval logits; state-clustered CR1 + t(G_eff - 1)
# ---------------------------------------------------------------------------

def origin_pairs(seed=3, n=600, n_counties=24):
    rng = np.random.default_rng(seed)
    counties = np.asarray([f'01{c:03d}' for c in rng.integers(0, n_counties, n)])
    F0 = rng.normal(size=(n, 3))
    F1 = F0 + np.asarray([0.6, 0.0, 0.0])                    # shifted copies: a learnable density ratio
    return F0, F1, rng.normal(size=(150, 3)), counties


def test_inner_ensemble_averages_inner_fold_logits_without_a_final_fit():
    F0, F1, F_ev, counties = origin_pairs()
    built = []

    def factory(seed):
        built.append(seed)
        return LogisticRegression(C=1.0, max_iter=500)

    ratio, diag = ws.fit_platt_calibrated_origin(F0, F1, F_ev, counties, factory, seed=10)
    assert built == [10, 11, 12] and diag['eval_mode'] == 'inner_ensemble'      # no seed + 99 refit
    X_pair, y_pair = np.vstack([F0, F1]), np.repeat([0, 1], len(F0))
    oof, eval_logits = np.zeros(len(y_pair)), []
    for tr, va in GroupKFold(n_splits=3).split(X_pair, y_pair, groups=np.concatenate([counties, counties])):
        m = LogisticRegression(C=1.0, max_iter=500).fit(X_pair[tr], y_pair[tr])
        oof[va] = ws._raw_logits(m, X_pair[va], 'proba')
        eval_logits.append(ws._raw_logits(m, F_ev, 'proba'))
    expected, platt = ws.platt_calibrate_odds(oof, y_pair, np.mean(eval_logits, axis=0))
    np.testing.assert_allclose(ratio, expected, rtol=1e-12)
    assert diag['slope'] == pytest.approx(platt['slope'])

    built.clear()
    legacy, legacy_diag = ws.fit_platt_calibrated_origin(F0, F1, F_ev, counties, factory, seed=10,
                                                         eval_mode='final_refit')
    assert built == [10, 11, 12, 109] and legacy_diag['eval_mode'] == 'final_refit'
    assert not np.allclose(legacy, ratio)
    with pytest.raises(ContractError, match='unknown eval_mode'):
        ws.fit_platt_calibrated_origin(F0, F1, F_ev, counties, factory, seed=10, eval_mode='mean_ratio')


def test_glearner_eval_mode_defaults_to_inner_ensemble_and_propagates():
    assert ws.GLearner('g', ws.logit_classifier_factory, seed=0).eval_mode == 'inner_ensemble'
    data = synthetic_inputs(n_states=3, counties_per_state=8, tracts=6)
    splits = ws.make_balanced_county_folds(data.counties, data.states, data.a, 3)
    g_new = logistic_g('new')
    g_old = ws.GLearner('old', g_new.factory, seed=0, eval_mode='final_refit')
    fit = ws.fit_cross_fitted_within_state(data, splits, delta=2.0, q_learners=[], g_learners=[g_new, g_old])
    assert {d['eval_mode'] for d in fit.platt['new']} == {'inner_ensemble'}
    assert {d['eval_mode'] for d in fit.platt['old']} == {'final_refit'}


def test_state_cluster_inference_design_df_cr1_t_math():
    u = np.asarray([1.0, 2.0, -0.5, -1.5, 0.5, -1.5])         # centred; U_s = (3, -2, -1), D = 14
    states = np.asarray(['A', 'A', 'B', 'B', 'C', 'C'])
    se = np.sqrt(14.0) / 6.0
    own = ws.compute_state_cluster_inference(u, states)        # equal target mass: G* = 3, df = 2
    assert own['n_states'] == 3 and own['se_state'] == pytest.approx(se)
    assert own['s_max_state'] == pytest.approx(9.0 / 14.0)
    assert own['g_eff_state_realized'] == pytest.approx(2.0)   # 1 / ((81 + 16 + 1) / 196): diagnostic only
    assert own['design_mass_source'] == 'target_mass' and own['g_star_design'] == pytest.approx(3.0)
    assert own['df_eff'] == pytest.approx(3.0) and own['df'] == pytest.approx(2.0)
    assert own['se_state_cr1_unfloored'] == pytest.approx(se * np.sqrt(1.5)) == own['se_state_cr1']
    assert own['t_crit'] == pytest.approx(student_t.ppf(0.975, 2.0))
    # Riesz mass concentrated in state C: G* = 1 is floored at 2, so df = 1 (never below).
    r_a = np.asarray([1.0, 1.0, 1.0, 1.0, 3.0, 3.0])
    conc = ws.compute_state_cluster_inference(u, states, r_a=r_a)
    assert conc['design_mass_source'] == 'riesz_mass' and conc['g_star_design'] == pytest.approx(1.0)
    assert conc['df_floored'] and conc['df'] == pytest.approx(1.0) and conc['t_crit'] == pytest.approx(12.706204736)
    assert conc['se_state_cr1'] == pytest.approx(se * np.sqrt(2.0))
    # r_a == 1 carries no Riesz mass: the equal-target mass fallback applies.
    flat = ws.compute_state_cluster_inference(u, states, r_a=np.ones(6))
    assert flat['design_mass_source'] == 'target_mass' and flat['g_star_design'] == pytest.approx(3.0)
    # Target weights enter as q^2 (r - 1)^2.
    w = np.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 3.0])
    q = w / w.sum()
    v = np.asarray([0.0, 0.0, q[4] ** 2 * 4.0 + q[5] ** 2 * 4.0]) + np.asarray([q[0] ** 2 + q[1] ** 2,
                                                                                 q[2] ** 2 + q[3] ** 2, 0.0])
    mixed = ws.compute_state_cluster_inference(u, states, weights=w, r_a=np.asarray([2.0, 0.0, 2.0, 0.0, 3.0, 3.0]))
    assert mixed['g_star_design'] == pytest.approx(1.0 / np.sum((v / v.sum()) ** 2))
    # Two states: df is capped at n_states - 1 = 1 whatever G* is.
    two = ws.compute_state_cluster_inference(np.r_[np.ones(50), -np.ones(50)], np.repeat(['A', 'B'], 50))
    assert two['df'] == pytest.approx(1.0) and two['t_crit'] == pytest.approx(12.706204736174707)
    # The floor: the reported CR1 SE is max(unfloored, se_floor), and a zero state variance is 0, not undefined.
    floored = ws.compute_state_cluster_inference(u, states, se_floor=1.0)
    assert floored['se_floor_binding'] and floored['se_state_cr1'] == 1.0 > floored['se_state_cr1_unfloored']
    zero = ws.compute_state_cluster_inference(np.zeros(6), states, se_floor=0.0)
    assert zero['se_state_cr1'] == 0.0 and np.isfinite(zero['t_crit'])
    with pytest.raises(ContractError, match='se_floor'):
        ws.compute_state_cluster_inference(u, states, se_floor=-1.0)


def test_realized_score_df_explosions_cannot_recur():
    """Audit C1 regression: realized g_eff_state gave df < 1 in 9.6% of Suite B draws (max t_crit 6.15e8)."""
    rng = np.random.default_rng(20261203)
    states = np.repeat([f's{i:02d}' for i in range(12)], 40)
    r_a = np.exp(rng.normal(0.0, 0.4, len(states)))
    legacy_below_one, worst_t = 0, 0.0
    for _ in range(400):
        scale = np.repeat(np.exp(rng.normal(0.0, 1.5, 12)), 40)       # one state can dominate the realized scores
        u = rng.normal(size=len(states)) * scale
        u -= u.mean()
        U = np.bincount(np.unique(states, return_inverse=True)[1], weights=u)
        realized = 1.0 / np.sum((U ** 2 / np.sum(U ** 2)) ** 2)
        legacy_below_one += realized - 1.0 < 1.0                       # the old t(g_eff_state - 1) rule
        floor = 0.8 * np.sqrt(np.sum(U ** 2)) / len(u)
        inf = ws.compute_state_cluster_inference(u, states, r_a=r_a, se_floor=floor)
        assert inf['df'] >= 1.0 and inf['df'] <= 11.0
        assert inf['t_crit'] <= student_t.ppf(0.975, 1.0) + 1e-12
        assert inf['se_state_cr1'] >= floor and inf['se_state_cr1'] >= inf['se_state_cr1_unfloored'] - 1e-15
        assert inf['g_star_design'] == pytest.approx(ws.design_cluster_dof(states, r_a=r_a)['g_star_design'])
        worst_t = max(worst_t, inf['t_crit'])
    assert legacy_below_one > 0                                        # the old rule does explode on these draws
    assert worst_t < 3.0                                               # design G* ~ 12: t_crit ~ t_{0.975}(11)


def test_state_cluster_inference_single_state_is_degenerate():
    u = np.asarray([1.0, -2.0, 0.5, 0.5])
    one = ws.compute_state_cluster_inference(u, np.full(4, 'US'), se_floor=0.1)
    assert one['n_states'] == 1 and one['g_eff_state_realized'] is None
    assert one['se_state_cr1'] is None and one['t_crit'] is None
    rng = np.random.default_rng(4)
    n = 60
    y, mu_a = rng.normal(size=n), rng.normal(size=n) * 0.1
    res = ws.score_within_state_estimate('x', y, mu_a, mu_a + 0.2, np.exp(rng.normal(0, 0.3, n)), np.arange(n) % 5,
                                         np.asarray([f'c{i % 12}' for i in range(n)]), {}, 1.0,
                                         states=np.full(n, 'US'))
    assert res['one_step']['ci95_state_cr1_t_per_mmhg'] is None
    assert res['hajek_one_step']['se_state_cr1_per_mmhg'] is None and res['one_step']['g_eff_state_realized'] is None


def test_score_state_cr1_uses_design_df_and_the_cluster_conley_floor():
    rng = np.random.default_rng(8)
    n = 400
    counties = np.asarray([f'{s:02d}{c:03d}' for s, c in zip(rng.integers(1, 9, n), rng.integers(0, 6, n))])
    states = np.asarray([c[:2] for c in counties])
    locs = {c: (35.0 + 0.2 * int(c[:2]), -100.0 + 0.3 * int(c[2:])) for c in set(counties.tolist())}
    y, mu_a = rng.normal(size=n), rng.normal(size=n) * 0.2
    mu_d, r_a = mu_a + 0.1, np.exp(rng.normal(0.0, 0.4, n))
    base = ws.score_within_state_estimate('x', y, mu_a, mu_d, r_a, np.arange(n) % 5, counties, locs, 1.4)
    res = ws.score_within_state_estimate('x', y, mu_a, mu_d, r_a, np.arange(n) % 5, counties, locs, 1.4,
                                         states=states)
    for key in ('one_step', 'hajek_one_step'):
        assert base[key].items() <= res[key].items()                        # every non-state key is unchanged
        assert 'se_state_cr1_per_mmhg' not in base[key]
        block = res[key]
        floor = max(block['se_cluster_per_mmhg'], block['se_sp100_per_mmhg'])
        assert block['se_cluster_floor_per_mmhg'] == pytest.approx(floor)
        assert block['se_state_cr1_per_mmhg'] >= floor                     # never below the cluster/Conley SE
        assert block['se_state_cr1_per_mmhg'] == pytest.approx(max(block['se_state_cr1_unfloored_per_mmhg'], floor))
        assert block['df_state_cr1'] >= 1.0 and block['t_crit_state_cr1'] == pytest.approx(
            student_t.ppf(0.975, block['df_state_cr1']))
        lo, hi = block['ci95_state_cr1_t_per_mmhg']
        b, se, t = block['per_mmhg'], block['se_state_cr1_per_mmhg'], block['t_crit_state_cr1']
        assert (lo, hi) == (pytest.approx(b - t * se), pytest.approx(b + t * se))
    eif = (mu_d - mu_a) + (r_a - 1.0) * (y - mu_a)
    psi = eif.mean()
    os_ = res['one_step']
    ref = ws.compute_state_cluster_inference((eif - psi) / 1.4, states, r_a=r_a,
                                             se_floor=max(os_['se_cluster_per_mmhg'], os_['se_sp100_per_mmhg']))
    assert os_['se_state_per_mmhg'] == pytest.approx(ref['se_state'])
    assert os_['se_state_cr1_per_mmhg'] == pytest.approx(ref['se_state_cr1'])
    assert os_['g_star_design'] == pytest.approx(ws.design_cluster_dof(states, r_a=r_a)['g_star_design'])
    assert os_['g_eff_state_realized'] == pytest.approx(ref['g_eff_state_realized'])
    assert json.loads(json.dumps(res))['one_step']['state_inference']['df_source'] == 'design_riesz_mass'


def test_run_within_state_passes_target_states_to_every_estimate():
    data = synthetic_inputs(n_states=4, counties_per_state=8, tracts=6)
    out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[linear_q('A6-Q')],
                              g_learners=[logistic_g('A7-g')], combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')],
                              null_learners=([linear_q('A6-Q')], [logistic_g('A7-g')]))
    for label in (ws.PRIMARY_LABEL, ws.NULL_LABEL):
        for key in ('one_step', 'hajek_one_step'):
            block = out['results'][label][key]
            assert block['state_inference']['n_states'] == 4 and block['se_state_cr1_per_mmhg'] > 0
            assert len(block['ci95_state_cr1_t_per_mmhg']) == 2
    assert {d['eval_mode'] for d in out['platt']['A7-g']} == {'inner_ensemble'}


# ---------------------------------------------------------------------------
# Milestone D audit remediation: C7 support alignment
# ---------------------------------------------------------------------------

def brute_force_target_comparators(a, X, states, supported, q, b, *, caliper, bin_width=1.0, groups=None):
    """Distinct target comparators of query q (same state, missingness and caliper) in bin b."""
    scales = ws.covariate_iqr(X)
    scales = np.where(scales > 0, scales, 1.0)
    groups = np.arange(len(a)) if groups is None else np.asarray(groups)
    found = set()
    for r in range(len(a)):
        if not supported[r] or groups[r] == groups[q] or states[r] != states[q]:
            continue
        if (np.isnan(X[r]) != np.isnan(X[q])).any():
            continue
        obs = ~np.isnan(X[q])
        if np.all(np.abs(X[r, obs] - X[q, obs]) <= caliper * scales[obs]) and int(np.floor(a[r] / bin_width)) == b:
            found.add(groups[r])
    return len(found)


def test_aligned_movers_never_land_in_a_bin_without_target_comparators():
    rng = np.random.default_rng(31)
    n = 300
    states = np.asarray(['01', '02'])[rng.integers(0, 2, n)]
    a = rng.normal(5.0, 1.5, n)
    X = rng.normal(size=(n, 2))
    X[rng.random(n) < 0.1, 1] = np.nan
    # Upper bins are occupied by pool rows that are not eligible targets (e.g. training-only roles): the ratio
    # never sees them, so a mover may not land there.
    query = a <= 5.5
    legacy = ws.compute_within_state_support(a, X, states, query, delta=2.0, caliper=2.0, **LEGACY)
    aligned = ws.compute_within_state_support(a, X, states, query, delta=2.0, caliper=2.0)
    np.testing.assert_array_equal(aligned.supported, legacy.supported)          # targets frozen, never iterated
    assert (aligned.moved <= legacy.moved).all() and aligned.n_movers < legacy.n_movers
    assert aligned.n_movers_unaligned == legacy.n_movers
    for q in np.flatnonzero(aligned.moved):
        for b in range(int(np.floor(a[q])), int(np.floor(a[q] + 2.0)) + 1):
            assert brute_force_target_comparators(a, X, states, aligned.supported, q, b, caliper=2.0) >= 2
    dropped = np.flatnonzero(legacy.moved & ~aligned.moved)
    assert len(dropped) > 0
    for q in dropped:                     # each dropped mover lacks two target comparators on some path bin
        path = range(int(np.floor(a[q])), int(np.floor(a[q] + 2.0)) + 1)
        assert min(brute_force_target_comparators(a, X, states, aligned.supported, q, b, caliper=2.0)
                   for b in path) < 2


def test_comparator_groups_count_distinct_sites_and_exclude_the_query_site():
    # Bin 2 is replicated by two rows of ONE physical site (g9) and one other site: only 2 distinct comparators.
    a = np.asarray([0.5, 1.2, 1.4, 1.6, 2.2, 2.3, 2.6, 3.5])
    X = np.zeros((len(a), 1))
    states = np.full(len(a), 'S')
    rows = ws.compute_within_state_support(a, X, states, delta=1.0, caliper=1.0, **LEGACY)
    groups = np.asarray(['g0', 'g1', 'g2', 'g3', 'g9', 'g9', 'g6', 'g7'])
    sites = ws.compute_within_state_support(a, X, states, delta=1.0, caliper=1.0, comparator_groups=groups,
                                            **LEGACY)
    q = 1                                                   # a = 1.2 moves into bin 2
    assert rows.moved[q] and sites.moved[q]                 # g9 + g6 = 2 distinct comparators in bin 2
    one_site = np.asarray(['g0', 'g1', 'g2', 'g3', 'g9', 'g9', 'g9', 'g7'])
    assert not ws.compute_within_state_support(a, X, states, delta=1.0, caliper=1.0, comparator_groups=one_site,
                                               **LEGACY).moved[q]   # 3 rows of one site replicate nothing
    # Two years of the query's own site never count as its comparators.
    own = np.asarray(['g0', 'g1', 'g1', 'g3', 'g1', 'g1', 'g6', 'g7'])
    site_own = ws.compute_within_state_support(a, X, states, delta=1.0, caliper=1.0, comparator_groups=own, **LEGACY)
    assert not site_own.moved[q]
    with pytest.raises(ContractError, match='comparator groups'):
        ws.compute_within_state_support(a, X, states, comparator_groups=groups[:-1])


# ---------------------------------------------------------------------------
# C9: ratio influence function for every per-mmHg SE
# ---------------------------------------------------------------------------

def test_zero_noise_linear_shift_has_exactly_zero_ratio_influence_se():
    """phi_i = beta s_i exactly: the per-mmHg estimand has no sampling variability (fixed-dose SE is spurious)."""
    rng = np.random.default_rng(5)
    n, beta, delta = 360, -0.07, 2.0
    counties = np.asarray([f'{s:02d}{c:03d}' for s, c in zip(np.arange(n) % 6, np.arange(n) % 30)])
    states = np.asarray([c[:2] for c in counties])
    locs = {c: (35.0 + 0.1 * int(c[2:]), -100.0 + 0.2 * int(c[:2])) for c in set(counties.tolist())}
    share = np.asarray([0.0, 0.2, 0.5, 0.7, 0.9, 0.917])[np.arange(n) % 6]   # state mover shares 0-91.7%
    moved = rng.random(n) < share
    s = np.where(moved, delta, 0.0)
    y = mu_a = np.zeros(n)
    mu_d = beta * s                                                        # phi = beta * s exactly
    r_a = np.exp(rng.normal(0.0, 0.3, n))
    res = ws.score_within_state_estimate('x', y, mu_a, mu_d, r_a, np.arange(n) % 5, counties, locs, s.mean(),
                                         moved=moved, delta=delta, states=states)
    for key in ('one_step', 'hajek_one_step'):
        o = res[key]
        assert o['per_mmhg'] == pytest.approx(beta, rel=1e-12) and o['variance'] == 'ratio_influence'
        for se in ('se_iid', 'se_cluster', 'se_sp50', 'se_sp100', 'se_sp250', 'se_state', 'se_state_cr1'):
            assert o[f'{se}_per_mmhg'] == pytest.approx(0.0, abs=1e-14), (key, se)
        assert o['ci95_state_cr1_t_per_mmhg'] == [pytest.approx(beta, rel=1e-12)] * 2
        assert o['se_fixed_dose_cluster_per_mmhg'] > 1e-3                # the old fixed-dose rule's spurious SE
        assert o['se_fixed_dose_state_cr1_per_mmhg'] > 1e-3


def test_ratio_influence_matches_anchor_ratio_influence_and_the_jackknife():
    rng = np.random.default_rng(9)
    n = 300
    counties = np.asarray([f'c{i % 40:02d}' for i in range(n)])
    y, mu_a = rng.normal(size=n), rng.normal(0.0, 0.4, n)
    mu_d, r_a = mu_a + rng.normal(0.3, 0.2, n), np.exp(rng.normal(0.0, 0.4, n))
    moved = rng.random(n) < 0.6
    res = ws.score_within_state_estimate('x', y, mu_a, mu_d, r_a, np.arange(n) % 5, counties, {},
                                         2.0 * moved.mean(), moved=moved, delta=2.0)
    beta, _, _, u_ratio, _ = an.per_mmhg_influence(y, mu_a, mu_d, r_a, moved, 2.0, np.ones(n))
    assert res['one_step']['per_mmhg'] == pytest.approx(beta, rel=1e-12)
    assert res['one_step']['se_cluster_per_mmhg'] == pytest.approx(
        an.cluster_influence(u_ratio, counties)['se_cluster'], rel=1e-10)
    beta_h, _, _, u_ratio_h, _ = an.per_mmhg_influence(y, mu_a, mu_d, r_a, moved, 2.0, np.ones(n), hajek=True)
    assert res['hajek_one_step']['per_mmhg'] == pytest.approx(beta_h, rel=1e-12)
    assert res['hajek_one_step']['se_cluster_per_mmhg'] == pytest.approx(
        an.cluster_influence(u_ratio_h, counties)['se_cluster'], rel=1e-10)
    phi = (mu_d - mu_a) + (r_a - 1.0) * (y - mu_a)
    s = 2.0 * moved
    loo = np.asarray([np.delete(phi, i).mean() / np.delete(s, i).mean() for i in range(n)])
    jackknife = np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))
    assert res['one_step']['se_iid_per_mmhg'] == pytest.approx(jackknife, rel=0.03)
    assert res['one_step']['se_fixed_dose_iid_per_mmhg'] != pytest.approx(jackknife, rel=0.03)


# ---------------------------------------------------------------------------
# C8: outcome-blind, target-weighted ratio gate
# ---------------------------------------------------------------------------

def test_ratio_gate_metrics_are_the_exact_target_weighted_formulas():
    rng = np.random.default_rng(12)
    n = 500
    a = rng.uniform(0.0, 10.0, n)
    moved = rng.random(n) < 0.7
    a_d = a + 2.0 * moved
    r_a = np.exp(rng.normal(0.0, 0.3, n))
    r_d = np.where(moved, r_a * np.exp(rng.normal(0.1, 0.1, n)), r_a)
    w = rng.uniform(0.5, 2.0, n)
    q = w / w.sum()
    gate = ws.evaluate_ratio_gate(r_a, r_d, a, a_d, weights=w, platt_slopes=[0.9, 1.1, 0.4], learner='g')
    assert gate['outcome_blind'] and gate['learner'] == 'g' and gate['n_folds'] == 3
    assert gate['min_platt_slope'] == 0.4 and gate['weighted_mean_r_a'] == pytest.approx(q @ r_a)
    assert gate['mass_error'] == pytest.approx(abs(q @ r_a - 1.0))
    a_bar = q @ a
    ratio = (q @ ((r_a - 1.0) * (a - a_bar))) / (q @ (a_d - a))
    assert gate['shift_balance_ratio'] == pytest.approx(ratio) and gate['shift_balance_error'] == pytest.approx(
        abs(ratio - 1.0))
    nu2 = q @ (2.0 * (r_d - r_a) - (r_a - 1.0) ** 2)
    assert gate['nu2_orth'] == pytest.approx(nu2) and gate['ulsif'] == pytest.approx(q @ (r_a ** 2 - 2.0 * r_d))
    assert gate['nu2_orth'] == pytest.approx(-1.0 - gate['ulsif'])
    assert gate['kappa'] == pytest.approx((q @ r_d) / (q @ r_a ** 2) - 1.0)
    assert gate['abs_kappa_within_cap'] == (abs(gate['kappa']) <= 0.25)
    low = gate['tail_balance']['lower_min_plus_4mmHg']
    t4 = a.min() + 4.0
    assert low['shift_change'] == pytest.approx(q @ (a_d <= t4) - q @ (a <= t4))
    assert low['ratio_change'] == pytest.approx(q @ (r_a * (a <= t4)) - q @ (a <= t4))
    assert set(gate['tail_balance']) == {'lower_min_plus_4mmHg', 'lower_min_plus_2mmHg', 'upper_max_minus_4mmHg',
                                         'upper_max_minus_2mmHg'}
    assert gate['passed'] == all(gate['checks'].values())
    json.dumps(gate, allow_nan=False)


def test_ratio_gate_rejects_inverted_miscalibrated_and_trivial_ratios():
    rng = np.random.default_rng(3)
    n = 4000
    a = rng.normal(0.0, 1.0, n)
    moved = np.ones(n, dtype=bool)
    delta = 0.3
    a_d = a + delta
    r_a = np.exp(delta * a - delta ** 2 / 2)          # exact N(0,1) -> N(delta,1) shift ratio
    r_d = np.exp(delta * a_d - delta ** 2 / 2)
    good = ws.evaluate_ratio_gate(r_a, r_d, a, a_d, platt_slopes=[0.8] * 5)
    assert good['passed'] and good['shift_balance_error'] < 0.1 and good['nu2_orth'] > 0
    inverted = ws.evaluate_ratio_gate(r_a, r_d, a, a_d, platt_slopes=[0.8, 0.9, -0.02, 0.7, 0.8])
    assert not inverted['passed'] and inverted['checks'] == dict(good['checks'], platt_slope_positive=False)
    shrunk = ws.evaluate_ratio_gate(0.7 * r_a, 0.7 * r_d, a, a_d, platt_slopes=[0.8] * 5)   # E[r_a] = 0.7
    assert not shrunk['checks']['mass'] and not shrunk['passed']
    flat = ws.evaluate_ratio_gate(np.ones(n), np.ones(n), a, a_d, platt_slopes=[0.8] * 5)
    assert flat['nu2_orth'] == 0.0 and not flat['checks']['nu2_orth_positive']        # must strictly beat r == 1
    assert not flat['checks']['centered_shift_balance']
    assert not ws.evaluate_ratio_gate(r_a, r_d, a, a_d)['checks']['platt_slope_positive']   # no folds: not evaluable
    assert not ws.evaluate_ratio_gate(r_a, r_a, a, a, platt_slopes=[1.0])['checks']['centered_shift_balance']


def test_select_g_learner_ranks_passing_learners_by_balance_then_ulsif():
    def gate(passed, err, ulsif):
        return dict(passed=passed, shift_balance_error=err, ulsif=ulsif)
    gates = {'A7-g': gate(True, 0.05, -1.10), 'B0_gbm_origin': gate(True, 0.055, -1.30),
             'B0_logit_origin': gate(True, 0.15, -2.00), 'bad': gate(False, 0.0, -9.0)}
    sel = ws.select_g_learner(gates)
    assert sel['inference_tier'] == 'doubly_robust' and sel['failing'] == ['bad']
    assert sel['ranking'] == ['B0_gbm_origin', 'A7-g', 'B0_logit_origin']   # 0.05 vs 0.055 tie -> uLSIF
    assert sel['selected_g_learner'] == 'B0_gbm_origin'
    strict = ws.select_g_learner(gates, tie_tolerance=0.0)
    assert strict['selected_g_learner'] == 'A7-g'
    none = ws.select_g_learner({k: dict(v, passed=False) for k, v in gates.items()})
    assert none['selected_g_learner'] is None and none['inference_tier'] == 'descriptive_plugin_only'
    assert none['ranking'] == []


def test_run_within_state_records_ratio_gates_tiers_and_multi_seed_nulls():
    data = synthetic_inputs(n_states=4, counties_per_state=8, tracts=6)
    g = [logistic_g('A7-g'), logistic_g('B0_gbm_origin'), logistic_g('B0_logit_origin')]
    out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[linear_q('A6-Q'), linear_q('B0_hist_gbm')],
                              g_learners=g, null_learners=([linear_q('A6-Q')], [logistic_g('A7-g')]),
                              n_null_perms=3)
    assert set(out['ratio_gates']) == {'A7-g', 'B0_gbm_origin', 'B0_logit_origin'}
    assert out['inference_tier'] in ws.INFERENCE_TIERS
    expected = ws.select_g_learner(out['ratio_gates'])
    assert out['selected_g_learner'] == expected['selected_g_learner']
    for label, q, g_name in ws.DEFAULT_COMBOS:
        res = out['results'][label]
        assert res['g_learner'] == g_name and res['ratio_gate'] == out['ratio_gates'][g_name]
        assert res['inference_tier'] == ('doubly_robust' if res['ratio_gate']['passed'] else 'descriptive_plugin_only')
        assert res['cv_tmle']['diagnostic_only'] is True and 'kappa' in res['cv_tmle']
        assert res['confounding_bounds']['method'] == 'dml_riesz_ovb_chernozhukov_2026'
        assert res['confounding_bounds']['ratio_gate_passed'] == res['ratio_gate']['passed']
        assert 'rv_q1' not in res['confounding_bounds'] and res['confounding_bounds']['ols_cinelli_hazlett_rv'] is None
    nd = out['null_distribution']
    assert nd['n_perms'] == 3 and nd['seeds'] == [ws.NULL_SEED, ws.NULL_SEED + 1, ws.NULL_SEED + 2]
    assert nd['draws'][0] == out['results'][ws.NULL_LABEL]['one_step']['per_mmhg']
    # The null learners are other objects than the primary's, so they are refitted on the unpermuted data.
    assert nd['observed_label'] == 'null_learners_on_unpermuted_data' and nd['primary_label'] == ws.PRIMARY_LABEL
    assert nd['observed_per_mmhg'] == out['results'][ws.PRIMARY_LABEL]['one_step']['per_mmhg']
    observed = nd['null_observed_per_mmhg']
    assert nd['p_two_sided'] == pytest.approx((1 + sum(abs(d) >= abs(observed) for d in nd['draws'])) / 4)
    assert nd['sd_per_mmhg'] == pytest.approx(np.std(nd['draws'], ddof=1))
    assert out['results'][ws.NULL_LABEL]['null_distribution'] == nd
    single = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[linear_q('A6-Q')],
                                 g_learners=[logistic_g('A7-g')], combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')],
                                 null_learners=([linear_q('A6-Q')], [logistic_g('A7-g')]))
    assert single['null_distribution']['n_perms'] == 1 and single['null_distribution']['sd_per_mmhg'] is None
    assert single['results'][ws.NULL_LABEL]['one_step']['per_mmhg'] == pytest.approx(nd['draws'][0])
    with pytest.raises(ContractError, match='n_null_perms'):
        ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[linear_q('A6-Q')],
                            g_learners=[logistic_g('A7-g')], combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')],
                            n_null_perms=0)
    payload = dict(ws.LABELS, config=dict(census={}, zero_iqr_mode='unit_scale'), delta=2.0, n_targets=out['n_targets'],
                   n_movers=out['n_movers'], delivered_shift_mmhg=out['delivered_shift'], identification_disclosure='-',
                   results=out['results'], ratio_gates=out['ratio_gates'], inference_tier=out['inference_tier'],
                   selected_g_learner=out['selected_g_learner'], null_distribution=nd)
    readout = ws._readout(payload, 0.0)
    assert 'Outcome-blind ratio gate' in readout and 'Permutation null: 3 draw(s)' in readout
    assert 'design-based df' in readout


def test_summarize_null_draws_and_cli_production_defaults():
    nd = ws.summarize_null_draws([0.1, -0.3, 0.05], [7, 8, 9], 0.2, 'p')
    assert nd['p_two_sided'] == pytest.approx(2 / 4) and nd['mean_per_mmhg'] == pytest.approx(-0.05)
    assert ws.summarize_null_draws([0.1], [7], None)['p_two_sided'] is None
    with pytest.raises(ContractError):
        ws.summarize_null_draws([], [], 0.1)
    args = ws.parse_args(['--prepared-dir', 'p', '--geography-json', 'g', '--out-dir', 'o'])
    assert args.n_null_perms == ws.N_NULL_PERMS_PRODUCTION == 20 and not args.no_align_destination



# ---------------------------------------------------------------------------
# deep review-gate regressions (terra, astra)
# ---------------------------------------------------------------------------

def test_zero_target_weight_rows_never_count_as_a_state():
    """terra / astra: a state with no target mass made one effective state look like two (df 1, SE = floor)."""
    inf = ws.compute_state_cluster_inference(np.array([1.0, -1.0, 0.0]), np.array(['A', 'A', 'B']),
                                             weights=np.array([0.5, 0.5, 0.0]), r_a=np.array([2.0, 2.0, 2.0]),
                                             se_floor=0.1)
    assert inf['n_states'] == 1 and inf['se_state_cr1'] is None and inf['t_crit'] is None and inf['df'] is None
    two = ws.compute_state_cluster_inference(np.array([1.0, -1.0, 0.5, -0.5]), np.array(['A', 'A', 'B', 'B']),
                                             weights=np.array([0.5, 0.5, 0.25, 0.0]), r_a=np.full(4, 2.0))
    assert two['n_states'] == 2 and two['se_state'] == pytest.approx(0.5 / 4)   # scaling keeps 1 / n
    with pytest.raises(ContractError, match='positive target weight'):
        ws.compute_state_cluster_inference(np.zeros(2), np.array(['A', 'B']), weights=np.zeros(2))


def test_linear_zero_noise_shift_has_exactly_zero_ratio_se_and_an_exact_suite_b_pass():
    """astra: eif - psi - beta (s - s_bar) left float64 residue; resid = eif - beta s, then centre, is exactly 0."""
    from oxyformer.explore import suite_b as sb
    m = np.arange(10) < 9
    b = 5 / 128
    y = np.full(10, 70.0)
    s = ws.score_within_state_estimate('linear', y, y, y + 2 * b * m, np.ones(10), np.arange(10) % 2,
                                       np.arange(10).astype(str), {}, 1.8, moved=m, delta=2)
    assert s['one_step']['per_mmhg'] == 5 / 128
    for key in ('one_step', 'hajek_one_step'):
        assert s[key]['se_cluster_per_mmhg'] == 0.0 and s[key]['se_iid_per_mmhg'] == 0.0
    ev = sb.evaluate_release_gates([sb.suite_b_record(s, b)] * 1000, scenario='SB4_flag3_heterosked_spatial',
                                   se_key='cluster')
    assert ev['verdict'] == 'PASS' and ev['coverage'] == 1.0


def test_ratio_gate_rejects_negative_ratios_and_nan_slopes_and_checks_mass_exactly():
    """astra: negative r passed, min([1, nan]) == 1 passed, and rounding q @ r_a before - 1 failed a true 0.1."""
    a, a_d = np.array([100.0, 110.0]), np.array([103.0, 110.0])
    negative = ws.evaluate_ratio_gate(np.array([-0.1, 2.1]), np.array([2.1, 2.1]), a, a_d, platt_slopes=[1.0])
    assert negative['checks']['nonnegative'] is False and not negative['passed']
    for slopes in ([1.0, float('nan')], [float('nan'), 1.0], [1.0, float('inf')]):
        gate = ws.evaluate_ratio_gate(np.array([0.8, 1.4]), np.array([1.4, 1.4]), a, a_d, platt_slopes=slopes)
        assert gate['checks']['platt_slope_positive'] is False and not gate['passed']
        assert gate['min_platt_slope'] is None and gate['n_nonfinite_platt_slopes'] == 1
        json.dumps(gate, allow_nan=False)
    exact = ws.evaluate_ratio_gate([0.8, 1.4], [1.4, 1.4], [100, 110], [103, 110], platt_slopes=[1])
    assert exact['mass_error'] <= 0.10 and exact['checks']['mass'] and exact['passed']


class _ColumnQ:
    """Q1 predicts the centred first covariate (feature column 2); Q0 predicts zeros."""

    def __init__(self, zero):
        self.zero = zero

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X)) if self.zero else X[:, 2] - X[:, 2].mean()


def test_permutation_null_compares_draws_with_the_same_estimator_on_unpermuted_data():
    """astra: with Y == 0 the Q0 null is 0 on every draw and on the unpermuted data, so p = 1 (not 1/21)."""
    base = synthetic_inputs(n_states=3, counties_per_state=8, tracts=6, seed=3)
    data = ws.WithinStateInputs(ids=base.ids, a=base.a, y=np.zeros(len(base.ids)), X=np.nan_to_num(base.X),
                                counties=base.counties, states=base.states, target=base.target, moved=base.moved)
    q1, q0 = ws.QLearner('Q1', lambda s: _ColumnQ(False), 0), ws.QLearner('Q0', lambda s: _ColumnQ(True), 0)
    g = logistic_g('A7-g')
    out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q1], g_learners=[g],
                              combos=[(ws.PRIMARY_LABEL, 'Q1', 'A7-g')], null_learners=([q0], [g]), n_null_perms=20)
    nd = out['null_distribution']
    assert nd['draws'] == [0.0] * 20 and nd['null_observed_per_mmhg'] == 0.0
    assert nd['p_two_sided'] == 1.0 and nd['observed_label'] == 'null_learners_on_unpermuted_data'
    assert abs(nd['observed_per_mmhg']) > 0                             # the primary Q1 estimate is not the comparator
    # Identical learner objects: the combination's own unpermuted value is reused (no extra fit).
    same = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q0], g_learners=[g],
                               combos=[(ws.PRIMARY_LABEL, 'Q0', 'A7-g')], null_learners=([q0], [g]), n_null_perms=2)
    assert same['null_distribution']['observed_label'] == f'combo:{ws.PRIMARY_LABEL}'
    assert same['null_distribution']['null_observed_per_mmhg'] == same['null_distribution']['observed_per_mmhg']


# ---------------------------------------------------------------------------
# deep review-gate round 2 regressions (astra)
# ---------------------------------------------------------------------------

def test_permuted_draws_use_the_observed_delivered_shift_arithmetic():
    """astra: delta * mean(moved) = 0.30000000000000004 but delta * 1 / 5 = 0.3, so identical draws scored 1/21."""
    rng = np.random.default_rng(4)
    states = np.repeat(['01', '02', '03', '04'], 12)
    counties = np.asarray([f'{s}{i // 2:03d}' for s, i in zip(states, np.tile(np.arange(12), 4))])
    a = np.repeat([1.0, 3.0, 5.0, 7.0], 12)            # constant within state: the within-state permutation is exact
    X = rng.normal(size=(48, 2))
    y = X[:, 0] + rng.normal(0.0, 1.0, 48)
    folds = ws.balanced_county_fold_ids(counties, states, a, 5)
    target = np.zeros(48, dtype=bool)
    for f in range(5):
        target[np.flatnonzero(folds == f)[0]] = True       # one target per outer fold: 5 targets
    moved = np.zeros(48, dtype=bool)
    moved[np.flatnonzero(target)[0]] = True               # 1 mover
    data = ws.WithinStateInputs(ids=np.asarray([f'r{i}' for i in range(48)], dtype=object), a=a, y=y, X=X,
                                counties=counties, states=states, target=target, moved=moved)

    class _UnitSlopeQ:
        def fit(self, F, y_tr):
            return self
        def predict(self, F):
            return np.asarray(F[:, 0], dtype=np.float64)

    q, g = ws.QLearner('A6-Q', lambda _: _UnitSlopeQ(), seed=1), logistic_g('A7-g')
    out = ws.run_within_state(data, delta=1.5, county_locs={}, q_learners=[q], g_learners=[g],
                              combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')], null_learners=([q], [g]), n_null_perms=20)
    assert 1.5 * np.asarray([True, False, False, False, False]).mean() != 0.3        # the old divisor
    assert out['delivered_shift'] == 0.3 and out['null_delivered_shift'] == 0.3
    nd = out['null_distribution']
    assert set(nd['draws']) == {nd['null_observed_per_mmhg']} and nd['null_observed_per_mmhg'] != 0.0
    assert nd['p_two_sided'] == 1.0


def test_centered_shift_balance_is_decided_exactly_at_the_threshold():
    """astra: the exact balance error is 1/5, but float64 gave 0.20000000000000018 and failed the gate."""
    gate = ws.evaluate_ratio_gate([0.875, 0.875, 1.4375], [2, 0.875, 1.4375], [100, 100, 104], [101.25, 100, 104],
                                  platt_slopes=[1.0])
    assert gate['shift_balance_error'] == 0.2 and gate['shift_balance_ratio'] == 1.2
    assert all(gate['checks'].values()) and len(gate['checks']) == 5 and gate['passed']
    worse = ws.evaluate_ratio_gate([0.875, 0.875, 1.4375 + 2 ** -40], [2, 0.875, 1.4375], [100, 100, 104],
                                   [101.25, 100, 104], platt_slopes=[1.0])
    assert worse['shift_balance_error'] > 0.2 and not worse['checks']['centered_shift_balance']


def test_scoring_accepts_zero_ratios_with_a_positive_mean():
    """astra: r_a = [0, 2] is a valid density ratio (mean 1) but (r_a > 0).all() refused it."""
    s = ws.score_within_state_estimate('z', np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([2.0, 2.0]),
                                       np.array([0.0, 2.0]), np.array([0, 1]), np.array(['a', 'b']), {}, 1.0,
                                       moved=np.array([True, False]), delta=2)
    assert s['one_step']['per_mmhg'] == 0.5 and s['hajek_one_step']['per_mmhg'] == 0.5
    for bad in ([-0.5, 2.5], [0.0, 0.0], [0.0, np.inf]):
        with pytest.raises(ValueError, match='density ratio'):
            ws.score_within_state_estimate('z', np.ones(2), np.ones(2), np.ones(2), np.array(bad), np.array([0, 1]),
                                           np.array(['a', 'b']), {}, 1.0)


def test_exactly_proportional_linear_shift_has_exact_beta_and_zero_se():
    """astra: 0.060000000000000005 / 0.6 = 0.10000000000000002 left a one-ulp residual (SE 6.7e-18)."""
    from oxyformer.explore import suite_b as sb
    m = np.arange(10) < 3
    y = np.zeros(10)
    s = ws.score_within_state_estimate('p', y, y, 0.2 * m, np.ones(10), np.arange(10) % 2, np.arange(10).astype(str),
                                       {}, 0.6, moved=m, delta=2)
    assert float(np.mean(0.2 * m)) / 0.6 == 0.10000000000000002                    # the float64 route
    for key in ('one_step', 'hajek_one_step'):
        assert s[key]['per_mmhg'] == 0.1 and s[key]['se_cluster_per_mmhg'] == 0.0 and s[key]['se_iid_per_mmhg'] == 0.0
    ev = sb.evaluate_release_gates([sb.suite_b_record(s, 0.1)] * 1000, scenario='SB2_nonlinear_interact',
                                   se_key='cluster')
    assert ev['verdict'] == 'PASS'
    noisy = ws.score_within_state_estimate('p', y, y, 0.2 * m + 1e-9 * np.arange(10), np.ones(10), np.arange(10) % 2,
                                           np.arange(10).astype(str), {}, 0.6, moved=m, delta=2)
    assert noisy['one_step']['se_cluster_per_mmhg'] > 0                            # not proportional: untouched


def test_state_inference_validates_every_weight_before_dropping_zeros():
    """astra: [1, nan, 1] or [1, -1, 1] silently dropped a state instead of raising."""
    u, states = np.array([1.0, -2.0, 1.0]), np.array(['A', 'B', 'C'])
    for bad in ([1.0, np.nan, 1.0], [1.0, -1.0, 1.0], [1.0, np.inf, 1.0]):
        with pytest.raises(ValueError, match='finite and nonnegative'):
            ws.compute_state_cluster_inference(u, states, weights=np.array(bad))


def test_run_within_state_rejects_colliding_combination_labels():
    """astra: a combination labelled NULL_LABEL (or a duplicate) could overwrite the unpermuted comparator."""
    data = synthetic_inputs(n_states=3, counties_per_state=6, tracts=4)
    q, g = linear_q('A6-Q'), logistic_g('A7-g')
    for combos in ([('x', 'A6-Q', 'A7-g'), ('x', 'A6-Q', 'A7-g')], [(ws.NULL_LABEL, 'A6-Q', 'A7-g')]):
        with pytest.raises(ValueError, match='label'):
            ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q], g_learners=[g], combos=combos,
                                null_learners=([q], [g]))


# ---------------------------------------------------------------------------
# deep review-gate round 3 regressions (astra)
# ---------------------------------------------------------------------------

def test_ratio_gate_decides_nu2_orth_exactly_near_zero():
    """astra: the exact nu2_orth is 2^-55 > 0, but float64 gave 0.0 and failed nu2_orth_positive."""
    r_a, r_d = [.5, 1.5], [np.nextafter(.125, 1.), 2.125]
    ra, rd, q = np.asarray(r_a), np.asarray(r_d), np.full(2, 0.5)
    assert float(q @ (2.0 * (rd - ra) - (ra - 1.0) ** 2)) <= 0.0                  # the float64 route
    for weights in (None, np.array([3.0, 3.0])):
        gate = ws.evaluate_ratio_gate(r_a, r_d, [100., 108.], [102., 110.], platt_slopes=[1., 1.], weights=weights)
        assert gate['nu2_orth'] == 2.0 ** -55 and gate['checks']['nu2_orth_positive']
        assert all(gate['checks'].values()) and len(gate['checks']) == 5 and gate['passed']
    assert ws.riesz_diagnostics(ra, rd)['nu2_orth'] == 2.0 ** -55
    zero = ws.evaluate_ratio_gate(r_a, [.125, 2.125], [100., 108.], [102., 110.], platt_slopes=[1., 1.])
    assert zero['nu2_orth'] == 0.0 and not zero['checks']['nu2_orth_positive'] and not zero['passed']
    below = ws.evaluate_ratio_gate(r_a, [np.nextafter(.125, 0.), 2.125], [100., 108.], [102., 110.],
                                   platt_slopes=[1., 1.])
    assert below['nu2_orth'] == -2.0 ** -56 and not below['checks']['nu2_orth_positive']


def test_flag_strata_use_the_exact_proportionality_recheck():
    """astra: the full sample was exact (0.1, SE 0) but a flag stratum kept 0.09999999999999999 and SE 1.4e-17."""
    ns, k = 20, 1
    n = 2 * ns
    m = np.zeros(n, dtype=bool)
    m[:k] = m[ns:ns + k] = True
    flags = np.where(np.arange(n) < ns, 1, 3)
    y = np.zeros(n)
    assert float(np.mean(0.2 * m[:ns])) / float(np.mean(2.0 * m[:ns])) != 0.1     # the float64 route
    s = ws.score_within_state_estimate('p', y, y, 0.2 * m, np.ones(n), np.arange(n) % 2, np.arange(n).astype(str),
                                       {}, 2 * k / ns, flags, moved=m, delta=2)
    assert s['one_step']['per_mmhg'] == 0.1 and s['one_step']['se_cluster_per_mmhg'] == 0.0
    for key in ('flag_1', 'flag_3'):
        stratum = s['flag_stratified_descriptive'][key]
        assert stratum['per_mmhg'] == 0.1 and stratum['se_cluster_per_mmhg'] == 0.0
        assert stratum['se_sp100_per_mmhg'] == 0.0
    noisy = ws.score_within_state_estimate('p', y, y, 0.2 * m + 1e-9 * np.arange(n), np.ones(n), np.arange(n) % 2,
                                           np.arange(n).astype(str), {}, 2 * k / ns, flags, moved=m, delta=2)
    assert noisy['flag_stratified_descriptive']['flag_1']['se_cluster_per_mmhg'] > 0      # not proportional


# ---------------------------------------------------------------------------
# fresh deep review-gate round 1 regressions (astra, terra)
# ---------------------------------------------------------------------------

def _balance_case(factor):
    p, delta, D = 2.0 ** -16, 2.0 ** -12, 2.0 + 2.0 ** -30
    a = np.array([128.0 + D, 128.0])
    r = np.array([0.9375 + factor * delta / ((1 - p) * D), 0.9375])
    return r, a, a + np.array([delta, 0.0]), np.array([p, 1 - p])


def test_centered_shift_balance_window_scales_with_exposure_over_delivered_shift():
    """astra: A ~ 128 mmHg with a 2^-28 delivered shift; rounding A_bar at 128 moved the true balance error 0.19999999
    to 0.2000002, outside the fixed 1e-7 window, so the gate failed without its exact recheck."""
    from fractions import Fraction
    for factor, passes in ((0.80000001, True), (0.79999999, False)):
        r, a, a_d, w = _balance_case(factor)
        fw, fr, fa, fd = ([Fraction(float(v)) for v in x] for x in (w, r, a, a_d))
        a_mean = sum(wi * ai for wi, ai in zip(fw, fa)) / sum(fw)
        exact = (sum(wi * (ri - 1) * (ai - a_mean) for wi, ri, ai in zip(fw, fr, fa))
                 / sum(wi * (di - ai) for wi, ai, di in zip(fw, fa, fd)))
        assert (abs(exact - 1) <= Fraction(1, 5)) is passes
        gate = ws.evaluate_ratio_gate(r, r + 0.1, a, a_d, weights=w, platt_slopes=[1.0])
        assert gate['checks']['centered_shift_balance'] is passes and gate['passed'] is passes
        assert gate['shift_balance_error'] == float(abs(exact - 1))
    r, a, a_d, w = _balance_case(0.80000001)
    q = ws._normalised_target_weights(w, 2)
    float_error = abs(float(q @ ((r - 1.0) * (a - float(q @ a)))) / float(q @ (a_d - a)) - 1.0)
    assert float_error - 0.2 > 1e-7 * (1 + 0.8)                                  # outside the old fixed window


def test_hajek_augmentation_is_exactly_zero_for_a_constant_ratio():
    """astra: (r / r_bar)(e - c) - e, then + c, left a residue on the treated row: beta^H = 3.3e-16, CI off zero."""
    mu = np.full(6, 70.0)
    m = np.array([False] * 5 + [True])
    c = 10.0 / 6.0
    assert ((10.0 - c) - 10.0) + c != 0.0                                        # the old subtract-then-add
    for ratio in (1.0, 0.1, 3.0):
        h = ws.score_within_state_estimate('test', mu + 10 * m, mu, mu, np.full(6, ratio), np.zeros(6, int),
                                           np.arange(6).astype(str), {}, 2 / 6, moved=m, delta=2.0)['hajek_one_step']
        assert h['psi'] == 0.0 and h['per_mmhg'] == 0.0 and h['ci95_sp100_per_mmhg'] == [0.0, 0.0]
        assert h['se_cluster_per_mmhg'] == 0.0 and h['se_iid_per_mmhg'] == 0.0
    # A non-constant ratio keeps the delta-method term: same estimate and SE as the textbook form.
    rng = np.random.default_rng(7)
    n = 50
    y, mu_a = rng.normal(size=n), rng.normal(size=n)
    mu_d, r_a = mu_a + 0.3, np.exp(rng.normal(0.0, 0.4, n))
    moved = rng.random(n) < 0.5
    s = ws.score_within_state_estimate('h', y, mu_a, mu_d, r_a, np.arange(n) % 2, np.arange(n).astype(str), {},
                                       float(np.mean(2.0 * moved)), moved=moved, delta=2.0)['hajek_one_step']
    e, rb_ = y - mu_a, float(np.mean(r_a))
    cc = float(np.mean(r_a * e)) / rb_
    psi = float(np.mean(mu_d - mu_a)) + cc - float(np.mean(e))
    phi = (mu_d - mu_a) + (r_a / rb_) * (e - cc) - e + cc                       # the old row score
    shift = 2.0 * moved
    resid = phi - (psi / float(np.mean(shift))) * shift
    u = (resid - float(np.mean(resid))) / float(np.mean(shift))
    reference = ws.compute_conley_inference(u, np.arange(n).astype(str), {})
    assert s['psi'] == pytest.approx(psi, rel=1e-12)
    assert s['se_cluster_per_mmhg'] == pytest.approx(reference['se_cluster'], rel=1e-10)


def test_target_weights_are_normalised_by_their_maximum_first():
    """terra / astra: w / w.sum() overflowed for weights near 1e308 (sum -> inf, every q -> 0)."""
    r_a, r_d = np.array([0.8, 1.4]), np.array([1.4, 1.4])
    ref = ws.evaluate_ratio_gate(r_a, r_d, [100., 110.], [103., 110.], platt_slopes=[1.0])
    for big in (np.array([1e308, 1e308]), np.ldexp(np.ones(2), 1023)):
        np.testing.assert_array_equal(ws._normalised_target_weights(big, 2), [0.5, 0.5])
        gate = ws.evaluate_ratio_gate(r_a, r_d, [100., 110.], [103., 110.], platt_slopes=[1.0], weights=big)
        assert gate['passed'] == ref['passed'] and gate['nu2_orth'] == ref['nu2_orth']
        assert gate['shift_balance_error'] == ref['shift_balance_error'] and gate['mass_error'] == ref['mass_error']


# ---------------------------------------------------------------------------
# round 2 real-bug regressions
# ---------------------------------------------------------------------------

def test_run_within_state_accepts_zero_one_indicators():
    """A 0/1 float target could not index (IndexError); a 0/1 int one indexed rows 0 and 1 ('no movers')."""
    base = synthetic_inputs(n_states=3, counties_per_state=6, tracts=4, seed=1)
    q, g = linear_q('A6-Q'), logistic_g('A7-g')

    def run(target, moved):
        data = ws.WithinStateInputs(ids=base.ids, a=base.a, y=base.y, X=base.X, counties=base.counties,
                                    states=base.states, target=target, moved=moved)
        out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q], g_learners=[g],
                                  combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')])
        return out['n_targets'], out['n_movers'], out['results'][ws.PRIMARY_LABEL]['one_step']['per_mmhg']

    reference = run(np.asarray(base.target, bool), np.asarray(base.moved, bool))
    for kind in (float, int):
        assert run(np.asarray(base.target, kind), np.asarray(base.moved, kind)) == reference
    with pytest.raises(ValueError, match='0/1 indicator'):
        run(np.where(base.target, 0.5, 0.0), base.moved)


def test_null_comparator_reuse_requires_the_same_learner_objects():
    """An equal-by-value twin (same name, factory and seed) is not the same estimator object: refit, never reuse."""
    from dataclasses import replace
    data = synthetic_inputs(n_states=3, counties_per_state=6, tracts=4)
    q, g = linear_q('A6-Q'), logistic_g('A7-g')
    q_twin, g_twin = replace(q), replace(g)
    assert q_twin == q and q_twin is not q and g_twin == g and g_twin is not g
    combos = [(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')]
    twin = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q], g_learners=[g], combos=combos,
                               null_learners=([q_twin], [g_twin]))
    assert twin['null_distribution']['observed_label'] == 'null_learners_on_unpermuted_data'
    same = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q], g_learners=[g], combos=combos,
                               null_learners=([q], [g]))
    assert same['null_distribution']['observed_label'] == f'combo:{ws.PRIMARY_LABEL}'


def test_hajek_constant_residual_gives_exact_zero_augmentation():
    """Constant residual 0.1 with ratios [0.5, 1, 1.5]: mean(r e) / mean(r) = 0.10000000000000002 left e - c != 0."""
    m = np.array([True, False, False])
    mu, r = np.zeros(3), np.array([0.5, 1.0, 1.5])
    assert float(np.mean(r * 0.1)) / float(np.mean(r)) != 0.1                     # the old c
    h = ws.score_within_state_estimate('h', mu + 0.1, mu, mu + 0.08 * m, r, np.arange(3) % 2,
                                       np.arange(3).astype(str), {}, float(np.mean(2.0 * m)), moved=m,
                                       delta=2.0)['hajek_one_step']
    assert h['per_mmhg'] == 0.04 and h['se_cluster_per_mmhg'] == 0.0 and h['ci95_sp100_per_mmhg'] == [0.04, 0.04]
    psi, u = an.hajek_influence(mu + 0.1, mu, mu + 0.08 * m, r, np.ones(3))           # anchors: same row score
    w, plugin = an._normalised(np.ones(3), 3), np.array([0.08, 0.0, 0.0])            # phi^H is exactly the plug-in
    assert psi == float(np.sum(w * plugin))
    np.testing.assert_array_equal(u, w * (plugin - psi))


# ---------------------------------------------------------------------------
# round 3 (astra) improvements
# ---------------------------------------------------------------------------

def test_scorer_uses_the_exact_row_shift_mean_not_the_callers_rounded_figure():
    """A 9-decimal delivered_shift 0.333333333 passed validation and became s_bar; the row shifts define it now."""
    m, y = np.arange(9) < 3, np.zeros(9)
    common = (np.ones(9), np.arange(9) % 2, np.arange(9).astype(str), {})
    exact = ws.score_within_state_estimate('p', y, y, 0.1 * m, *common, 0.333333333, moved=m, delta=1.0)
    assert exact['delivered_shift_mmhg'] == 1 / 3 and exact['one_step']['per_mmhg'] == 0.1
    assert exact['one_step']['se_cluster_per_mmhg'] == 0.0
    noisy = 0.1 * m + 1e-3 * np.arange(9)
    rounded = ws.score_within_state_estimate('p', y, y, noisy, *common, 0.333333333, moved=m, delta=1.0)
    precise = ws.score_within_state_estimate('p', y, y, noisy, *common, 1 / 3, moved=m, delta=1.0)
    assert rounded['one_step'] == precise['one_step'] and rounded['hajek_one_step'] == precise['hajek_one_step']
    with pytest.raises(ValueError, match='delivered shift differs'):
        ws.score_within_state_estimate('p', y, y, noisy, *common, 0.3334, moved=m, delta=1.0)


def test_permutation_draws_rebuild_the_exposure_balanced_folds():
    """The folds sort counties by mean exposure; each null draw now builds them from its own exposures."""
    data = synthetic_inputs(n_states=3, counties_per_state=8, tracts=4, seed=5)
    q, g = linear_q('A6-Q'), logistic_g('A7-g')
    out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q], g_learners=[g],
                              combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')], null_learners=([q], [g]))
    a_null, _ = ws.permute_within_state(data.a, data.moved, data.states, ws.NULL_SEED)
    target = np.asarray(data.target, bool)
    expected = ws.balanced_county_fold_ids(data.counties, data.states, a_null, 5)[target]
    np.testing.assert_array_equal(out['null'].fold_ids, expected)
    assert not np.array_equal(out['fits'].fold_ids, expected)                    # the observed folds differ


def test_null_label_is_reserved_only_when_the_null_runs():
    data = synthetic_inputs(n_states=3, counties_per_state=6, tracts=4)
    q, g = linear_q('A6-Q'), logistic_g('A7-g')
    combos = [(ws.NULL_LABEL, 'A6-Q', 'A7-g')]
    out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q], g_learners=[g], combos=combos)
    assert ws.NULL_LABEL in out['results'] and out['null'] is None
    with pytest.raises(ValueError, match='label'):
        ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q], g_learners=[g], combos=combos,
                            null_learners=([q], [g]))


# ---------------------------------------------------------------------------
# finish-line round (sol)
# ---------------------------------------------------------------------------

def _tail_county_inputs(seed=0):
    """2 states x 4 counties; one non-target tail county per state: 6 target counties, n_splits = 2."""
    base = synthetic_inputs(seed=seed, n_states=2, counties_per_state=4, tracts=3)
    target = np.asarray([c not in {'01003', '02003'} for c in base.counties])
    return ws.WithinStateInputs(ids=base.ids, a=base.a, y=base.y, X=np.nan_to_num(base.X), counties=base.counties,
                                states=base.states, target=target, moved=base.moved & target)


def test_null_draw_folds_never_starve_the_inner_folds_of_target_counties():
    """sol: the draw's exposure-balanced folds put both tail counties in one fold (2 vs 4 training target counties),
    so inner_splits = 3 aborted a run whose observed folds (3 vs 3) were valid."""
    data = _tail_county_inputs()
    target = np.asarray(data.target, bool)
    observed = ws.make_balanced_county_folds(data.counties, data.states, data.a, 2)
    a_null, _ = ws.permute_within_state(data.a, data.moved, data.states, 0)
    rebuilt = ws.make_balanced_county_folds(data.counties, data.states, a_null, 2)
    assert ws.min_training_target_counties(observed, data.counties, target) == 3
    assert ws.min_training_target_counties(rebuilt, data.counties, target) == 2           # the starved draw
    splits, scheme = ws.null_draw_folds(data.counties, data.states, a_null, 2, target, 3, observed)
    assert scheme == 'target_balanced' and ws.min_training_target_counties(splits, data.counties, target) == 3
    q, g = linear_q('A6-Q'), logistic_g('A7-g')
    out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q], g_learners=[g], n_splits=2,
                              combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')], null_learners=([q], [g]), null_seed=0)
    assert out['null_fold_schemes'] == ['target_balanced'] and np.isfinite(out['null_distribution']['draws']).all()
    expected = ws.balanced_county_fold_ids(data.counties, data.states, a_null, 2, target=target)[target]
    np.testing.assert_array_equal(out['null'].fold_ids, expected)
    # Target-balanced folds hold floor / ceil of T / n_splits target counties each.
    ids = ws.balanced_county_fold_ids(data.counties, data.states, a_null, 2, target=target)
    per_fold = [len(np.unique(data.counties[(ids == f) & target])) for f in range(2)]
    assert sorted(per_fold) == [3, 3]


def test_flag_stratum_shift_is_the_exact_row_shift_mean():
    """sol: the stratum used shift_per_row[m].mean() while the full sample uses the exact mean rounded once."""
    n, k = 40, np.arange(40) % 20 < 3                       # 3 movers in each 20-row flag stratum
    flags = np.where(np.arange(n) < 20, 1, 3)
    y = np.zeros(n)
    s = ws.score_within_state_estimate('p', y, y, 0.1 * k, np.ones(n), np.arange(n) % 2, np.arange(n).astype(str),
                                       {}, ws.exact_delivered_shift(0.1, 6, 40), flags, moved=k, delta=0.1)
    exact = ws.exact_delivered_shift(0.1, 3, 20)                                       # 0.015000000000000001
    assert float(np.mean(np.where(k[:20], 0.1, 0.0))) != exact                       # the old stratum mean
    for key in ('flag_1', 'flag_3'):
        assert s['flag_stratified_descriptive'][key]['delivered_shift_mmhg'] == exact


def test_unpermuted_null_refit_uses_the_draws_fold_recipe():
    """terra / sol: the null comparator refit reused the primary folds, which can starve a null g that needs more
    inner folds than the primary g; it now builds its folds exactly as the draws do."""
    from dataclasses import replace
    data = next(d for d in (_tail_county_inputs(s) for s in range(40))
                if ws.min_training_target_counties(ws.make_balanced_county_folds(d.counties, d.states, d.a, 2),
                                                   d.counties, d.target) == 2)
    q = linear_q('A6-Q')
    g2 = replace(logistic_g('A7-g'), inner_splits=2)                # the primary g: 2 inner folds suffice
    g3 = replace(logistic_g('A7-g'), inner_splits=3)                # the null g: 3 inner folds
    target = np.asarray(data.target, bool)
    observed = ws.make_balanced_county_folds(data.counties, data.states, data.a, 2)
    splits_0, scheme = ws.null_draw_folds(data.counties, data.states, data.a, 2, target, 3, observed,
                                          ids=data.ids, g_learners=[g3])
    assert scheme == 'target_balanced' and ws.min_training_target_counties(splits_0, data.counties, target) == 3
    out = ws.run_within_state(data, delta=2.0, county_locs={}, q_learners=[q], g_learners=[g2], n_splits=2,
                              combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')], null_learners=([q], [g3]))
    nd = out['null_distribution']
    assert nd['observed_label'] == 'null_learners_on_unpermuted_data' and np.isfinite(nd['null_observed_per_mmhg'])


def test_null_draw_folds_check_the_capped_training_counties():
    """sol: with original_cap, the g fit keeps a hash-capped subset of each fold's training targets, which can span
    fewer counties than inner_splits even when the uncapped fold had enough."""
    from dataclasses import replace
    base = synthetic_inputs(seed=1, n_states=2, counties_per_state=6, tracts=2)
    target = np.asarray(base.target, bool)
    observed = ws.make_balanced_county_folds(base.counties, base.states, base.a, 2)

    def capped_ok(splits, g):
        return all(len(np.unique(base.counties[tr[target[tr]]][ws.deterministic_subsample_idx(
            base.ids[tr[target[tr]]], cap=3, salt=f'{g.salt}-{g.seed + 10 * fold}')])) >= 3
            for fold, (tr, _) in enumerate(splits))

    target_folds = ws.make_balanced_county_folds(base.counties, base.states, base.a, 2, target=target)
    g = next(g for g in (replace(logistic_g('A7-g', seed=s), original_cap=3) for s in range(200))
             if not capped_ok(observed, g) and capped_ok(target_folds, g))
    assert ws.min_training_target_counties(observed, base.counties, target) >= 3          # fine before the cap
    assert ws.null_draw_folds(base.counties, base.states, base.a, 2, target, 3, observed)[1] == 'exposure_balanced'
    splits, scheme = ws.null_draw_folds(base.counties, base.states, base.a, 2, target, 3, observed,
                                        ids=base.ids, g_learners=[g])
    assert scheme == 'target_balanced' and capped_ok(splits, g)
