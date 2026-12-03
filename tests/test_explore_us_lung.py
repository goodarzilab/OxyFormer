"""Offline tests of the exploratory US county lung module: CPU only, synthetic data, no tabicl."""
import io
import json
import tarfile

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from oxyformer.explore import us_lung as ul
from oxyformer.explore import within_state as ws


def atlas_rows():
    """County 01001: two distributed tracts; plus centroid duplicates, an incomplete, a zero-pop and a NaN row."""
    rows = [
        ('01001', 't1', 'distributed', 'complete', 100.0, 2.0),
        ('01001', 't2', 'distributed', 'complete', 300.0, 6.0),
        ('01001', 't1', 'centroid', 'complete', 100.0, 50.0),     # same tract, other scenario: must not count
        ('01001', 't2', 'centroid', 'complete', 300.0, 50.0),
        ('01001', 't3', 'distributed', 'failed', 900.0, 50.0),
        ('01001', 't4', 'distributed', 'complete', 0.0, 50.0),
        ('01001', 't5', 'distributed', 'complete', 40.0, np.nan),
        (2003, 't6', 'distributed', 'complete', 10.0, 1.5),        # integer county id is zero-filled
    ]
    return pd.DataFrame(rows, columns=list(ul.ATLAS_COLUMNS))


def test_atlas_aggregation_uses_distributed_complete_rows_population_weighted():
    out = ul.aggregate_atlas_county_exposure(atlas_rows()).set_index('county_id')
    assert sorted(out.index) == ['01001', '02003']
    assert out.loc['01001', 'n_tracts'] == 2 and out.loc['01001', 'pop_atlas'] == 400.0
    assert out.loc['01001', ul.EXPOSURE_COL] == pytest.approx((100 * 2.0 + 300 * 6.0) / 400.0)   # 5.0, not 4.0
    assert out.loc['02003', ul.EXPOSURE_COL] == pytest.approx(1.5)


def test_atlas_refuses_double_counted_tracts_missing_columns_and_empty_frames():
    dup = pd.concat([atlas_rows(), atlas_rows().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match='more than once'):
        ul.aggregate_atlas_county_exposure(dup)
    with pytest.raises(ValueError, match='missing columns'):
        ul.aggregate_atlas_county_exposure(atlas_rows().drop(columns='scenario'))
    with pytest.raises(ValueError, match='no distributed'):
        ul.aggregate_atlas_county_exposure(atlas_rows().assign(scenario='centroid'))


def test_forbidden_covariates_and_outcome_leakage_are_refused():
    for col in sorted(ul.FORBIDDEN_COVARIATES):
        with pytest.raises(ValueError, match='forbidden'):
            ul.validate_us_lung_spec('lung', ['smoking', col] if col != 'lung' else ['smoking', 'mortality'])
    with pytest.raises(ValueError, match='listed as a covariate'):
        ul.validate_us_lung_spec('radon_outcome', ['radon_outcome', 'smoking'])
    with pytest.raises(ValueError, match='duplicate'):
        ul.validate_us_lung_spec('lung', ['smoking', 'smoking'])
    assert not set(ul.PRIMARY_COVS + ul.SMOKING_SEX + ul.LIFESTYLE_SENS) & ul.FORBIDDEN_COVARIATES
    assert {'sunlight', 'uvb'}.isdisjoint(ul.ENV_NO_UV) and len(ul.US_LUNG_SPECS) == 16
    assert len({s.name for s in ul.US_LUNG_SPECS}) == 16
    for spec in ul.US_LUNG_SPECS:
        ul.validate_us_lung_spec(spec.outcome, spec.covariates)


def test_pair_elevcan_with_atlas_zero_fills_fips_and_inner_joins():
    ev = pd.DataFrame({'fips': [1001, 2003, 4005], 'lung': [60.0, 70.0, 80.0]})
    paired = ul.pair_elevcan_with_atlas(ev, atlas_rows())
    assert paired['county_fips'].tolist() == ['01001', '02003'] and paired['state_fips'].tolist() == ['01', '02']
    assert paired[ul.EXPOSURE_COL].tolist() == pytest.approx([5.0, 1.5])
    with pytest.raises(ValueError, match='repeats a county'):
        ul.pair_elevcan_with_atlas(pd.concat([ev, ev.iloc[[0]]]), atlas_rows())


def test_load_elevcan_table_reads_nested_payload(tmp_path):
    def add(tar, name, data):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    inner = io.BytesIO()
    with tarfile.open(fileobj=inner, mode='w:gz') as tar:
        add(tar, 'elevcan-1/county-data-extras.txt', b'fips\tlung\n1001\t60.5\n')
    payload = tmp_path / 'payload.tar'
    with tarfile.open(payload, 'w') as tar:
        add(tar, 'us/elevcan_source.tar.gz', inner.getvalue())
    table = ul.load_elevcan_table(payload)
    assert table.to_dict('list') == {'fips': [1001], 'lung': [60.5]}


def synthetic_paired(seed=5, n_states=4, n_counties=30):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_states):
        for c in range(n_counties):
            a = 2.0 * s + rng.normal(0.0, 1.5)
            smoking, radon = rng.normal(), rng.normal()
            rows.append(dict(fips=(s + 1) * 1000 + c + 1, smoking=smoking, radon=radon,
                             lung=60.0 + 5.0 * s + 0.4 * a + 3.0 * smoking + rng.normal(0.0, 1.0)))
    ev = pd.DataFrame(rows)
    atlas = pd.DataFrame([(f'{f:05d}', f't{f}', 'distributed', 'complete', 1000.0,
                           2.0 * (f // 1000 - 1) + rng.normal(0.0, 1.5)) for f in ev['fips']],
                         columns=list(ul.ATLAS_COLUMNS))
    return ul.pair_elevcan_with_atlas(ev, atlas)


def learners():
    q = [ws.QLearner('A6-Q', lambda s: LinearRegression(), seed=0)]
    g = [ws.GLearner('A7-g', lambda s: LogisticRegression(max_iter=500), seed=0)]
    return q, g


def test_run_us_lung_spec_end_to_end_with_sklearn_learners():
    df = synthetic_paired()
    q, g = learners()
    spec = ul.UsLungSpec('lung_synthetic', 'lung', ('smoking', 'radon'), delta=1.0, caliper=3.0, run_null=True)
    run = ul.run_us_lung_spec(df, spec, county_locs={}, q_learners=q, g_learners=g, null_learners=(q, g),
                              combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')], n_splits=3)
    assert run['note'] == ul.EXPLORATORY_NOTE and run['certifies_release_criteria'] is False
    assert run['n_matched'] == 120 and 0 < run['n_movers'] <= run['n_targets'] and run['n_states'] == 4
    assert set(run['results']) == {ws.PRIMARY_LABEL, ws.NULL_LABEL}
    assert run['n_movers_unaligned'] >= run['n_movers'] and run['inference_tier'] in ws.INFERENCE_TIERS
    assert set(run['ratio_gates']) == {'A7-g'} and run['null_distribution']['n_perms'] == 1
    primary = run['results'][ws.PRIMARY_LABEL]['one_step']
    assert primary['state_inference']['n_states'] == 4 and primary['se_state_cr1_per_mmhg'] > 0
    assert primary['se_state_cr1_per_mmhg'] >= max(primary['se_cluster_per_mmhg'], primary['se_sp100_per_mmhg'])
    assert json.loads(json.dumps(run))['spec']['covariates'] == ['smoking', 'radon']
    md = ul.format_us_lung_markdown([run])
    assert ul.EXPLORATORY_NOTE in md and '`lung_synthetic`' in md

    national = ul.run_us_lung_spec(df, spec._replace(within_state=False, run_null=False), county_locs={},
                                   q_learners=q, g_learners=g, combos=[(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')],
                                   n_splits=3)
    one = national['results'][ws.PRIMARY_LABEL]['one_step']
    assert national['n_strata'] == 1 and national['n_states'] > 1
    assert one['state_inference']['n_states'] == national['n_states']
    assert one['se_state_cr1_per_mmhg'] is not None and np.isfinite(one['se_state_cr1_per_mmhg'])
    assert ul.EXPLORATORY_NOTE in ul.format_us_lung_markdown([national])


def test_run_us_lung_spec_refuses_forbidden_covariates_before_fitting():
    q, g = learners()
    with pytest.raises(ValueError, match='forbidden'):
        ul.run_us_lung_spec(synthetic_paired(), ul.UsLungSpec('bad', 'lung', ('smoking', 'melanoma')),
                            county_locs={}, q_learners=q, g_learners=g)
    with pytest.raises(ValueError, match='missing columns'):
        ul.run_us_lung_spec(synthetic_paired(), ul.UsLungSpec('bad', 'lung', ('smoking', 'uvb')),
                            county_locs={}, q_learners=q, g_learners=g)


def test_pair_elevcan_with_atlas_matches_float_county_ids():
    """Review counterexample: float-typed atlas county_id 1001.0 matches elevcan fips 1001 as 01001."""
    elevcan = pd.DataFrame({'fips': [1001]})
    atlas = pd.DataFrame([{'county_id': 1001.0, 'tract_id': 't1', 'scenario': 'distributed',
                           'status': 'complete', 'covered_population': 100, 'oxygen_deficit_mmhg': 2.0}])
    paired = ul.pair_elevcan_with_atlas(elevcan, atlas)
    assert len(paired) == 1
    assert paired.loc[0, 'county_fips'] == '01001'
    assert paired.loc[0, ul.EXPOSURE_COL] == pytest.approx(2.0)


def test_aggregate_atlas_excludes_nonfinite_population_weights():
    """Review counterexample: inf covered_population must not poison county exposure to NaN."""
    atlas = pd.DataFrame([
        {'county_id': '01001', 'tract_id': 't1', 'scenario': 'distributed', 'status': 'complete',
         'covered_population': 100.0, 'oxygen_deficit_mmhg': 2.0},
        {'county_id': '01001', 'tract_id': 't2', 'scenario': 'distributed', 'status': 'complete',
         'covered_population': float('inf'), 'oxygen_deficit_mmhg': 3.0},
    ])
    agg = ul.aggregate_atlas_county_exposure(atlas)
    assert len(agg) == 1 and agg.loc[0, ul.EXPOSURE_COL] == pytest.approx(2.0)


def test_aggregate_atlas_catches_duplicate_tract_with_different_zero_padding():
    """Review counterexamples: 1001020100, '01001020100', '1001020100.0', '+1001020100.0', '1.0010201e9'."""
    for dup in ('01001020100', '1001020100.0', 1001020100.0, '+1001020100.0', '1.0010201e9'):
        atlas = pd.DataFrame([
            {'county_id': '01001', 'tract_id': 1001020100, 'scenario': 'distributed', 'status': 'complete',
             'covered_population': 100, 'oxygen_deficit_mmhg': 2.0},
            {'county_id': '01001', 'tract_id': dup, 'scenario': 'distributed', 'status': 'complete',
             'covered_population': 300, 'oxygen_deficit_mmhg': 6.0},
        ])
        with pytest.raises(ValueError, match='more than once'):
            ul.aggregate_atlas_county_exposure(atlas)
    too_long = pd.DataFrame([
        {'county_id': '01001', 'tract_id': '01001020100', 'scenario': 'distributed', 'status': 'complete',
         'covered_population': 100, 'oxygen_deficit_mmhg': 2.0},
        {'county_id': '01001', 'tract_id': '100102010000', 'scenario': 'distributed', 'status': 'complete',
         'covered_population': 100, 'oxygen_deficit_mmhg': 100.0},
    ])
    with pytest.raises(ValueError, match='exceeds 11-digit'):
        ul.aggregate_atlas_county_exposure(too_long)
    cross_county = pd.DataFrame([
        {'county_id': '01001', 'tract_id': '01001020100', 'scenario': 'distributed', 'status': 'complete',
         'covered_population': 100, 'oxygen_deficit_mmhg': 2.0},
        {'county_id': '01003', 'tract_id': '01001020100', 'scenario': 'distributed', 'status': 'complete',
         'covered_population': 300, 'oxygen_deficit_mmhg': 6.0},
    ])
    with pytest.raises(ValueError, match='more than once'):
        ul.aggregate_atlas_county_exposure(cross_county)
    bad_prefix = pd.DataFrame([
        {'county_id': '01003', 'tract_id': '01001020100', 'scenario': 'distributed', 'status': 'complete',
         'covered_population': 100, 'oxygen_deficit_mmhg': 2.0},
    ])
    with pytest.raises(ValueError, match='disagrees with its county_id'):
        ul.aggregate_atlas_county_exposure(bad_prefix)


def test_elevcan_citation_is_peerj_3_e705():
    assert 'PeerJ 3:e705' in ul.__doc__ and '2:e705' not in ul.__doc__
