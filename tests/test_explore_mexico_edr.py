"""Offline tests of the exploratory Mexico EDR module: CPU only, synthetic data, no tabicl."""
import io
import json
import math
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from oxyformer.explore import anchors as an
from oxyformer.explore import mexico_edr as mx
from oxyformer.explore import within_state as ws

W = mx.WHO_2000_2025_WEIGHTS


# ---------------------------------------------------------------------------
# Coding helpers
# ---------------------------------------------------------------------------

def test_parse_inegi_dms_signs_and_strict_ranges():
    assert mx.parse_inegi_dms('19°25\'57.5" N') == pytest.approx(19 + 25 / 60 + 57.5 / 3600)
    assert mx.parse_inegi_dms('99°07\'59.4" W') == pytest.approx(-(99 + 7 / 60 + 59.4 / 3600))
    assert mx.parse_inegi_dms('102°19\'45.852" W') == pytest.approx(-102.329403333)
    assert mx.parse_inegi_dms('0°30\'00" S') == pytest.approx(-0.5)
    assert np.isnan(mx.parse_inegi_dms(None)) and np.isnan(mx.parse_inegi_dms(np.nan))
    # Review regression (terra): pd.NA / NaT are missing, not str()-ed into a malformed-coordinate error.
    assert math.isnan(mx.parse_inegi_dms(pd.NA)) and math.isnan(mx.parse_inegi_dms(pd.NaT))
    assert math.isnan(mx.parse_inegi_dms(np.float32('nan')))
    assert [math.isnan(mx.parse_inegi_dms(v)) for v in pd.Series(['19°25\'57.5" N', None], dtype='string')] == [
        False, True]
    assert np.isnan(mx.parse_inegi_dms('  '))
    for bad in ('91°00\'00" N', '180°00\'01" W', '19°60\'00" N', '19°25\'60" N', '19.43', '19°25\'57.5"',
                'abc', '19°25\'57.5" Q'):
        with pytest.raises(ValueError):
            mx.parse_inegi_dms(bad)
    assert mx.parse_inegi_dms('90°00\'00" S') == -90.0 and mx.parse_inegi_dms('180°00\'00" E') == 180.0


def test_map_edr_age_bin_hours_days_months_years_and_unknown():
    codes = [1001, 1098, 2001, 2098, 3001, 3098, 4001, 4004, 4005, 4067, 4084, 4085, 4110, 4125, 4126, 4998,
             1099, 9999, 'abc', None, '4023\t', '4000']
    expect = [0, 0, 0, 0, 0, 0, 0, 0, 1, 13, 16, 17, 17, 17, -1, -1, -1, -1, -1, -1, 4, -1]
    assert mx.map_edr_age_bin(pd.Series(codes, dtype=object)).tolist() == expect


def test_classify_cie10_causes_ranges_and_sex_gating():
    rows = [  # (cause, sex, expected positive masks besides all_cause)
        ('I219', 1, {'ihd', 'all_cause_male'}), ('i25', 2, {'ihd', 'all_cause_female'}),
        ('I26X', 1, {'all_cause_male'}),
        ('I600', 2, {'stroke', 'all_cause_female'}), ('I69', 9, {'stroke'}), ('I70', 9, set()),
        ('C33', 1, {'lung_cancer', 'all_cause_male'}), ('C349', 9, {'lung_cancer'}), ('C32', 9, set()),
        ('J40', 9, {'copd', 'clrd'}), ('J449', 9, {'copd', 'clrd'}), ('J45', 9, {'clrd'}), ('J47', 9, {'clrd'}),
        ('J48', 9, set()), ('R00', 9, {'r00_r99'}), ('R99X', 9, {'r00_r99'}), ('S00', 9, set()),
        ('E10', 9, {'diabetes'}), ('E149', 9, {'diabetes'}), ('E15', 9, set()),
        ('C509', 2, {'breast_cancer_f', 'all_cause_female'}), ('C509', 1, {'all_cause_male'}), ('C50', 9, set()),
        ('C61X', 1, {'prostate_cancer_m', 'all_cause_male'}), ('C61', 2, {'all_cause_female'}),
        ('C18', 9, {'colorectal_cancer'}), ('C219', 9, {'colorectal_cancer'}), ('C22', 9, set()),
        ('V00', 9, {'external_accidents'}), ('V010', 9, {'external_accidents'}), ('W99', 9, {'external_accidents'}),
        ('X00', 9, {'external_accidents'}), ('X599', 9, {'external_accidents'}),
        ('X600', 9, set()), ('X840', 9, set()), ('X850', 9, set()), ('Y09', 9, set()), ('U07', 9, set()),
        (None, 9, set()), ('', 1, {'all_cause_male'}), ('9ZZ', 9, set()),
    ]
    masks = mx.classify_cie10_causes([r[0] for r in rows], [r[1] for r in rows])
    assert tuple(masks) == mx.CAUSES and masks['all_cause'].all()
    for i, (code, sex, expected) in enumerate(rows):
        got = {c for c, m in masks.items() if m[i] and c != 'all_cause'}
        assert got == expected, (code, sex, got)
    with pytest.raises(ValueError, match='misaligned'):
        mx.classify_cie10_causes(['I21', 'I22'], [1])


# ---------------------------------------------------------------------------
# Age standardization
# ---------------------------------------------------------------------------

def test_who_weights_are_the_normalized_2000_2025_standard():
    assert len(W) == len(mx.AGE_BINS) == 18 and W.sum() == pytest.approx(1.0, abs=1e-15)
    assert mx.AGE_BINS[0] == 'P_0A4' and mx.AGE_BINS[-1] == 'P_85YMAS'
    assert W[0] == pytest.approx(8860 / 100035) and W[-1] == pytest.approx(635 / 100035)
    assert (np.diff(W) < 0).all()


def test_compute_direct_who_asmr_exact_and_min_weight_coverage():
    pop = np.full(18, 1000.0)
    counts = np.zeros(18)
    counts[13] = 10.0
    assert mx.compute_direct_who_asmr(counts, pop, years=5) == pytest.approx(1e5 * W[13] * 10 / 5000)
    # Constant age-specific rate -> ASMR equals that rate whatever the weights.
    assert mx.compute_direct_who_asmr(pop * 0.002 * 5, pop, years=5) == pytest.approx(200.0)
    # Zero-population 85+ bin without deaths: its weight (0.6%) drops out and the rest is renormalized.
    pop85 = pop.copy()
    pop85[17] = 0.0
    c = np.full(18, 5.0)
    c[17] = 0.0
    expect = 1e5 * (W[:17] * 5.0 / 5000).sum() / W[:17].sum()
    assert mx.compute_direct_who_asmr(c, pop85, years=5) == pytest.approx(expect)
    assert mx.compute_direct_who_asmr(c, np.where(pop85 > 0, pop85, np.nan), years=5) == pytest.approx(expect)
    # Below the coverage threshold -> NaN; exact threshold behaviour on a 2-D batch.
    sparse = pop.copy()
    sparse[:3] = 0.0                                 # drop ~26% of the standard weight
    cs = c.copy()
    cs[:3] = 0.0                                     # no deaths there, so only coverage decides
    out = mx.compute_direct_who_asmr(np.stack([c, c, cs]), np.stack([pop, pop85, sparse]), years=5)
    assert out.shape == (3,) and np.isfinite(out[:2]).all() and np.isnan(out[2])
    cov = W[3:].sum()
    assert np.isfinite(mx.compute_direct_who_asmr(cs, sparse, years=5, min_weight_coverage=cov))
    assert np.isnan(mx.compute_direct_who_asmr(cs, sparse, years=5, min_weight_coverage=cov + 1e-6))
    assert np.isnan(mx.compute_direct_who_asmr(np.zeros(18), np.zeros(18), years=5))
    assert np.isnan(mx.compute_direct_who_asmr(c, pop * np.nan, years=5))     # all missing: zero coverage
    for bad in (dict(counts=-c, populations=pop), dict(counts=c[:17], populations=pop[:17]),
                dict(counts=c, populations=-pop), dict(counts=c, populations=pop * np.inf),
                dict(counts=c * np.nan, populations=pop)):
        with pytest.raises(ValueError):
            mx.compute_direct_who_asmr(bad['counts'], bad['populations'], years=5)
    with pytest.raises(ValueError):
        mx.compute_direct_who_asmr(c, pop, years=0)


def test_compute_direct_who_asmr_never_discards_deaths_in_unpopulated_bins():
    """Review regression (terra): deaths in a zero/missing-denominator bin give NaN, never a dropped bin."""
    populations, counts = [1000.0] * 17 + [0.0], [0.0] * 17 + [10.0]
    assert np.isnan(mx.compute_direct_who_asmr(counts, populations, years=5))
    assert np.isnan(mx.compute_direct_who_asmr(counts, [1000.0] * 17 + [np.nan], years=5))
    # Coverage alone (99.4%) would pass; the orphaned deaths still force NaN, and only in that row.
    ok = [5.0] * 17 + [0.0]
    out = mx.compute_direct_who_asmr([counts, ok, [5.0] * 18], [populations, populations, [1000.0] * 18], years=5)
    assert np.isnan(out[0]) and np.isfinite(out[1:]).all()


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------

def test_forbidden_covariates_and_spec_registry():
    for col in ('PCON_DISC', 'PCON_LIMI', 'PCLIM_PMEN', 'PSIND_LIM', 'asmr_all_cause', 'asmr1819_ihd',
                'deaths_ihd', 'age_cov', 'PCDISC_MOT'):
        with pytest.raises(ValueError, match='forbidden'):
            mx.validate_mexico_spec('asmr_ihd', ['mean_schooling', col])
    with pytest.raises(ValueError, match='listed as a covariate'):
        mx.validate_mexico_spec('mean_schooling', ['mean_schooling'])
    with pytest.raises(ValueError, match='duplicate'):
        mx.validate_mexico_spec('asmr_ihd', ['log_pop', 'log_pop'])
    # Review regression (terra): every check is case- and whitespace-insensitive.
    with pytest.raises(ValueError, match='forbidden'):
        mx.validate_mexico_spec('asmr_ihd', ['pcon_disc'])
    for col in ('Pcon_Limi', ' PCLIM_pmen ', 'ASMR_ALL_CAUSE', 'Deaths_IHD', 'pcdisc_mot', 'AGE_COV', 'psind_lim'):
        with pytest.raises(ValueError, match='forbidden'):
            mx.validate_mexico_spec('asmr_ihd', ['mean_schooling', col])
    with pytest.raises(ValueError, match='listed as a covariate'):
        mx.validate_mexico_spec('Mean_Schooling', ['mean_schooling '])
    with pytest.raises(ValueError, match='duplicate'):
        mx.validate_mexico_spec('asmr_ihd', ['log_pop', 'LOG_POP'])
    assert len(mx.PRIMARY_COVS) == 24 == len(set(mx.PRIMARY_COVS))
    mx.validate_mexico_spec('asmr_all_cause', mx.PRIMARY_COVS)
    assert len(mx.MEXICO_SPECS) == 29 == len({s.name for s in mx.MEXICO_SPECS})
    for spec in mx.MEXICO_SPECS:
        mx.validate_mexico_spec(spec.outcome, spec.covariates)
        assert spec.min_age_cov == 0.95
    by_name = {s.name: s for s in mx.MEXICO_SPECS}
    assert by_name['all_cause_d5_c3'].run_null and not by_name['all_cause_male_d5_c3'].run_null
    assert by_name['external_negctrl_d5_c3'].outcome == 'asmr_external_accidents'
    assert by_name['all_cause_all2466_d5_c3'].min_pop == 0
    assert (by_name['ihd_d2_c2'].delta, by_name['ihd_d2_c2'].caliper) == (2.0, 2.0)
    assert 'social_security_share' not in by_name['all_cause_drop_health'].covariates
    # WHO COPD (J40-J44) is primary; CLRD (J40-J47) is its own spec; R00-R99 enters only as a coding diagnostic.
    assert by_name['copd_d5_c3'].run_null and by_name['copd_d2_c2'].outcome == 'asmr_copd'
    assert by_name['clrd_d5_c3'].outcome == 'asmr_clrd' and not by_name['clrd_d5_c3'].run_null
    assert by_name['ill_defined_share_d5_c3'].outcome == 'ill_defined_share'
    assert not any(s.outcome == 'asmr_r00_r99' for s in mx.MEXICO_SPECS)


def test_co_exposure_covariates_pass_and_health_columns_stay_blocked():
    mx.validate_mexico_spec('asmr_copd', mx.PRIMARY_COVS + mx.CO_EXPOSURE_COVS)
    mx.validate_mexico_spec('asmr_ihd', ['mean_schooling', 'Biomass_Fuel_Share', ' temp_c', 'PM25_UGM3'])
    for col in ('pcon_disc', 'ill_defined_share', 'deaths_copd', 'asmriter_ihd'):
        with pytest.raises(ValueError, match='forbidden'):
            mx.validate_mexico_spec('asmr_ihd', list(mx.CO_EXPOSURE_COVS) + [col])
    panel = pd.DataFrame({'muni_id': ['01001', '01002', '02001'], 'x': [1, 2, 3]})
    co = pd.DataFrame({'muni_id': [1001, 2001], 'biomass_fuel_share': [0.1, 0.4], 'pm25_ugm3': [20.0, 31.0]})
    joined = mx.attach_co_exposures(panel, co).set_index('muni_id')
    assert joined.loc['02001', 'biomass_fuel_share'] == 0.4 and np.isnan(joined.loc['01002', 'pm25_ugm3'])
    with pytest.raises(ValueError, match='not approved co-exposures'):
        mx.attach_co_exposures(panel, co.assign(pcon_disc=0.1))
    with pytest.raises(ValueError, match='repeats'):
        mx.attach_co_exposures(panel, pd.concat([co, co]))


# ---------------------------------------------------------------------------
# Panel construction
# ---------------------------------------------------------------------------

def _total_row(ent, mun, pop, age_scale=1.0):
    row = dict(ENTIDAD=f'{ent:02d}', MUN=f'{mun:03d}', LOC='0000', LONGITUD='', LATITUD='', ALTITUD='',
               POBTOT=pop, POBMAS=pop // 2, POBFEM=pop - pop // 2, GRAPROES=9.5, PRO_OCUP_C=1.1)
    for b in mx.AGE_BINS:
        n = pop / 18 * age_scale
        row[b], row[f'{b}_M'], row[f'{b}_F'] = n, n / 2, n / 2
    for num, den in mx._RATIOS.values():
        row[den] = pop
        row[num] = pop // 4
    return row


def _loc_row(ent, mun, loc, pop, alt, lat, lon):
    return dict(ENTIDAD=f'{ent:02d}', MUN=f'{mun:03d}', LOC=f'{loc:04d}', POBTOT=pop, ALTITUD=alt,
                LATITUD=f'{lat}°00\'00" N', LONGITUD=f'{lon}°00\'00" W')


def synthetic_iter():
    rows = [
        dict(ENTIDAD='00', MUN='000', LOC='0000', POBTOT=10**8),                  # national total: ignored
        dict(ENTIDAD='01', MUN='000', LOC='0000', POBTOT=10**6),                  # state total: ignored
        _total_row(1, 1, 4100), _total_row(1, 2, 3600, age_scale=0.5), _total_row(2, 1, 1800),
        _loc_row(1, 1, 1, 3000, 0, 20, 100), _loc_row(1, 1, 2, 1000, 3000, 24, 104),
        dict(ENTIDAD='01', MUN='001', LOC='9998', POBTOT=100, ALTITUD='', LATITUD='', LONGITUD=''),
        _loc_row(1, 1, 3, 0, 4000, 30, 110),                                      # unpopulated: ignored
        _loc_row(1, 2, 1, 3600, 2240, 19, 99),
        _loc_row(2, 1, 1, 1000, 1000, 25, 103), _loc_row(2, 1, 2, 800, '*', 26, 104),   # no altitude
    ]
    return pd.DataFrame(rows).rename(columns={'ENTIDAD': '﻿ENTIDAD'})


def synthetic_edr():
    # (ent, mun, occ, reg, edad, sexo, cause)
    lower = pd.DataFrame([
        ('01\t', '001\t', 2016, 2016, 4067, 1, 'I219'),     # kept: ihd, male, bin 13
        ('01\t', '001\t', 2016, 2018, 2005, 2, 'C509'),     # kept at lag 2: breast, bin 0
        ('01\t', '001\t', 2016, 2019, 4067, 1, 'I219'),     # lag 3: dropped
        ('01\t', '001\t', 2019, 2018, 4067, 1, 'I219'),     # registered before occurrence: dropped
        ('01\t', '001\t', 2014, 2015, 4067, 1, 'I219'),     # outside occurrence years
        ('01\t', '001\t', 9999, 2017, 4067, 1, 'I219'),     # unknown occurrence year
        ('01\t', '001\t', 2018, 2019, 4998, 1, 'X599'),     # kept, unknown age: never counted in deaths
    ], columns=['ent_resid', 'mun_resid', 'anio_ocur', 'anio_regis', 'edad', 'sexo', 'causa_def'])
    upper = pd.DataFrame([
        (1, 1, 2019, 2019, 4040, 2, 'X590'),                # kept: accident, female, bin 8
        (1, 1, 2018, 2018, 4040, 1, 'X600'),                # kept: self-harm is not an accident
        (1, 2, 2017, 2017, 4090, 9, 'J449'),                # kept: copd, unknown sex
        (33, 1, 2017, 2017, 4050, 1, 'I219'),               # foreign residence
        (1, 999, 2017, 2017, 4050, 1, 'I219'),              # unknown municipality
        (99, 999, 2017, 2017, 4050, 1, 'I219'),             # unknown state
        (5, 1, 2017, 2017, 4050, 1, 'I219'),                # domestic but absent from ITER
        (5, 1, 2015, 2016, 4050, 2, 'I219'),
    ], columns=['ENT_RESID', 'MUN_RESID', 'ANIO_OCUR', 'ANIO_REGIS', 'EDAD', 'SEXO', 'CAUSA_DEF'])
    return [lower, upper]


@pytest.fixture(scope='module')
def built():
    return mx.build_municipality_panel(synthetic_iter(), synthetic_edr())


def test_panel_transform_before_aggregate_exposure_and_locality_summaries(built):
    panel = built[0].set_index('muni_id')
    assert panel.index.tolist() == ['01001', '01002', '02001'] and panel['state_id'].tolist() == ['01', '01', '02']
    m = panel.loc['01001']
    transform_first = (3000 * an.elevation_m_to_pio2_deficit_mmhg(0.0) + 1000 * an.elevation_m_to_pio2_deficit_mmhg(
        3000.0)) / 4000
    assert m[mx.EXPOSURE_COL] == pytest.approx(transform_first, rel=1e-12)
    assert m[mx.EXPOSURE_COL] == pytest.approx(an.population_weighted_pio2_deficit([0, 3000], [3000, 1000]))
    aggregate_first = an.aggregate_then_transform_pio2_deficit([0, 3000], [3000, 1000])
    # Strict Jensen gap for mixed-elevation localities: the deficit is concave, so averaging elevation
    # first overstates the exposure (anchors.jensen_gap_mmhg = transform-first - aggregate-first < 0).
    assert aggregate_first - m[mx.EXPOSURE_COL] > 0.5
    assert an.jensen_gap_mmhg([0, 3000], [3000, 1000]) < 0
    assert m['elevation_mean_m'] == pytest.approx(750.0)
    assert (m['lat'], m['lon']) == (pytest.approx(21.0), pytest.approx(-101.0))
    assert m['urban_share'] == pytest.approx(3000 / 4100) and m['n_localities'] == 2
    assert m['exposure_pop_share'] == pytest.approx(4000 / 4100)
    # Single-elevation municipality: no gap; a locality without altitude is left out of the exposure only.
    assert panel.loc['01002', mx.EXPOSURE_COL] == pytest.approx(float(an.elevation_m_to_pio2_deficit_mmhg(2240.0)))
    s = panel.loc['02001']
    assert s[mx.EXPOSURE_COL] == pytest.approx(float(an.elevation_m_to_pio2_deficit_mmhg(1000.0)))
    assert s['lat'] == pytest.approx((1000 * 25 + 800 * 26) / 1800) and s['urban_share'] == 0.0
    assert s['exposure_pop_share'] == pytest.approx(1000 / 1800)


def test_panel_covariates_age_coverage_and_no_forbidden_columns(built):
    panel = built[0].set_index('muni_id')
    assert set(mx.PRIMARY_COVS) <= set(panel.columns)
    assert panel.loc['01001', 'illiteracy_share'] == pytest.approx(1025 / 4100)
    assert panel.loc['01001', 'log_pop'] == pytest.approx(np.log(4100))
    assert panel.loc['01001', 'mean_schooling'] == 9.5 and panel.loc['01001', 'persons_per_room'] == 1.1
    assert panel['age_cov'].tolist() == pytest.approx([1.0, 0.5, 1.0])
    assert not {'PCON_DISC', 'PCON_LIMI'} & set(panel.columns)


def test_panel_residence_lag_window_cause_aggregation_and_audit(built):
    panel, audit = built
    p = panel.set_index('muni_id')
    assert p.loc['01001', 'deaths_all_cause'] == 4 and p.loc['01002', 'deaths_all_cause'] == 1
    assert p.loc['02001', 'deaths_all_cause'] == 0
    assert p.loc['01001', ['deaths_ihd', 'deaths_breast_cancer_f', 'deaths_external_accidents',
                           'deaths_all_cause_male', 'deaths_all_cause_female']].tolist() == [1, 1, 1, 2, 2]
    assert p.loc['01002', ['deaths_copd', 'deaths_all_cause_male', 'deaths_all_cause_female']].tolist() == [1, 0, 0]
    assert p.loc['01002', 'deaths_clrd'] == 1 and p['deaths_r00_r99'].sum() == 0
    assert p.loc['01001', 'ill_defined_share'] == 0.0 and np.isnan(p.loc['02001', 'ill_defined_share'])
    assert audit['denominator_source'] == 'INEGI 2020 ITER population x window length'
    assert not any(c.startswith('asmriter_') for c in panel.columns)        # no CONAPO: ITER is primary
    # Exact direct ASMR from the census bins (both-sex 4100 / 18, sex-specific half of that).
    both, half = 4100 / 18, 4100 / 36
    assert p.loc['01001', 'asmr_ihd'] == pytest.approx(1e5 * W[13] / (both * 5))
    assert p.loc['01001', 'asmr_breast_cancer_f'] == pytest.approx(1e5 * W[0] / (half * 5))
    assert p.loc['01001', 'asmr_all_cause_male'] == pytest.approx(1e5 * (W[13] + W[8]) / (half * 5))
    # The 2018-2019 window keeps only the 2018 self-harm and 2019 accident deaths (years = 2).
    assert p.loc['01001', 'asmr1819_all_cause'] == pytest.approx(1e5 * 2 * W[8] / (both * 2))
    assert p.loc['01001', 'asmr1819_ihd'] == 0.0
    assert audit['exploratory'] is True and audit['certifies_release_criteria'] is False
    assert audit['n_records'] == 15 and audit['n_unknown_occurrence_year'] == 1
    assert audit['n_outside_occurrence_years'] == 1 and audit['n_outside_lag_window'] == 2
    assert audit['n_kept'] == 11 and audit['n_unknown_or_foreign_residence'] == 3
    assert audit['n_unmatched_domestic'] == 2 and audit['unmatched_domestic_munis'] == {'05001': 2}
    assert audit['n_matched'] == 6 and audit['n_unknown_age'] == 1 and audit['n_unknown_sex'] == 1
    assert audit['n_age_known_deaths'] == 5 and audit['n_munis_age_cov_below_min'] == 1
    assert audit['exposure_population_share'] == pytest.approx((4000 + 3600 + 1000) / (4100 + 3600 + 1800))
    json.dumps(audit)


def test_lag_window_is_occ_le_reg_le_occ_plus_max_lag():
    edr = pd.DataFrame({'ENT_RESID': 1, 'MUN_RESID': 1, 'ANIO_OCUR': 2016, 'ANIO_REGIS': [2015, 2016, 2017, 2018, 2019],
                        'EDAD': 4050, 'SEXO': 1, 'CAUSA_DEF': 'I219'})
    kept = {lag: mx.build_municipality_panel(synthetic_iter(), [edr], max_lag=lag)[1]['n_kept'] for lag in (0, 1, 2, 5)}
    assert kept == {0: 1, 1: 2, 2: 3, 5: 4}
    with pytest.raises(ValueError):
        mx.build_municipality_panel(synthetic_iter(), [edr], max_lag=-1)
    with pytest.raises(ValueError, match='sensitivity_years'):
        mx.build_municipality_panel(synthetic_iter(), [edr], sensitivity_years=(2019, 2020))
    with pytest.raises(ValueError, match='missing columns'):
        mx.build_municipality_panel(synthetic_iter(), [edr.drop(columns='EDAD')])


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def synthetic_panel(seed=11, n_states=4, n_munis=40):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_states):
        for m in range(n_munis):
            a = 3.0 * s + rng.uniform(0.0, 10.0)
            school, logp = rng.normal(9.0, 1.0), rng.normal(9.0, 0.5)
            row = dict(muni_id=f'{s + 1:02d}{m + 1:03d}', state_id=f'{s + 1:02d}', pop_total=5000.0,
                       lat=19.0 + s + 0.01 * m, lon=-99.0 - 0.01 * m, pio2_deficit_mmhg=a, mean_schooling=school,
                       log_pop=logp, asmr_all_cause=400.0 + 2.0 * a - 8.0 * school + rng.normal(0.0, 3.0))
            row.update({b: 5000.0 / 18 for b in mx.AGE_BINS})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.loc[df.index % 10 == 3, list(mx.AGE_BINS)] *= 0.5       # broken age reporting: age_cov 0.5
    df.loc[df.index % 10 == 7, 'pop_total'] = 1500.0            # below min_pop (age_cov > 1 is irrelevant)
    return df


def learners():
    return ([ws.QLearner('A6-Q', lambda s: LinearRegression(), seed=0)],
            [ws.GLearner('A7-g', lambda s: LogisticRegression(max_iter=500), seed=0)])


def test_run_mexico_spec_end_to_end_with_mocked_learners():
    df = synthetic_panel()
    q, g = learners()
    combos = [(ws.PRIMARY_LABEL, 'A6-Q', 'A7-g')]
    spec = mx.MexicoSpec('all_cause_synthetic', 'asmr_all_cause', ('mean_schooling', 'log_pop'), delta=1.0,
                         bin_width=1.0, caliper=3.0, run_null=True)
    run = mx.run_mexico_spec(df, spec, q_learners=q, g_learners=g, null_learners=(q, g), combos=combos, n_splits=3)
    assert run['exploratory'] is True and run['certifies_release_criteria'] is False
    assert run['note'] == mx.EXPLORATORY_NOTE and run['effect_release_authorized'] is False
    assert run['n_panel'] == 160 and run['n_excluded_min_pop'] == 16 and run['n_excluded_age_cov'] == 16
    assert run['n_input'] == 128 and 0 < run['n_movers'] <= run['n_targets'] and run['n_states'] == 4
    assert set(run['results']) == {ws.PRIMARY_LABEL, ws.NULL_LABEL}
    r = run['results'][ws.PRIMARY_LABEL]
    o = r['one_step']
    assert np.isfinite(o['per_mmhg']) and o['per_mmhg'] == pytest.approx(2.0, abs=1.0)
    assert o['state_inference']['n_states'] == 4 and o['se_state_cr1_per_mmhg'] > 0
    assert len(o['ci95_state_cr1_t_per_mmhg']) == 2
    assert r['cv_tmle']['status'] == 'converged' and np.isfinite(r['cv_tmle']['cv_tmle_per_mmhg'])
    assert r['cv_tmle']['diagnostic_only'] is True
    assert o['se_state_cr1_per_mmhg'] >= max(o['se_cluster_per_mmhg'], o['se_sp100_per_mmhg'])
    assert r['loo_state']['n_groups'] == 4
    assert r['loo_state']['min_loo_per_mmhg'] <= o['per_mmhg'] <= r['loo_state']['max_loo_per_mmhg']
    bounds = r['confounding_bounds']
    assert bounds['method'] == 'dml_riesz_ovb_chernozhukov_2026' and 'rv_q1' not in bounds
    assert bounds['dml_rv_q1_orth'] is None or 0 <= bounds['dml_rv_q1_orth'] <= 1
    assert run['inference_tier'] in ws.INFERENCE_TIERS and set(run['ratio_gates']) == {'A7-g'}
    assert run['null_distribution']['n_perms'] == 1 and run['n_movers_unaligned'] >= run['n_movers']
    assert json.loads(json.dumps(run))['spec']['covariates'] == ['mean_schooling', 'log_pop']
    md = mx.format_mexico_markdown([run])
    assert mx.EXPLORATORY_NOTE in md and '`all_cause_synthetic`' in md and '128 (16)' in md
    assert 'DML RV_q1' in md and 'CV-TMLE (diag.)' in md

    # Outcome-blind exclusion: wild outcomes in the age_cov < 0.95 municipalities change nothing.
    wild = df.copy()
    broken = mx.age_coverage(wild) < 0.95
    assert int(broken.sum()) == 16
    wild.loc[broken, 'asmr_all_cause'] = 1e6
    rerun = mx.run_mexico_spec(wild, spec._replace(run_null=False), q_learners=q, g_learners=g, combos=combos,
                               n_splits=3)
    assert rerun['results'][ws.PRIMARY_LABEL]['one_step']['per_mmhg'] == pytest.approx(o['per_mmhg'], rel=1e-12)
    # Relaxing the filter admits them (and then the outlier does move the estimate).
    relaxed = mx.run_mexico_spec(wild, spec._replace(run_null=False, min_age_cov=0.0), q_learners=q, g_learners=g,
                                 combos=combos, n_splits=3)
    assert relaxed['n_input'] == 144 and relaxed['n_excluded_age_cov'] == 0


def test_run_mexico_spec_refuses_forbidden_or_missing_columns_before_fitting():
    q, g = learners()
    df = synthetic_panel().assign(PCON_DISC=0.05)
    with pytest.raises(ValueError, match='forbidden'):
        mx.run_mexico_spec(df, mx.MexicoSpec('bad', 'asmr_all_cause', ('mean_schooling', 'PCON_DISC')),
                           q_learners=q, g_learners=g)
    with pytest.raises(ValueError, match='forbidden'):
        mx.run_mexico_spec(df.assign(deaths_ihd=1), mx.MexicoSpec('bad', 'asmr_all_cause', ('deaths_ihd',)),
                           q_learners=q, g_learners=g)
    with pytest.raises(ValueError, match='missing columns'):
        mx.run_mexico_spec(df, mx.MexicoSpec('bad', 'asmr_all_cause', ('mean_schooling', 'internet_share')),
                           q_learners=q, g_learners=g)


# ---------------------------------------------------------------------------
# CONAPO annual denominators (pure standard library xlsx reader)
# ---------------------------------------------------------------------------

CONAPO_HEADER = ['CLAVE', 'CLAVE_ENT', 'NOM_ENT', 'NOM_MUN', 'SEXO', 'AÑO'] + [
    f'POB_{5 * k:02d}_{5 * k + 4:02d}' for k in range(17)] + ['POB_85_mm', 'POB_TOTAL']


def _xlsx_bytes(rows, *, sheet_path='worksheets/sheet7.xml'):
    """A minimal OOXML workbook: shared strings for text, numbers inline; the first sheet at ``sheet_path``."""
    strings, cells_xml = [], []
    for r, row in enumerate(rows, start=1):
        cells = []
        for c, value in enumerate(row):
            col = ''
            k = c + 1
            while k:
                k, rem = divmod(k - 1, 26)
                col = chr(65 + rem) + col
            if value is None:
                continue
            if isinstance(value, str):
                if value not in strings:
                    strings.append(value)
                cells.append(f'<c r="{col}{r}" t="s"><v>{strings.index(value)}</v></c>')
            else:
                cells.append(f'<c r="{col}{r}" t="n"><v>{value}</v></c>')
        cells_xml.append(f'<row r="{r}">{"".join(cells)}</row>')
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rel = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('xl/workbook.xml', f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets>'
                                      f'<sheet name="Sheet 1" sheetId="1" r:id="rId9"/></sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels',
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId9" Type="{rel}/worksheet" Target="{sheet_path}"/></Relationships>')
        z.writestr('xl/sharedStrings.xml', f'<sst xmlns="{ns}">' + ''.join(
            f'<si><t>{s}</t></si>' if i % 2 else f'<si><r><t>{s[:1]}</t></r><r><t>{s[1:]}</t></r></si>'
            for i, s in enumerate(strings)) + '</sst>')
        z.writestr(f'xl/{sheet_path}',
                   f'<worksheet xmlns="{ns}"><sheetData>{"".join(cells_xml)}</sheetData></worksheet>')
    return buf.getvalue()


def conapo_zip(tmp_path, years=range(2014, 2021), munis=(1001, 1002, 2001), drop=None,
               name='00_Republica_mexicana.zip'):
    rows = [CONAPO_HEADER]
    for clave in munis:
        for year in years:
            for sex, factor in (('HOMBRES', 1.0), ('MUJERES', 1.5)):
                if drop == (clave, year, sex):
                    continue
                ages = [float(clave % 100 + k + (year - 2015) * 10) * factor for k in range(18)]
                rows.append([clave, clave // 1000, 'Ent', 'Mun', sex, year, *ages, sum(ages)])
    rows.append([None, None, 'nota', None, None, None])        # trailing note row without a key
    path = tmp_path / name
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('00_Republica_mexicana/1_Grupo_Quinq_00_RM.xlsx', _xlsx_bytes(rows))
        z.writestr('00_Republica_mexicana/4_Descriptor_BD_00_RM.xlsx', b'not used')
    return path


def test_load_conapo_annual_denominators_sums_exact_person_years(tmp_path):
    path = conapo_zip(tmp_path)
    long = mx.load_conapo_annual_populations(path, (2015, 2019))
    assert set(long['year']) == set(range(2015, 2020)) and set(long['sex']) == {'M', 'F'}
    assert set(long['muni_id']) == {'01001', '01002', '02001'}
    den = mx.load_conapo_annual_denominators(path, years=(2015, 2019)).set_index('muni_id')
    assert (den['year_start'] == 2015).all() and (den['n_years'] == 5).all() and den['complete'].all()
    for k, b in enumerate(mx.AGE_BINS):
        male = sum(float(1 + k + (y - 2015) * 10) for y in range(2015, 2020))   # muni 01001, factor 1.0
        assert den.loc['01001', f'{b}_M'] == pytest.approx(male)
        assert den.loc['01001', f'{b}_F'] == pytest.approx(1.5 * male)
        assert den.loc['01001', b] == pytest.approx(2.5 * male)
    assert den.loc['01001', 'pop_py_total'] == pytest.approx(sum(den.loc['01001', list(mx.AGE_BINS)]))
    # A municipality missing one sex-year never gets a partial-window denominator.
    partial = mx.load_conapo_annual_denominators(conapo_zip(tmp_path, drop=(1002, 2017, 'MUJERES'), name='p.zip'),
                                                 years=(2015, 2019)).set_index('muni_id')
    assert not partial.loc['01002', 'complete'] and partial.loc['01002', list(mx.AGE_BINS)].isna().all()
    assert partial.loc['01001', 'complete']
    # The xlsx itself (not zipped) reads the same; a duplicate (muni, year, sex) is refused.
    xlsx = tmp_path / 'book.xlsx'
    with zipfile.ZipFile(path) as z:
        xlsx.write_bytes(z.read('00_Republica_mexicana/1_Grupo_Quinq_00_RM.xlsx'))
    pd.testing.assert_frame_equal(mx.load_conapo_annual_populations(xlsx, (2015, 2019)), long)
    dup = tmp_path / 'dup.zip'
    rows = [CONAPO_HEADER] + [[1001, 1, 'E', 'M', 'HOMBRES', 2016, *([1.0] * 18), 18.0]] * 2
    with zipfile.ZipFile(dup, 'w') as z:
        z.writestr('00_Republica_mexicana/1_Grupo_Quinq_00_RM.xlsx', _xlsx_bytes(rows))
    with pytest.raises(ValueError, match='repeats'):
        mx.load_conapo_annual_populations(dup)
    bad = tmp_path / 'bad.zip'
    with zipfile.ZipFile(bad, 'w') as z:
        z.writestr('00_Republica_mexicana/1_Grupo_Quinq_00_RM.xlsx', _xlsx_bytes([CONAPO_HEADER[:10]]))
    with pytest.raises(ValueError, match='age columns'):
        mx.load_conapo_annual_populations(bad)


def test_module_reads_conapo_without_openpyxl():
    import subprocess
    import sys
    from pathlib import Path
    code = ('import sys, oxyformer.explore.mexico_edr; '
            'assert "openpyxl" not in sys.modules and "tabicl" not in sys.modules, sorted(sys.modules)')
    import os
    env = dict(os.environ, PYTHONPATH=str(Path(mx.__file__).resolve().parents[2]))
    subprocess.run([sys.executable, '-c', code], check=True, env=env)


def test_panel_uses_conapo_person_years_and_keeps_iter_as_sensitivity(tmp_path):
    path = conapo_zip(tmp_path)
    windows = [mx.load_conapo_annual_denominators(path, years=(2015, 2019)),
               mx.load_conapo_annual_denominators(path, years=(2018, 2019))]
    panel, audit = mx.build_municipality_panel(synthetic_iter(), synthetic_edr(), denominators_df=windows)
    iter_panel, _ = mx.build_municipality_panel(synthetic_iter(), synthetic_edr())
    p, it = panel.set_index('muni_id'), iter_panel.set_index('muni_id')
    den = windows[0].set_index('muni_id')
    # 01001: one IHD death in bin 13 (male); the both-sex rate uses CONAPO person-years over 2015-2019.
    assert p.loc['01001', 'asmr_ihd'] == pytest.approx(1e5 * W[13] / den.loc['01001', mx.AGE_BINS[13]])
    assert p.loc['01001', 'asmr_all_cause_male'] == pytest.approx(
        1e5 * (W[13] / den.loc['01001', f'{mx.AGE_BINS[13]}_M'] + W[8] / den.loc['01001', f'{mx.AGE_BINS[8]}_M']))
    late = windows[1].set_index('muni_id')
    assert p.loc['01001', 'asmr1819_all_cause'] == pytest.approx(1e5 * 2 * W[8] / late.loc['01001', mx.AGE_BINS[8]])
    for cause in ('ihd', 'all_cause', 'copd'):
        np.testing.assert_allclose(p[f'asmriter_{cause}'], it[f'asmr_{cause}'], equal_nan=True)
    assert audit['denominator_source'] == 'CONAPO 1990-2040 annual municipal person-years'
    assert audit['n_munis_without_denominator'] == 0
    np.testing.assert_array_equal(p['deaths_all_cause'], it['deaths_all_cause'])
    with pytest.raises(ValueError, match='needs its own'):
        mx.build_municipality_panel(synthetic_iter(), synthetic_edr(), denominators_df=windows[0])
    only_main, _ = mx.build_municipality_panel(synthetic_iter(), synthetic_edr(), denominators_df=windows[0],
                                               sensitivity_years=None)
    assert only_main.set_index('muni_id').loc['01001', 'asmr_ihd'] == pytest.approx(p.loc['01001', 'asmr_ihd'])
    missing = windows[0][windows[0]['muni_id'] != '02001']
    gap, gap_audit = mx.build_municipality_panel(synthetic_iter(), synthetic_edr(), denominators_df=missing,
                                                 sensitivity_years=None)
    assert np.isnan(gap.set_index('muni_id').loc['02001', 'asmr_all_cause'])
    assert gap_audit['n_munis_without_denominator'] == 1


def test_ill_defined_share_counts_r00_r99_deaths():
    edr = pd.DataFrame({'ENT_RESID': 1, 'MUN_RESID': 1, 'ANIO_OCUR': 2016, 'ANIO_REGIS': 2016, 'EDAD': 4050,
                        'SEXO': 1, 'CAUSA_DEF': ['R99X', 'I219', 'R54X', 'J440']})
    panel, audit = mx.build_municipality_panel(synthetic_iter(), [edr])
    row = panel.set_index('muni_id').loc['01001']
    assert row['deaths_r00_r99'] == 2 and row['deaths_all_cause'] == 4 and row['ill_defined_share'] == 0.5
    assert row['deaths_copd'] == 1 and row['deaths_clrd'] == 1
    assert audit['n_deaths_r00_r99'] == 2 and audit['national_ill_defined_share'] == 0.5


def test_conapo_window_with_one_blank_annual_cell_is_incomplete(tmp_path):
    """Review counterexample (terra): sum(min_count=1) silently summed 4 of 5 years for a blank cell."""
    rows = [CONAPO_HEADER]
    for clave in (1001, 1002):
        for year in range(2015, 2020):
            for sex in ('HOMBRES', 'MUJERES'):
                ages = [100.0 + k for k in range(18)]
                if clave == 1002 and year == 2017 and sex == 'MUJERES':
                    ages[4] = None                                     # one blank cell in one year
                rows.append([clave, 1, 'E', 'M', sex, year, *ages, 1.0])
    path = tmp_path / 'blank.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('00_Republica_mexicana/1_Grupo_Quinq_00_RM.xlsx', _xlsx_bytes(rows))
    den = mx.load_conapo_annual_denominators(path, years=(2015, 2019)).set_index('muni_id')
    assert den.loc['01001', 'complete'] and den.loc['01001', 'P_20A24_F'] == pytest.approx(5 * 104.0)
    assert not den.loc['01002', 'complete']
    assert den.loc['01002', [f'{b}{s}' for b in mx.AGE_BINS for s in ('', '_M', '_F')]].isna().all()


@pytest.mark.parametrize('key', [1001.0, '1001.0', 1001, '01001', ' 1001 '])
def test_attach_co_exposures_normalises_numeric_municipality_keys(key):
    panel = pd.DataFrame({'muni_id': ['01001', '02001']})
    co = pd.DataFrame({'muni_id': pd.Series([key], dtype=object if isinstance(key, str) else None),
                       'temp_c': [20.0]})
    joined = mx.attach_co_exposures(panel, co).set_index('muni_id')
    assert joined.loc['01001', 'temp_c'] == 20.0 and np.isnan(joined.loc['02001', 'temp_c'])
    with pytest.raises(ValueError, match='non-integral'):
        mx.attach_co_exposures(panel, pd.DataFrame({'muni_id': [1001.5], 'temp_c': [20.0]}))
    with pytest.raises(ValueError, match='non-integral'):
        mx.attach_co_exposures(panel, pd.DataFrame({'muni_id': [np.nan], 'temp_c': [20.0]}))


def test_ill_defined_share_counts_unknown_age_ill_defined_deaths():
    """Review counterexample (terra): an R99 death of unspecified age (EDAD 4998) vanished from the share."""
    edr = pd.DataFrame({'ENT_RESID': 1, 'MUN_RESID': 1, 'ANIO_OCUR': 2016, 'ANIO_REGIS': 2016,
                        'EDAD': [4050, 4998], 'SEXO': 1, 'CAUSA_DEF': ['I219', 'R99X']})
    panel, audit = mx.build_municipality_panel(synthetic_iter(), [edr])
    row = panel.set_index('muni_id').loc['01001']
    assert row['ill_defined_share'] == 0.5 and row['deaths_all_matched'] == 2
    assert row['deaths_r00_r99'] == 1 and row['deaths_r00_r99_known_age'] == 0
    assert row['deaths_all_cause'] == 1                                 # ASMR inputs stay known-age only
    assert audit['n_deaths_r00_r99_unknown_age'] == 1 and audit['national_ill_defined_share'] == 0.5


def test_attach_co_exposures_normalises_the_panel_keys_too():
    """Review round 2 counterexample (terra): float64 keys in both frames raised a float64 / object merge error."""
    joined = mx.attach_co_exposures(pd.DataFrame({'muni_id': [1001.0]}),
                                    pd.DataFrame({'muni_id': [1001.0], 'temp_c': [20.0]}))
    assert joined['muni_id'].tolist() == ['01001'] and joined['temp_c'].tolist() == [20.0]
    panel = pd.DataFrame({'muni_id': [2001, 1001], 'x': [1.0, 2.0]}, index=[7, 3])
    out = mx.attach_co_exposures(panel, pd.DataFrame({'muni_id': ['01001'], 'pm25_ugm3': [25.0]}))
    assert out.index.tolist() == [7, 3] and out['muni_id'].tolist() == ['02001', '01001']   # rows and order kept
    assert np.isnan(out.loc[7, 'pm25_ugm3']) and out.loc[3, 'pm25_ugm3'] == 25.0 and out['x'].tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match='panel: missing or non-integral'):
        mx.attach_co_exposures(pd.DataFrame({'muni_id': [1001.5]}), pd.DataFrame({'muni_id': [1001], 'temp_c': [1.0]}))
