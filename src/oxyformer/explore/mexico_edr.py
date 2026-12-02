"""Exploratory Mexico municipal mortality (INEGI EDR 2015-2019 x INEGI 2020 Census ITER).

Exploratory; certifies no release criterion.

Owner authorization 2026-12-02 ("Yes, go for it"): the public INEGI 2020 Census ITER
(``iter_00_cpv2020_csv.zip``) replaces the CONAPO denominator (HTTP 403). The exposure is
the population-weighted municipal ``P_IO2`` deficit, transformed per locality before
aggregation (:func:`oxyformer.explore.anchors.elevation_m_to_pio2_deficit_mmhg`, US
Standard Atmosphere 1976). Outcomes are direct WHO 2000-2025 World Standard Population
age-standardized mortality rates per 100,000 person-years (18 five-year bins) from EDR
deaths by *residence* (``ENT_RESID + MUN_RESID``), occurrence years 2015-2019, registered
within ``occ <= reg <= occ + 2``. Covariates are 24 baseline census shares; disability,
health-status and mortality columns are refused (:func:`validate_mexico_spec`). Every spec
reuses :func:`oxyformer.explore.within_state.run_within_state` (state fixed effects,
whole-municipality folds, inner-fold Platt ``g``, Conley and state ``CR1 + t``, CV-TMLE,
leave-one-state-out, Cinelli-Hazlett bounds). Municipalities whose census age bins cover
less than 95% of ``POBTOT`` are excluded before any outcome is read.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import math
import re
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from oxyformer.explore.anchors import elevation_m_to_pio2_deficit_mmhg
from oxyformer.explore.within_state import (
    DEFAULT_COMBOS,
    NULL_SEED,
    GLearner,
    QLearner,
    WithinStateInputs,
    compute_within_state_support,
    run_within_state,
)

EXPLORATORY_NOTE = 'Exploratory; certifies no release criterion.'
OWNER_AUTHORIZATION = 'owner "Yes, go for it", 2026-12-02 (INEGI 2020 ITER replaces the HTTP-403 CONAPO denominator)'
LABELS = dict(exploratory=True, note=EXPLORATORY_NOTE, owner_authorization=OWNER_AUTHORIZATION,
              effect_release_authorized=False, certifies_release_criteria=False)
EXPOSURE_COL = 'pio2_deficit_mmhg'

# ---------------------------------------------------------------------------
# Age standardization
# ---------------------------------------------------------------------------

AGE_BINS = ('P_0A4', 'P_5A9', 'P_10A14', 'P_15A19', 'P_20A24', 'P_25A29', 'P_30A34', 'P_35A39', 'P_40A44',
            'P_45A49', 'P_50A54', 'P_55A59', 'P_60A64', 'P_65A69', 'P_70A74', 'P_75A79', 'P_80A84', 'P_85YMAS')
# WHO World Standard Population 2000-2025 (Ahmad et al. 2001), per 100,000; 85+ = 85-89 + 90-94 + 95-99 + 100+.
_WHO_PER_100K = (8860, 8690, 8600, 8470, 8220, 7930, 7610, 7150, 6590, 6040, 5370, 4550, 3720, 2960, 2210, 1520,
                 910, 440 + 150 + 40 + 5)
WHO_2000_2025_WEIGHTS = np.asarray(_WHO_PER_100K, dtype=np.float64) / float(sum(_WHO_PER_100K))
MIN_AGE_COVERAGE = 0.95


def compute_direct_who_asmr(counts: Any, populations: Any, *, years: float,
                            min_weight_coverage: float = 0.90) -> np.ndarray | float:
    """Direct WHO-standardized rate per 100,000 person-years over the last (18-bin) axis.

    ``rate_k = counts_k / (populations_k * years)``. A bin with zero or missing (``NaN``)
    population and no deaths carries no rate: the WHO weights of the populated bins are
    renormalized, and the result is ``NaN`` when those weights sum to less than
    ``min_weight_coverage``. A row with deaths in an unpopulated bin is ``NaN``: deaths are
    never silently discarded.
    """
    d = np.asarray(counts, dtype=np.float64)
    p = np.asarray(populations, dtype=np.float64)
    if d.shape != p.shape or d.shape[-1:] != (len(AGE_BINS),):
        raise ValueError(f'counts and populations must share a shape ending in {len(AGE_BINS)} age bins')
    if not (np.isfinite(d).all() and (d >= 0).all() and not np.isinf(p).any() and not (p < 0).any()):
        raise ValueError('counts must be finite and nonnegative; populations nonnegative or missing')
    if not (math.isfinite(years) and years > 0 and 0 < min_weight_coverage <= 1):
        raise ValueError('years must be positive and min_weight_coverage in (0, 1]')
    populated = p > 0
    coverage = (WHO_2000_2025_WEIGHTS * populated).sum(axis=-1)
    rate = np.divide(d, p * years, out=np.zeros_like(d), where=populated)
    with np.errstate(invalid='ignore', divide='ignore'):
        asmr = 1e5 * (WHO_2000_2025_WEIGHTS * rate).sum(axis=-1) / coverage
    orphaned = ((d > 0) & ~populated).any(axis=-1)       # deaths without a denominator
    out = np.where((coverage >= min_weight_coverage - 1e-12) & ~orphaned, asmr, np.nan)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------
# INEGI record coding
# ---------------------------------------------------------------------------

_DMS = re.compile(r"""^\s*(\d{1,3})\s*°\s*(\d{1,2})\s*'\s*(\d{1,2}(?:\.\d*)?)\s*"\s*([NSEW])\s*$""")


def parse_inegi_dms(value: Any) -> float:
    """Decimal degrees from an ITER ``LATITUD``/``LONGITUD`` string such as ``19°25'57.5" N``.

    Missing values give ``NaN``; malformed strings, minutes or seconds >= 60, ``|lat| > 90``
    or ``|lon| > 180`` raise ``ValueError``. ``S`` and ``W`` are negative.
    """
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)) or str(value).strip() == '':
        return math.nan
    m = _DMS.match(str(value))
    if m is None:
        raise ValueError(f'not an INEGI DMS coordinate: {value!r}')
    deg, minutes, seconds, hemi = int(m[1]), int(m[2]), float(m[3]), m[4]
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f'minutes/seconds out of range: {value!r}')
    out = deg + minutes / 60.0 + seconds / 3600.0
    if out > (90.0 if hemi in 'NS' else 180.0):
        raise ValueError(f'coordinate out of range: {value!r}')
    return -out if hemi in 'SW' else out


def _codes(values: Any) -> np.ndarray:
    """Integer-like INEGI codes (``'01\\t'``, ``1``, ``'4023'``) as floats; unparseable values are ``NaN``."""
    s = pd.Series(np.asarray(values, dtype=object).reshape(-1)).astype('string').str.strip()
    return pd.to_numeric(s, errors='coerce').to_numpy(dtype=np.float64)


def map_edr_age_bin(edad_codes: Any) -> np.ndarray:
    """INEGI EDR ``EDAD`` code to an :data:`AGE_BINS` index; ``-1`` for unknown or unsupported codes.

    Hours (``1001..1098``), days (``2001..2098``) and months (``3001..3098``) are bin 0;
    years ``4001..4125`` map to ``min((code - 4000) // 5, 17)``; ``4998`` (unspecified
    years) and anything else are ``-1``.
    """
    c = _codes(edad_codes)
    infant = ((c >= 1001) & (c <= 1098)) | ((c >= 2001) & (c <= 2098)) | ((c >= 3001) & (c <= 3098))
    years = (c >= 4001) & (c <= 4125)
    out = np.full(c.shape, -1, dtype=np.int64)
    out[infant] = 0
    out[years] = np.minimum((c[years].astype(np.int64) - 4000) // 5, len(AGE_BINS) - 1)
    return out


CAUSES = ('all_cause', 'all_cause_male', 'all_cause_female', 'ihd', 'stroke', 'lung_cancer', 'copd', 'diabetes',
          'breast_cancer_f', 'prostate_cancer_m', 'colorectal_cancer', 'external_accidents')
_CAUSE_RANGES = {'ihd': (('I20', 'I25'),), 'stroke': (('I60', 'I69'),), 'lung_cancer': (('C33', 'C34'),),
                 'copd': (('J40', 'J47'),), 'diabetes': (('E10', 'E14'),), 'breast_cancer_f': (('C50', 'C50'),),
                 'prostate_cancer_m': (('C61', 'C61'),), 'colorectal_cancer': (('C18', 'C21'),),
                 'external_accidents': (('V00', 'W99'), ('X00', 'X59'))}
CAUSE_SEX = {'all_cause_male': 'M', 'all_cause_female': 'F', 'breast_cancer_f': 'F', 'prostate_cancer_m': 'M'}
SEX_CODES = {'M': 1, 'F': 2}      # EDR SEXO: 1 male, 2 female, 9 unspecified


def classify_cie10_causes(causa_def: Any, sex: Any) -> dict[str, np.ndarray]:
    """Boolean masks per :data:`CAUSES` from 3-character CIE-10 prefixes and EDR ``SEXO`` codes.

    Accidents are ``V00-W99`` and ``X00-X59`` only (self-harm ``X60+`` and assault are
    excluded); breast is ``C50`` in females and prostate ``C61`` in males.
    """
    prefix = pd.Series(np.asarray(causa_def, dtype=object).reshape(-1)).astype('string').str.strip()
    prefix = prefix.str.upper().str[:3].fillna('')
    valid = prefix.str.fullmatch(r'[A-Z]\d\d').to_numpy(dtype=bool)
    p = prefix.to_numpy(dtype=object)
    s = _codes(sex)
    if s.shape != p.shape:
        raise ValueError('causa_def and sex are misaligned')
    male, female = s == SEX_CODES['M'], s == SEX_CODES['F']
    out = {'all_cause': np.ones(len(p), dtype=bool), 'all_cause_male': male, 'all_cause_female': female}
    for cause, ranges in _CAUSE_RANGES.items():
        hit = np.zeros(len(p), dtype=bool)
        for lo, hi in ranges:
            hit |= valid & (p >= lo) & (p <= hi)
        out[cause] = hit & {'F': female, 'M': male}.get(CAUSE_SEX.get(cause), True)
    return {c: out[c] for c in CAUSES}


# ---------------------------------------------------------------------------
# Covariates and guardrails
# ---------------------------------------------------------------------------

EDU_INDIG = ('mean_schooling', 'illiteracy_share', 'post_basic_ed_share', 'indigenous_lang_share', 'afromex_share')
DEMO_MIG = ('born_out_of_state_share', 'recent_migrant_share', 'female_share', 'age_65plus_share', 'age_0_14_share',
            'log_pop', 'urban_share', 'econ_active_share', 'unemployed_share')
HEALTH_AFFIL = ('social_security_share', 'imss_share', 'no_health_affil_share')
HOUSING_INFRA = ('dirt_floor_share', 'electricity_share', 'piped_water_share', 'drainage_share', 'internet_share',
                 'auto_share', 'persons_per_room')
PRIMARY_COVS = EDU_INDIG + DEMO_MIG + HEALTH_AFFIL + HOUSING_INFRA
# Municipal-total ITER ratios (numerator, denominator); dwelling shares use TVIVPARHAB (all inhabited private
# dwellings). mean_schooling, persons_per_room, log_pop and urban_share are handled directly.
_RATIOS = {
    'illiteracy_share': ('P15YM_AN', 'P_15YMAS'), 'post_basic_ed_share': ('P18YM_PB', 'P_18YMAS'),
    'indigenous_lang_share': ('P3YM_HLI', 'P_3YMAS'), 'afromex_share': ('POB_AFRO', 'POBTOT'),
    'born_out_of_state_share': ('PNACOE', 'POBTOT'), 'recent_migrant_share': ('PRESOE15', 'P_5YMAS'),
    'female_share': ('POBFEM', 'POBTOT'), 'age_65plus_share': ('POB65_MAS', 'POBTOT'),
    'age_0_14_share': ('POB0_14', 'POBTOT'), 'econ_active_share': ('PEA', 'P_12YMAS'),
    'unemployed_share': ('PDESOCUP', 'PEA'), 'social_security_share': ('PDER_SS', 'POBTOT'),
    'imss_share': ('PDER_IMSS', 'POBTOT'), 'no_health_affil_share': ('PSINDER', 'POBTOT'),
    'dirt_floor_share': ('VPH_PISOTI', 'TVIVPARHAB'), 'electricity_share': ('VPH_C_ELEC', 'TVIVPARHAB'),
    'piped_water_share': ('VPH_AGUADV', 'TVIVPARHAB'), 'drainage_share': ('VPH_DRENAJ', 'TVIVPARHAB'),
    'internet_share': ('VPH_INTER', 'TVIVPARHAB'), 'auto_share': ('VPH_AUTOM', 'TVIVPARHAB'),
}
FORBIDDEN_COVARIATES = frozenset({'pcon_disc', 'pcon_limi', 'pclim_pmen', 'psind_lim', 'age_cov'})   # lower case
FORBIDDEN_PREFIXES = ('asmr', 'deaths_', 'pcon_', 'pcdisc_', 'pclim_')
URBAN_LOCALITY_POP = 2500


def validate_mexico_spec(outcome_col: str, cov_cols: Iterable[str]) -> None:
    """Refuse a spec whose covariates hold the outcome, a duplicate, or a disability/health/mortality column.

    Names are compared after ``strip().lower()``, so ``'pcon_disc'``, ``' ASMR_IHD'`` and
    ``'Log_Pop'`` vs ``'log_pop'`` are caught.
    """
    covs = list(cov_cols)
    norm = [str(c).strip().lower() for c in covs]
    if str(outcome_col).strip().lower() in norm:
        raise ValueError(f'outcome {outcome_col!r} is listed as a covariate')
    hits = sorted(c for c, n in zip(covs, norm) if n in FORBIDDEN_COVARIATES or n.startswith(FORBIDDEN_PREFIXES))
    if hits:
        raise ValueError(f'disability/health/mortality columns {hits} are forbidden covariates')
    if len(set(norm)) != len(norm):
        raise ValueError('duplicate covariates')


def age_coverage(df: pd.DataFrame) -> pd.Series:
    """Denominator age completeness ``sum(AGE_BINS) / pop_total`` (outcome-blind)."""
    pop = pd.to_numeric(df['pop_total'], errors='coerce')
    return df[list(AGE_BINS)].apply(pd.to_numeric, errors='coerce').sum(axis=1) / pop.where(pop > 0)


# ---------------------------------------------------------------------------
# Panel construction
# ---------------------------------------------------------------------------

_EDR_COLUMNS = ('ENT_RESID', 'MUN_RESID', 'ANIO_OCUR', 'ANIO_REGIS', 'EDAD', 'SEXO', 'CAUSA_DEF')


def _upper_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=lambda c: str(c).replace('﻿', '').strip().upper())


def _iter_tables(iter_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Municipal-total rows (``LOC == 0``) and proper locality rows (``LOC`` not 0, 9998 or 9999)."""
    it = _upper_columns(iter_df)
    ent, mun, loc = (_codes(it[c]) for c in ('ENTIDAD', 'MUN', 'LOC'))
    if np.isnan(ent).any() or np.isnan(mun).any() or np.isnan(loc).any():
        raise ValueError('ITER ENTIDAD/MUN/LOC codes must be integers')
    it = it.assign(muni_id=[f'{int(e):02d}{int(m):03d}' for e, m in zip(ent, mun)])
    in_muni = (ent >= 1) & (ent <= 32) & (mun >= 1)
    totals = it[in_muni & (loc == 0)]
    if totals['muni_id'].duplicated().any():
        raise ValueError('ITER repeats a municipal-total row')
    return totals, it[in_muni & ~np.isin(loc, (0, 9998, 9999))]


def _locality_exposure(locs: pd.DataFrame) -> pd.DataFrame:
    """Per municipality: transform-before-aggregate ``P_IO2`` deficit, mean elevation, lat/lon, urban pop.

    Each populated locality with a finite ``ALTITUD`` becomes a deficit first; the municipal
    value is ``sum(pop * deficit) / sum(pop)`` (never the deficit of the mean elevation).
    """
    pop = pd.to_numeric(locs['POBTOT'], errors='coerce').to_numpy(dtype=np.float64)
    alt = pd.to_numeric(locs['ALTITUD'], errors='coerce').to_numpy(dtype=np.float64)
    lat = np.array([parse_inegi_dms(v) for v in locs['LATITUD']], dtype=np.float64)
    lon = np.array([parse_inegi_dms(v) for v in locs['LONGITUD']], dtype=np.float64)
    muni = locs['muni_id'].to_numpy(dtype=object)
    populated = np.isfinite(pop) & (pop > 0)
    z = populated & np.isfinite(alt)
    xy = populated & np.isfinite(lat) & np.isfinite(lon)
    urban = populated & (pop >= URBAN_LOCALITY_POP)
    deficit = np.zeros_like(alt)
    deficit[z] = elevation_m_to_pio2_deficit_mmhg(alt[z])        # transform first, per locality
    w = lambda m, v=1.0: np.where(m, pop * v, 0.0)  # noqa: E731
    g = pd.DataFrame({'muni_id': muni, 'z_pop': w(z), 'pd': w(z, deficit), 'pz': w(z, np.nan_to_num(alt)),
                      'xy_pop': w(xy), 'plat': w(xy, np.nan_to_num(lat)), 'plon': w(xy, np.nan_to_num(lon)),
                      'urban_pop': w(urban), 'n_localities': z.astype(int)})[populated].groupby('muni_id').sum()
    z_pop = g['z_pop'].where(g['z_pop'] > 0)
    xy_pop = g['xy_pop'].where(g['xy_pop'] > 0)
    return pd.DataFrame({EXPOSURE_COL: g['pd'] / z_pop, 'elevation_mean_m': g['pz'] / z_pop,
                         'lat': g['plat'] / xy_pop, 'lon': g['plon'] / xy_pop, 'exposure_pop': g['z_pop'],
                         'urban_pop': g['urban_pop'], 'n_localities': g['n_localities']})


def _edr_records(edr_frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for frame in edr_frames:
        f = _upper_columns(frame)
        missing = [c for c in _EDR_COLUMNS if c not in f.columns]
        if missing:
            raise ValueError(f'EDR frame is missing columns {missing}')
        parts.append(f[list(_EDR_COLUMNS)])
    if not parts:
        raise ValueError('no EDR frames supplied')
    return pd.concat(parts, ignore_index=True)


def _age_sex_counts(muni_idx: np.ndarray, age_bin: np.ndarray, masks: Mapping[str, np.ndarray],
                    n_munis: int) -> dict[str, np.ndarray]:
    known = age_bin >= 0
    k = len(AGE_BINS)
    return {c: np.bincount(muni_idx[m & known] * k + age_bin[m & known], minlength=n_munis * k).reshape(n_munis, k)
            for c, m in masks.items()}


def build_municipality_panel(
    iter_df: pd.DataFrame, edr_frames: Iterable[pd.DataFrame], *, occurrence_years: tuple[int, int] = (2015, 2019),
    max_lag: int = 2, sensitivity_years: tuple[int, int] | None = (2018, 2019),
    min_weight_coverage: float = 0.90,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Municipal panel (exposure, 24 covariates, age bins, ``asmr_*`` / ``deaths_*``) and an audit dict.

    Deaths are kept when ``occurrence_years[0] <= occ <= occurrence_years[1]`` and
    ``occ <= reg <= occ + max_lag``, assigned by residence, and counted only with a known
    age bin. Unknown or foreign residence (``ENT_RESID`` in 33-35 or 99, ``MUN_RESID`` 999)
    and domestic codes absent from the ITER are reported, never reassigned.
    ``sensitivity_years`` adds ``asmrYYYY_*`` columns (e.g. ``asmr1819_*``) from the same
    deaths restricted to that occurrence window.
    """
    y0, y1 = (int(v) for v in occurrence_years)
    if not (y0 <= y1 and int(max_lag) == max_lag and max_lag >= 0):
        raise ValueError('occurrence_years must be ordered and max_lag a nonnegative integer')
    windows = {'asmr_': (y0, y1)}
    if sensitivity_years is not None:
        s0, s1 = (int(v) for v in sensitivity_years)
        if not (y0 <= s0 <= s1 <= y1):
            raise ValueError('sensitivity_years must lie inside occurrence_years')
        windows[f'asmr{s0 % 100:02d}{s1 % 100:02d}_'] = (s0, s1)

    totals, locs = _iter_tables(iter_df)
    num = lambda c: pd.to_numeric(totals[c], errors='coerce').to_numpy(dtype=np.float64)  # noqa: E731
    pop_total = num('POBTOT')
    cols = {'muni_id': totals['muni_id'].to_numpy(), 'state_id': totals['muni_id'].str[:2].to_numpy(),
            'pop_total': pop_total, 'pop_male': num('POBMAS'), 'pop_female': num('POBFEM')}
    cols.update({out: totals[src].to_numpy() for out, src in (('state_name', 'NOM_ENT'), ('muni_name', 'NOM_MUN'))
                 if src in totals.columns})
    cols.update({f'{b}{sfx}': num(f'{b}{sfx}') for b in AGE_BINS for sfx in ('', '_M', '_F')})
    with np.errstate(invalid='ignore', divide='ignore'):
        cols.update({name: num(n) / np.where(num(d) > 0, num(d), np.nan) for name, (n, d) in _RATIOS.items()})
        cols['log_pop'] = np.log(np.where(pop_total > 0, pop_total, np.nan))
    cols['mean_schooling'], cols['persons_per_room'] = num('GRAPROES'), num('PRO_OCUP_C')
    panel = pd.DataFrame(cols).join(_locality_exposure(locs), on='muni_id')
    panel['urban_share'] = panel.pop('urban_pop').fillna(0.0) / panel['pop_total']
    panel['exposure_pop_share'] = panel.pop('exposure_pop').fillna(0.0) / panel['pop_total']
    panel['n_localities'] = panel['n_localities'].fillna(0).astype(int)
    panel['age_cov'] = age_coverage(panel)

    edr = _edr_records(edr_frames)
    occ, reg = _codes(edr['ANIO_OCUR']), _codes(edr['ANIO_REGIS'])
    ent, mun = _codes(edr['ENT_RESID']), _codes(edr['MUN_RESID'])
    occ_known = np.isfinite(occ) & (occ != 9999)
    in_years = occ_known & (occ >= y0) & (occ <= y1)
    kept = in_years & (reg >= occ) & (reg <= occ + max_lag)
    with np.errstate(invalid='ignore'):     # NaN codes compare False and fall into the unknown class
        unknown_res = ~((ent >= 1) & (ent <= 32) & (mun >= 1) & (mun < 999))   # 33-35 foreign, 99 / *999 unknown
    key = np.where(unknown_res, -1, np.nan_to_num(ent) * 1000 + np.nan_to_num(mun)).astype(np.int64)
    muni_idx = pd.Index(panel['muni_id'].astype(int)).get_indexer(key)
    domestic = kept & ~unknown_res
    matched = domestic & (muni_idx >= 0)
    unmatched = pd.Series(key[domestic & (muni_idx < 0)]).map('{:05d}'.format).value_counts().sort_index()
    age_bin = map_edr_age_bin(edr['EDAD'])
    masks = classify_cie10_causes(edr['CAUSA_DEF'], edr['SEXO'])

    n = len(panel)
    pops = {sex: panel[[f'{b}{suffix}' for b in AGE_BINS]].to_numpy(dtype=np.float64)
            for sex, suffix in (('B', ''), ('M', '_M'), ('F', '_F'))}
    pops = {k: np.where(np.isfinite(v), v, 0.0) for k, v in pops.items()}
    outcomes = {}
    for prefix, (w0, w1) in windows.items():
        rows = matched & (occ >= w0) & (occ <= w1)
        counts = _age_sex_counts(muni_idx[rows], age_bin[rows], {c: m[rows] for c, m in masks.items()}, n)
        for cause in CAUSES:
            outcomes[f'{prefix}{cause}'] = compute_direct_who_asmr(
                counts[cause], pops[CAUSE_SEX.get(cause, 'B')], years=w1 - w0 + 1,
                min_weight_coverage=min_weight_coverage)
            if prefix == 'asmr_':
                outcomes[f'deaths_{cause}'] = counts[cause].sum(axis=1)
    panel = pd.concat([panel, pd.DataFrame(outcomes, index=panel.index)], axis=1)

    audit = dict(
        LABELS, occurrence_years=[y0, y1], max_lag=int(max_lag), windows={k: list(v) for k, v in windows.items()},
        n_records=int(len(edr)), n_unknown_occurrence_year=int((~occ_known).sum()),
        n_outside_occurrence_years=int((occ_known & ~in_years).sum()),
        n_outside_lag_window=int((in_years & ~kept).sum()), n_kept=int(kept.sum()),
        n_unknown_or_foreign_residence=int((kept & unknown_res).sum()),
        n_unmatched_domestic=int(unmatched.sum()), unmatched_domestic_munis={str(k): int(v) for k, v in
                                                                             unmatched.items()},
        n_matched=int(matched.sum()), n_unknown_age=int((matched & (age_bin < 0)).sum()),
        n_unknown_sex=int((matched & ~np.isin(_codes(edr['SEXO']), (1, 2))).sum()),
        n_age_known_deaths=int(panel['deaths_all_cause'].sum()), n_munis=int(n),
        n_munis_without_exposure=int(panel[EXPOSURE_COL].isna().sum()),
        exposure_population_share=float(panel['exposure_pop_share'].mul(panel['pop_total']).sum()
                                        / panel['pop_total'].sum()),
        n_munis_age_cov_below_min=int((panel['age_cov'] < MIN_AGE_COVERAGE).sum()))
    return panel, audit


# ---------------------------------------------------------------------------
# Specs and runner
# ---------------------------------------------------------------------------

class MexicoSpec(NamedTuple):
    name: str
    outcome: str
    covariates: tuple[str, ...] = PRIMARY_COVS
    delta: float = 5.0
    bin_width: float = 3.0
    caliper: float = 3.0
    min_pop: int = 2000
    min_age_cov: float = MIN_AGE_COVERAGE
    run_null: bool = False


_PRIMARY_NULL = ('all_cause', 'ihd', 'stroke', 'lung_cancer', 'copd', 'diabetes', 'breast_cancer_f',
                 'prostate_cancer_m', 'colorectal_cancer', 'external_accidents')
_NEGCTRL = {'breast_cancer_f': 'breast_negctrl', 'prostate_cancer_m': 'prostate_negctrl',
            'colorectal_cancer': 'colorectal_negctrl', 'external_accidents': 'external_negctrl'}
_SENS = ('all_cause', 'ihd', 'stroke', 'lung_cancer', 'copd', 'diabetes')
MEXICO_SPECS = (
    tuple(MexicoSpec(f'{_NEGCTRL.get(c, c)}_d5_c3', f'asmr_{c}', run_null=c in _PRIMARY_NULL) for c in CAUSES)
    + tuple(MexicoSpec(f'{c}_d2_c2', f'asmr_{c}', delta=2.0, bin_width=2.0, caliper=2.0, run_null=c == 'all_cause')
            for c in _SENS)
    + tuple(MexicoSpec(f'{c}_1819_d5_c3', f'asmr1819_{c}') for c in _SENS if c != 'stroke')
    + (MexicoSpec('all_cause_drop_health', 'asmr_all_cause', EDU_INDIG + DEMO_MIG + HOUSING_INFRA),
       MexicoSpec('all_cause_drop_housing', 'asmr_all_cause', EDU_INDIG + DEMO_MIG + HEALTH_AFFIL),
       MexicoSpec('all_cause_drop_edu_indig', 'asmr_all_cause', DEMO_MIG + HEALTH_AFFIL + HOUSING_INFRA),
       MexicoSpec('all_cause_all2466_d5_c3', 'asmr_all_cause', min_pop=0))
)


def run_mexico_spec(
    df: pd.DataFrame, spec: MexicoSpec, *, q_learners: Sequence[QLearner], g_learners: Sequence[GLearner],
    null_learners: tuple[Sequence[QLearner], Sequence[GLearner]] | None = None,
    combos: Sequence[tuple[str, str, str]] = DEFAULT_COMBOS, n_splits: int = 5, null_seed: int = NULL_SEED,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Outcome-blind eligibility (``pop_total >= min_pop``, ``age_cov >= min_age_cov``), support, fit and score."""
    validate_mexico_spec(spec.outcome, spec.covariates)
    needed = [spec.outcome, EXPOSURE_COL, 'muni_id', 'state_id', 'pop_total', 'lat', 'lon', *AGE_BINS,
              *spec.covariates]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f'panel is missing columns {missing}')
    pop = pd.to_numeric(df['pop_total'], errors='coerce')
    big_enough = pop >= spec.min_pop
    eligible = big_enough & (age_coverage(df) >= spec.min_age_cov)     # outcome-blind: never reads the outcome
    y_all = pd.to_numeric(df[spec.outcome], errors='coerce').to_numpy(dtype=np.float64)
    a_all = pd.to_numeric(df[EXPOSURE_COL], errors='coerce').to_numpy(dtype=np.float64)
    rows = eligible.to_numpy(dtype=bool) & np.isfinite(y_all) & np.isfinite(a_all)
    sub = df[rows]
    a, y = a_all[rows], y_all[rows]
    X = sub[list(spec.covariates)].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
    munis = sub['muni_id'].astype(str).to_numpy()
    states = sub['state_id'].astype(str).to_numpy()
    locs = {m: (float(la), float(lo)) for m, la, lo in zip(munis, sub['lat'], sub['lon'])
            if np.isfinite(la) and np.isfinite(lo)}
    support = compute_within_state_support(a, X, states, delta=spec.delta, bin_width=spec.bin_width,
                                           min_bin_tracts=2, caliper=spec.caliper)
    data = WithinStateInputs(ids=munis.copy(), a=a, y=y, X=X, counties=munis, states=states,
                             target=support.supported, moved=support.moved)
    out = run_within_state(data, delta=spec.delta, county_locs=locs, q_learners=q_learners, g_learners=g_learners,
                           null_learners=null_learners if spec.run_null else None, combos=combos,
                           n_splits=n_splits, null_seed=null_seed, log=log)
    return dict(LABELS, spec=spec._asdict(), n_panel=int(len(df)),
                n_excluded_min_pop=int((~big_enough).sum()), n_excluded_age_cov=int((big_enough & ~eligible).sum()),
                n_input=int(rows.sum()), n_targets=support.n_targets, n_movers=support.n_movers,
                n_states=int(len(np.unique(states[support.supported]))),
                delivered_shift_mmhg=float(out['delivered_shift']), results=out['results'], folds=out['folds'],
                platt=out['platt'])


def _fmt(v: float | None, spec: str = '+.3f') -> str:
    return 'n/a' if v is None or not np.isfinite(v) else format(v, spec)


def format_mexico_markdown(runs: Sequence[Mapping[str, Any]]) -> str:
    """Per-mmHg one-step with state ``CR1 + t`` interval, CV-TMLE, leave-one-state-out range and RV."""
    lines = ['# Exploratory Mexico municipal mortality (INEGI EDR 2015-2019, lag <= 2, x INEGI 2020 ITER)', '',
             f'**{EXPLORATORY_NOTE}** Owner authorization: {OWNER_AUTHORIZATION}. Direct WHO 2000-2025 ASMR '
             'per 100,000 person-years; effects per mmHg of delivered P_IO2 deficit shift.', '',
             '| Spec | Model | n (age_cov excl.) | Targets / movers (states) | One-step /mmHg | SE state CR1 | '
             'CI95 state CR1-t | CV-TMLE /mmHg | LOO-state range | RV_q1 | max r_a / ESS% |',
             '|---|---|---|---|---:|---:|---|---:|---|---:|---|']
    for run in runs:
        for label, r in run['results'].items():
            o, loo, rv = r['one_step'], r.get('loo_state'), r.get('confounding_bounds') or {}
            ci = o.get('ci95_state_cr1_t_per_mmhg')
            ci_s = 'n/a' if ci is None else f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'
            loo_s = 'n/a' if loo is None else f"[{loo['min_loo_per_mmhg']:+.3f}, {loo['max_loo_per_mmhg']:+.3f}]"
            lines.append(
                f"| `{run['spec']['name']}` | `{label}` | {run['n_input']} ({run['n_excluded_age_cov']}) | "
                f"{run['n_targets']} / {run['n_movers']} ({run['n_states']}) | {o['per_mmhg']:+.3f} | "
                f"{_fmt(o.get('se_state_cr1_per_mmhg'), '.3f')} | "
                f"{ci_s} | "
                f"{_fmt(r['cv_tmle'].get('cv_tmle_per_mmhg'))} | "
                f"{loo_s} | "
                f"{_fmt(rv.get('rv_q1'), '.3f')} | {r['max_r_a']:.1f} / {r['landing_ess_pct']:.1f} |")
    return '\n'.join(lines) + '\n'

