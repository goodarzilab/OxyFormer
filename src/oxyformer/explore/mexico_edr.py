"""Exploratory Mexico municipal mortality (INEGI EDR 2015-2019 x CONAPO / INEGI 2020 Census ITER).

Exploratory; certifies no release criterion.

Owner authorization 2026-12-02 ("Yes, go for it"): the public INEGI 2020 Census ITER
(``iter_00_cpv2020_csv.zip``) replaced the CONAPO denominator, then HTTP 403. Milestone D
(audit 2026-12-03): the public CONAPO 1990-2040 annual municipal age-sex projections
(``00_Republica_mexicana.zip``) are read without ``openpyxl``
(:func:`load_conapo_annual_denominators`) and, when passed as ``denominators_df``, give
exact annual person-years per sex x age bin; ``5 x ITER 2020`` stays the fallback and the
``asmriter_*`` sensitivity. COPD is the WHO definition ``J40-J44``; ``clrd`` keeps the
chronic lower respiratory diseases ``J40-J47``; ``R00-R99`` ill-defined deaths give the
municipal ``ill_defined_share`` cause-coding diagnostic. The exposure is
the population-weighted municipal ``P_IO2`` deficit, transformed per locality before
aggregation (:func:`oxyformer.explore.anchors.elevation_m_to_pio2_deficit_mmhg`, US
Standard Atmosphere 1976). Outcomes are direct WHO 2000-2025 World Standard Population
age-standardized mortality rates per 100,000 person-years (18 five-year bins) from EDR
deaths by *residence* (``ENT_RESID + MUN_RESID``), occurrence years 2015-2019, registered
within ``occ <= reg <= occ + 2``. Covariates are 24 baseline census shares (plus the optional
municipal co-exposures :data:`CO_EXPOSURE_COVS`); disability, health-status and mortality
columns are refused (:func:`validate_mexico_spec`). Every spec reuses
:func:`oxyformer.explore.within_state.run_within_state` (state fixed effects,
whole-municipality folds, inner-fold Platt ``g``, the outcome-blind ratio gate, Conley and
design-based state ``CR1 + t``, diagnostic CV-TMLE, leave-one-state-out, DML/Riesz OVB bounds,
multi-seed permutation nulls). Municipalities whose census age bins cover less than 95% of
``POBTOT`` are excluded before any outcome is read.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import io
import math
from pathlib import Path
import re
from typing import Any, NamedTuple
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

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


CAUSES = ('all_cause', 'all_cause_male', 'all_cause_female', 'ihd', 'stroke', 'lung_cancer', 'copd', 'clrd',
          'diabetes', 'breast_cancer_f', 'prostate_cancer_m', 'colorectal_cancer', 'external_accidents', 'r00_r99')
# copd: WHO COPD J40-J44 (primary); clrd: chronic lower respiratory diseases J40-J47 (adds asthma J45-J46 and
# bronchiectasis J47); r00_r99: symptoms, signs and ill-defined conditions (cause-coding diagnostic only).
_CAUSE_RANGES = {'ihd': (('I20', 'I25'),), 'stroke': (('I60', 'I69'),), 'lung_cancer': (('C33', 'C34'),),
                 'copd': (('J40', 'J44'),), 'clrd': (('J40', 'J47'),), 'diabetes': (('E10', 'E14'),),
                 'breast_cancer_f': (('C50', 'C50'),), 'prostate_cancer_m': (('C61', 'C61'),),
                 'colorectal_cancer': (('C18', 'C21'),), 'external_accidents': (('V00', 'W99'), ('X00', 'X59')),
                 'r00_r99': (('R00', 'R99'),)}
DIAGNOSTIC_CAUSES = ('r00_r99',)
CAUSE_SEX = {'all_cause_male': 'M', 'all_cause_female': 'F', 'breast_cancer_f': 'F', 'prostate_cancer_m': 'M'}
SEX_CODES = {'M': 1, 'F': 2}      # EDR SEXO: 1 male, 2 female, 9 unspecified


def classify_cie10_causes(causa_def: Any, sex: Any) -> dict[str, np.ndarray]:
    """Boolean masks per :data:`CAUSES` from 3-character CIE-10 prefixes and EDR ``SEXO`` codes.

    Accidents are ``V00-W99`` and ``X00-X59`` only (self-harm ``X60+`` and assault are
    excluded); breast is ``C50`` in females and prostate ``C61`` in males. ``copd`` is the WHO
    ``J40-J44`` definition and ``clrd`` the broader ``J40-J47``; ``r00_r99`` marks ill-defined
    causes.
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
# Optional municipal co-exposures (audit Part ii): household biomass cooking fuel (INEGI 2015 Intercensal / 2020
# extended questionnaire), CHELSA v2.1 temperature and WashU ACAG V6.GL.03 satellite PM2.5. Attached with
# :func:`attach_co_exposures`; they pass validate_mexico_spec like any baseline covariate.
CO_EXPOSURE_COVS = ('biomass_fuel_share', 'temp_c', 'pm25_ugm3')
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
FORBIDDEN_COVARIATES = frozenset({'pcon_disc', 'pcon_limi', 'pclim_pmen', 'psind_lim', 'age_cov',
                                  'ill_defined_share'})   # lower case
FORBIDDEN_PREFIXES = ('asmr', 'deaths_', 'pcon_', 'pcdisc_', 'pclim_')
URBAN_LOCALITY_POP = 2500


def validate_mexico_spec(outcome_col: str, cov_cols: Iterable[str]) -> None:
    """Refuse a spec whose covariates hold the outcome, a duplicate, or a disability/health/mortality column.

    Names are compared after ``strip().lower()``, so ``'pcon_disc'``, ``' ASMR_IHD'`` and
    ``'Log_Pop'`` vs ``'log_pop'`` are caught. The municipal co-exposures
    :data:`CO_EXPOSURE_COVS` (biomass fuel, temperature, PM2.5) are ordinary covariates and pass.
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
# CONAPO annual municipal denominators (pure standard library xlsx reader)
# ---------------------------------------------------------------------------

CONAPO_MEMBER = '00_Republica_mexicana/1_Grupo_Quinq_00_RM.xlsx'
CONAPO_SEXES = {'HOMBRES': 'M', 'MUJERES': 'F'}
_XLSX_MAIN = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
_XLSX_DOC_REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
_XLSX_PKG_REL = '{http://schemas.openxmlformats.org/package/2006/relationships}'
_CONAPO_AGE = re.compile(r'^POB_(\d{1,3})_(\d{1,3}|MM)$')
_CELL_REF = re.compile(r'^([A-Z]+)\d*$')


def _ascii_upper(text: Any) -> str:
    return unicodedata.normalize('NFKD', str(text)).encode('ascii', 'ignore').decode('ascii').strip().upper()


def _xlsx_column(ref: str) -> int:
    """Zero-based column index of a cell reference such as ``'AB12'``."""
    m = _CELL_REF.match(ref or '')
    if m is None:
        raise ValueError(f'malformed xlsx cell reference {ref!r}')
    index = 0
    for ch in m[1]:
        index = index * 26 + ord(ch) - ord('A') + 1
    return index - 1


def _xlsx_first_sheet_rows(book: zipfile.ZipFile) -> Iterable[list[Any]]:
    """Cell values of the workbook's first sheet, one list per row, streamed with ``iterparse``.

    Shared strings, inline strings and numbers (kept as their text) are supported; empty
    cells are ``None``. Only ``zipfile`` and ``xml.etree.ElementTree`` are used.
    """
    names = set(book.namelist())
    shared: list[str] = []
    if 'xl/sharedStrings.xml' in names:
        for _, el in ET.iterparse(book.open('xl/sharedStrings.xml')):
            if el.tag == _XLSX_MAIN + 'si':
                shared.append(''.join(t.text or '' for t in el.iter(_XLSX_MAIN + 't')))
                el.clear()
    sheet = 'xl/worksheets/sheet1.xml'
    if 'xl/workbook.xml' in names and 'xl/_rels/workbook.xml.rels' in names:
        first = ET.fromstring(book.read('xl/workbook.xml')).find(f'{_XLSX_MAIN}sheets/{_XLSX_MAIN}sheet')
        rels = {r.get('Id'): r.get('Target') for r in ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))
                if r.tag == _XLSX_PKG_REL + 'Relationship'}
        target = rels.get(first.get(_XLSX_DOC_REL + 'id')) if first is not None else None
        if target:
            sheet = target.lstrip('/') if target.startswith('/xl/') else f'xl/{target}'
    if sheet not in names:
        raise ValueError(f'xlsx workbook has no worksheet {sheet}')
    for _, el in ET.iterparse(book.open(sheet)):
        if el.tag != _XLSX_MAIN + 'row':
            continue
        cells: dict[int, Any] = {}
        for c in el.iter(_XLSX_MAIN + 'c'):
            kind, v = c.get('t'), c.find(_XLSX_MAIN + 'v')
            if kind == 'inlineStr':
                value = ''.join(t.text or '' for t in c.iter(_XLSX_MAIN + 't'))
            elif v is None or v.text is None:
                value = None
            elif kind == 's':
                value = shared[int(v.text)]
            else:
                value = v.text
            cells[_xlsx_column(c.get('r'))] = value
        el.clear()
        yield [cells.get(i) for i in range(max(cells) + 1)] if cells else []


def _open_conapo_workbook(zip_path: str | Path, member: str) -> zipfile.ZipFile:
    with zipfile.ZipFile(zip_path) as outer:
        names = outer.namelist()
        if 'xl/workbook.xml' in names:             # the xlsx itself
            return zipfile.ZipFile(zip_path)
        base = member.rsplit('/', 1)[-1]
        hits = [n for n in names if n == member] or [n for n in names if n.rsplit('/', 1)[-1] == base]
        if len(hits) != 1:
            raise ValueError(f'{zip_path}: expected one {member!r}, found {hits}')
        return zipfile.ZipFile(io.BytesIO(outer.read(hits[0])))


def load_conapo_annual_populations(zip_path: str | Path, years: tuple[int, int] | None = None, *,
                                   member: str = CONAPO_MEMBER) -> pd.DataFrame:
    """Annual CONAPO 1990-2040 municipal midyear populations by sex and 18 five-year age bins (long form).

    Reads ``00_Republica_mexicana/1_Grupo_Quinq_00_RM.xlsx`` inside ``00_Republica_mexicana.zip``
    (or that xlsx directly) with ``zipfile`` + ``xml.etree.ElementTree`` only (no ``openpyxl``):
    columns ``CLAVE`` (5-digit municipality key), ``SEXO`` (``HOMBRES`` / ``MUJERES``), ``AÑO``
    and ``POB_00_04 .. POB_85_mm``. Rows outside ``years`` (inclusive) or of another sex label
    are skipped. Returns ``muni_id``, ``year``, ``sex`` (``'M'`` / ``'F'``) and the
    :data:`AGE_BINS` columns; a repeated ``(muni_id, year, sex)`` raises ``ValueError``.
    """
    rows = _xlsx_first_sheet_rows(_open_conapo_workbook(zip_path, member))
    header = [_ascii_upper(h) if h is not None else '' for h in next(iter(rows), [])]
    try:
        i_clave, i_sexo = header.index('CLAVE'), header.index('SEXO')
        i_year = next(header.index(h) for h in ('ANO', 'ANIO', 'YEAR') if h in header)
    except (ValueError, StopIteration) as exc:
        raise ValueError(f'CONAPO sheet lacks CLAVE / SEXO / ANO columns: {header[:10]}') from exc
    ages: dict[int, int] = {}
    for j, h in enumerate(header):
        m = _CONAPO_AGE.match(h)
        if m:
            ages[min(int(m[1]) // 5, len(AGE_BINS) - 1)] = j
    if sorted(ages) != list(range(len(AGE_BINS))):
        raise ValueError(f'CONAPO sheet lacks the 18 five-year age columns POB_00_04 .. POB_85_mm: {header}')
    y0, y1 = (None, None) if years is None else (int(years[0]), int(years[1]))
    out = []
    for row in rows:
        if len(row) <= max(i_clave, i_sexo, i_year) or row[i_clave] is None:
            continue
        sex = CONAPO_SEXES.get(_ascii_upper(row[i_sexo]))
        year = int(float(row[i_year]))
        if sex is None or (y0 is not None and not y0 <= year <= y1):
            continue
        values = [float(row[ages[k]]) if ages[k] < len(row) and row[ages[k]] not in (None, '') else math.nan
                  for k in range(len(AGE_BINS))]
        out.append([f'{int(float(row[i_clave])):05d}', year, sex, *values])
    df = pd.DataFrame(out, columns=['muni_id', 'year', 'sex', *AGE_BINS])
    dup = df.duplicated(['muni_id', 'year', 'sex'])
    if dup.any():
        raise ValueError(f'CONAPO repeats (muni, year, sex) rows, e.g. {df.loc[dup].head(3).values.tolist()}')
    return df


def load_conapo_annual_denominators(zip_path: str | Path, years: tuple[int, int] = (2015, 2019), *,
                                    member: str = CONAPO_MEMBER) -> pd.DataFrame:
    """Exact annual person-years per municipality, sex and age bin summed over ``years`` (inclusive).

    One row per ``muni_id`` with ``year_start``, ``year_end``, ``n_years`` and person-years in
    the ITER-style columns ``{bin}`` (both sexes), ``{bin}_M`` and ``{bin}_F``. Every sex x age-bin
    sum needs all ``n_years`` annual values (``min_count=n_years``): a municipality missing a
    year, a sex or a single annual age-bin cell is marked ``complete=False`` and all its
    person-years are ``NaN`` (no rate is ever formed on a partial window). Pass the result (or a list, one per
    occurrence window) to :func:`build_municipality_panel` as ``denominators_df``.
    """
    y0, y1 = int(years[0]), int(years[1])
    if not y0 <= y1:
        raise ValueError('years must be ordered')
    long = load_conapo_annual_populations(zip_path, (y0, y1), member=member)
    n_years = y1 - y0 + 1
    parts = {}
    for sex, suffix in (('M', '_M'), ('F', '_F')):
        sub = long[long['sex'] == sex]
        parts[suffix] = sub.groupby('muni_id')[list(AGE_BINS)].sum(min_count=n_years)
        parts[suffix + 'n'] = sub.groupby('muni_id')['year'].nunique()
    munis = sorted(set(parts['_M'].index) | set(parts['_F'].index))
    out = pd.DataFrame({'muni_id': munis})
    complete = np.ones(len(munis), dtype=bool)
    for suffix in ('_M', '_F'):
        complete &= parts[suffix + 'n'].reindex(munis).fillna(0).to_numpy() == n_years
    for suffix in ('_M', '_F'):
        block = parts[suffix].reindex(munis).to_numpy(dtype=np.float64)
        complete &= np.isfinite(block).all(axis=1)
        for k, b in enumerate(AGE_BINS):
            out[f'{b}{suffix}'] = block[:, k]
    for b in AGE_BINS:
        out[b] = out[f'{b}_M'] + out[f'{b}_F']
    bins = [f'{b}{s}' for b in AGE_BINS for s in ('', '_M', '_F')]
    out.loc[~complete, bins] = np.nan
    out.insert(1, 'year_start', y0)
    out.insert(2, 'year_end', y1)
    out.insert(3, 'n_years', n_years)
    out['complete'] = complete
    out['pop_py_total'] = out[list(AGE_BINS)].sum(axis=1, min_count=len(AGE_BINS))
    return out


def _muni_keys(values: Any, what: str) -> pd.Series:
    """5-digit municipality keys from ints, integral floats or text (``1001``, ``1001.0``, ``'1001.0'``, ``'01001'``).

    A missing, non-integral or out-of-range key raises ``ValueError`` rather than failing to join.
    """
    raw = pd.Series(np.asarray(values, dtype=object).reshape(-1))
    numbers = pd.to_numeric(raw.astype('string').str.strip(), errors='coerce').to_numpy(dtype=np.float64)
    with np.errstate(invalid='ignore'):
        bad = ~np.isfinite(numbers) | (numbers != np.round(numbers)) | (numbers < 1) | (numbers > 99999)
    if bad.any():
        raise ValueError(f'{what}: missing or non-integral municipality keys {raw[bad].head(3).tolist()}')
    return pd.Series([f'{int(v):05d}' for v in numbers], dtype=object)


def _window_denominators(denominators_df: Any, windows: Mapping[str, tuple[int, int]],
                         muni_ids: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
    """Per occurrence window, person-year arrays ``{'B', 'M', 'F'}`` aligned with ``muni_ids``."""
    frames = [denominators_df] if isinstance(denominators_df, pd.DataFrame) else list(denominators_df)
    by_window = {}
    for f in frames:
        missing = [c for c in ('muni_id', 'year_start', 'year_end', *AGE_BINS) if c not in f.columns]
        if missing:
            raise ValueError(f'denominators_df is missing columns {missing}')
        span = {(int(a), int(b)) for a, b in zip(f['year_start'], f['year_end'])}
        if len(span) != 1:
            raise ValueError('each denominators_df frame must cover exactly one window')
        keys = _muni_keys(f['muni_id'], 'denominators_df')
        if keys.duplicated().any():
            raise ValueError('denominators_df repeats a municipality within one window')
        by_window[span.pop()] = f.set_index(pd.Index(keys.to_numpy(), name='muni_key'))
    out = {}
    for prefix, window in windows.items():
        if tuple(window) not in by_window:
            raise ValueError(f'denominators_df covers windows {sorted(by_window)}; window {tuple(window)} needs '
                             'its own load_conapo_annual_denominators(..., years=window) frame '
                             '(or sensitivity_years=None)')
        f = by_window[tuple(window)].reindex(list(muni_ids))
        out[prefix] = {sex: f[[f'{b}{suffix}' for b in AGE_BINS]].to_numpy(dtype=np.float64)
                       for sex, suffix in (('B', ''), ('M', '_M'), ('F', '_F'))}
    return out


def attach_co_exposures(panel: pd.DataFrame, co_exposures: pd.DataFrame) -> pd.DataFrame:
    """Left-join municipal co-exposures (any of :data:`CO_EXPOSURE_COVS`) on ``muni_id``.

    Only the named co-exposure columns are taken. ``muni_id`` in *both* frames may be an
    integer, an integral float or text (``1001``, ``1001.0``, ``'1001.0'``, ``'01001'``); both are
    normalised to the 5-digit key, so the returned panel's ``muni_id`` is ``'01001'`` and keeps the
    panel's rows, order and index. A repeated co-exposure ``muni_id``, a missing or non-integral
    key in either frame, or a column that is not a co-exposure raises ``ValueError``. Missing
    municipalities stay ``NaN``.
    """
    if 'muni_id' not in co_exposures.columns:
        raise ValueError('co_exposures needs a muni_id column')
    extra = [c for c in co_exposures.columns if c != 'muni_id']
    unknown = sorted(set(extra) - set(CO_EXPOSURE_COVS))
    if unknown:
        raise ValueError(f'co_exposures columns {unknown} are not approved co-exposures {CO_EXPOSURE_COVS}')
    co = co_exposures.assign(muni_id=_muni_keys(co_exposures['muni_id'], 'co_exposures').to_numpy())
    if co['muni_id'].duplicated().any():
        raise ValueError('co_exposures repeats a municipality')
    validate_mexico_spec('asmr_all_cause', extra)
    keys = _muni_keys(panel['muni_id'], 'panel').to_numpy()
    table = co.set_index('muni_id')
    out = panel.drop(columns=[c for c in extra if c in panel.columns]).copy()
    out['muni_id'] = keys
    for col in extra:
        out[col] = table[col].reindex(keys).to_numpy()
    return out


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
    min_weight_coverage: float = 0.90, denominators_df: pd.DataFrame | Sequence[pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Municipal panel (exposure, 24 covariates, age bins, ``asmr_*`` / ``deaths_*``) and an audit dict.

    Deaths are kept when ``occurrence_years[0] <= occ <= occurrence_years[1]`` and
    ``occ <= reg <= occ + max_lag``, assigned by residence, and counted only with a known
    age bin. Unknown or foreign residence (``ENT_RESID`` in 33-35 or 99, ``MUN_RESID`` 999)
    and domestic codes absent from the ITER are reported, never reassigned.
    ``sensitivity_years`` adds ``asmrYYYY_*`` columns (e.g. ``asmr1819_*``) from the same
    deaths restricted to that occurrence window.

    Denominators. ``denominators_df`` (one :func:`load_conapo_annual_denominators` frame per
    occurrence window, or a list of them) gives exact CONAPO annual person-years per sex x
    age bin; each ``asmr*`` rate is then ``deaths / person-years`` and the ITER-based main
    window is kept as the ``asmriter_*`` sensitivity. Without it (``None``) the rates use
    the fixed 2020 ITER population times the window length, as before.

    Cause-coding diagnostic. ``deaths_all_matched`` counts every matched death of the main
    window and ``deaths_r00_r99`` its ``R00-R99`` deaths, *including* deaths of unknown age
    (an ill-defined certificate often lacks the age too); ``ill_defined_share =
    deaths_r00_r99 / deaths_all_matched`` (``NaN`` without deaths). Every other ``deaths_*``
    column, and ``deaths_r00_r99_known_age`` behind ``asmr_r00_r99``, counts known-age deaths.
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
    person_years = (None if denominators_df is None
                    else _window_denominators(denominators_df, windows, panel['muni_id'].astype(str).tolist()))
    outcomes = {}
    for prefix, (w0, w1) in windows.items():
        rows = matched & (occ >= w0) & (occ <= w1)
        counts = _age_sex_counts(muni_idx[rows], age_bin[rows], {c: m[rows] for c, m in masks.items()}, n)
        for cause in CAUSES:
            sex = CAUSE_SEX.get(cause, 'B')
            if person_years is None:
                rate = compute_direct_who_asmr(counts[cause], pops[sex], years=w1 - w0 + 1,
                                               min_weight_coverage=min_weight_coverage)
            else:
                rate = compute_direct_who_asmr(counts[cause], person_years[prefix][sex], years=1.0,
                                               min_weight_coverage=min_weight_coverage)
                if prefix == 'asmr_':
                    outcomes[f'asmriter_{cause}'] = compute_direct_who_asmr(
                        counts[cause], pops[sex], years=w1 - w0 + 1, min_weight_coverage=min_weight_coverage)
            outcomes[f'{prefix}{cause}'] = rate
            if prefix == 'asmr_':
                outcomes[f'deaths_{cause}'] = counts[cause].sum(axis=1)
    main = matched & (occ >= y0) & (occ <= y1)
    outcomes['deaths_r00_r99_known_age'] = outcomes['deaths_r00_r99']
    outcomes['deaths_r00_r99'] = np.bincount(muni_idx[main & masks['r00_r99']], minlength=n)
    outcomes['deaths_all_matched'] = np.bincount(muni_idx[main], minlength=n)
    total = outcomes['deaths_all_matched'].astype(np.float64)
    safe_total = np.where(total > 0, total, 1.0)
    outcomes['ill_defined_share'] = np.where(total > 0, outcomes['deaths_r00_r99'] / safe_total, np.nan)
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
        n_munis_age_cov_below_min=int((panel['age_cov'] < MIN_AGE_COVERAGE).sum()),
        denominator_source=('CONAPO 1990-2040 annual municipal person-years' if person_years is not None
                            else 'INEGI 2020 ITER population x window length'),
        n_munis_without_denominator=(int((~np.isfinite(person_years['asmr_']['B']).all(axis=1)).sum())
                                     if person_years is not None else 0),
        n_deaths_r00_r99=int(panel['deaths_r00_r99'].sum()),
        n_deaths_r00_r99_unknown_age=int(panel['deaths_r00_r99'].sum() - panel['deaths_r00_r99_known_age'].sum()),
        national_ill_defined_share=(float(panel['deaths_r00_r99'].sum() / panel['deaths_all_matched'].sum())
                                    if panel['deaths_all_matched'].sum() > 0 else None))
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
_SPEC_CAUSES = tuple(c for c in CAUSES if c not in DIAGNOSTIC_CAUSES)
_NEGCTRL = {'breast_cancer_f': 'breast_negctrl', 'prostate_cancer_m': 'prostate_negctrl',
            'colorectal_cancer': 'colorectal_negctrl', 'external_accidents': 'external_negctrl'}
_SENS = ('all_cause', 'ihd', 'stroke', 'lung_cancer', 'copd', 'diabetes')
MEXICO_SPECS = (
    tuple(MexicoSpec(f'{_NEGCTRL.get(c, c)}_d5_c3', f'asmr_{c}', run_null=c in _PRIMARY_NULL) for c in _SPEC_CAUSES)
    + tuple(MexicoSpec(f'{c}_d2_c2', f'asmr_{c}', delta=2.0, bin_width=2.0, caliper=2.0, run_null=c == 'all_cause')
            for c in _SENS)
    + tuple(MexicoSpec(f'{c}_1819_d5_c3', f'asmr1819_{c}') for c in _SENS if c != 'stroke')
    + (MexicoSpec('all_cause_drop_health', 'asmr_all_cause', EDU_INDIG + DEMO_MIG + HOUSING_INFRA),
       MexicoSpec('all_cause_drop_housing', 'asmr_all_cause', EDU_INDIG + DEMO_MIG + HEALTH_AFFIL),
       MexicoSpec('all_cause_drop_edu_indig', 'asmr_all_cause', DEMO_MIG + HEALTH_AFFIL + HOUSING_INFRA),
       MexicoSpec('all_cause_all2466_d5_c3', 'asmr_all_cause', min_pop=0),
       # Cause-coding diagnostic (R00-R99 share of all deaths), never an effect estimate.
       MexicoSpec('ill_defined_share_d5_c3', 'ill_defined_share'))
)


def run_mexico_spec(
    df: pd.DataFrame, spec: MexicoSpec, *, q_learners: Sequence[QLearner], g_learners: Sequence[GLearner],
    null_learners: tuple[Sequence[QLearner], Sequence[GLearner]] | None = None,
    combos: Sequence[tuple[str, str, str]] = DEFAULT_COMBOS, n_splits: int = 5, null_seed: int = NULL_SEED,
    n_null_perms: int = 1, log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Outcome-blind eligibility (``pop_total >= min_pop``, ``age_cov >= min_age_cov``), support, fit and score.

    Support aligns destination bins with the target-law pool (audit C7). ``n_null_perms``
    seeds of the within-state permutation null run when ``spec.run_null`` (production: 20).
    """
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
                           n_splits=n_splits, null_seed=null_seed, n_null_perms=n_null_perms, log=log)
    return dict(LABELS, spec=spec._asdict(), n_panel=int(len(df)),
                n_excluded_min_pop=int((~big_enough).sum()), n_excluded_age_cov=int((big_enough & ~eligible).sum()),
                n_input=int(rows.sum()), n_targets=support.n_targets, n_movers=support.n_movers,
                n_movers_unaligned=support.n_movers_unaligned,
                n_states=int(len(np.unique(states[support.supported]))),
                delivered_shift_mmhg=float(out['delivered_shift']), results=out['results'], folds=out['folds'],
                platt=out['platt'], ratio_gates=out['ratio_gates'], selected_g_learner=out['selected_g_learner'],
                inference_tier=out['inference_tier'], null_distribution=out['null_distribution'])


def _fmt(v: float | None, spec: str = '+.3f') -> str:
    return 'n/a' if v is None or not np.isfinite(v) else format(v, spec)


def format_mexico_markdown(runs: Sequence[Mapping[str, Any]]) -> str:
    """Per-mmHg one-step with floored state ``CR1 + t`` interval, ratio gate, LOO-state range and DML RV."""
    lines = ['# Exploratory Mexico municipal mortality (INEGI EDR 2015-2019, lag <= 2)', '',
             f'**{EXPLORATORY_NOTE}** Owner authorization: {OWNER_AUTHORIZATION}. Direct WHO 2000-2025 ASMR '
             'per 100,000 person-years; effects per mmHg of delivered P_IO2 deficit shift. State CR1-t uses '
             'design-based df and a municipal/100 km Conley SE floor; RV is the Chernozhukov et al. (2026) '
             'orthogonal DML value (gate-passing ratios only); CV-TMLE is diagnostic only.', '',
             '| Spec | Model | n (age_cov excl.) | Targets / movers (states) | One-step /mmHg | SE state CR1 | '
             'CI95 state CR1-t | Tier | CV-TMLE (diag.) /mmHg | LOO-state range | DML RV_q1 | max r_a / ESS% |',
             '|---|---|---|---|---:|---:|---|---|---:|---|---:|---|']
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
                f"{ci_s} | {r.get('inference_tier', 'n/a')} | "
                f"{_fmt(r['cv_tmle'].get('cv_tmle_per_mmhg'))} | "
                f"{loo_s} | "
                f"{_fmt(rv.get('dml_rv_q1_orth'), '.3f')} | {r['max_r_a']:.1f} / {r['landing_ess_pct']:.1f} |")
    return '\n'.join(lines) + '\n'

