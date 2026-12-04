"""Exploratory US county lung cancer and built-in control cancers (``elevcan``, PeerJ 3:e705).

Data: Simeonov & Himmelstein (2015), PeerJ 3:e705.

Exploratory; certifies no release criterion.

Owner authorization card ``213b4a9f-4778-5d68-8c38-d9cc77d44bca`` (2026-11-28). The
exposure is the population-weighted county ``P_IO2`` deficit from the tract atlas,
transformed per tract before aggregation and taken only from ``scenario ==
'distributed'`` rows (the atlas also carries ``centroid`` rows for the same tracts,
which would double-count them). Outcomes are NCI/CDC age-adjusted cancer incidence
per 100,000 person-years: lung (sex-stratified), non-respiratory negative-control
cancers (breast, prostate, colorectal), melanoma as a UV positive control with and
without UV adjustment, and county low birthweight as a cross-check. Every spec reuses
:func:`oxyformer.explore.within_state.run_within_state` (state one-hot fixed effects,
county-atomic folds, inner-fold Platt ``g``, Conley and state ``CR1 + t`` inference).
Health, mortality and cancer columns are post-outcome and never enter as covariates
(:func:`validate_us_lung_spec`).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import io
from pathlib import Path
import tarfile
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from oxyformer.explore.within_state import (
    DEFAULT_COMBOS,
    GLearner,
    QLearner,
    WithinStateInputs,
    compute_within_state_support,
    run_within_state,
)

EXPLORATORY_NOTE = 'Exploratory; certifies no release criterion.'
OWNER_AUTHORIZATION = '213b4a9f-4778-5d68-8c38-d9cc77d44bca'
LABELS = dict(exploratory=True, note=EXPLORATORY_NOTE, owner_authorization=OWNER_AUTHORIZATION,
              effect_release_authorized=False, certifies_release_criteria=False)
EXPOSURE_COL = 'pio2_deficit_mmhg'

DEMO_SES = ('metro', 'immigration', 'native', 'white', 'black', 'asian', 'male',
            'education', 'highschool_education', 'income', 'poverty')
SMOKING = ('smoking', 'current_smoking')
SMOKING_SEX = SMOKING + ('female_smoking', 'male_smoking')
ENV = ('radon', 'particulate', 'ozone_days', 'precipitation', 'sunlight', 'uvb', 'high_temp', 'low_temp',
       'diurnal_temp')
ENV_NO_UV = tuple(c for c in ENV if c not in ('sunlight', 'uvb'))
LIFESTYLE_SENS = ('obesity', 'diabetes', 'inactivity', 'drinking')
PRIMARY_COVS = DEMO_SES + SMOKING + ENV
FORBIDDEN_COVARIATES = frozenset({
    'mortality', 'low_birthweight', 'bad_health', 'unhealthy_days', 'mental_days', 'mammogram', 'all_cancer',
    'all_cancer_male', 'all_cancer_female', 'lung', 'female_lung', 'male_lung', 'over_65_lung', 'under_65_lung',
    'breast', 'over_50_breast', 'prostate', 'colorectal', 'melanoma'})
ATLAS_COLUMNS = ('county_id', 'tract_id', 'scenario', 'status', 'covered_population', 'oxygen_deficit_mmhg')


class UsLungSpec(NamedTuple):
    name: str
    outcome: str
    covariates: tuple[str, ...]
    within_state: bool = True
    delta: float = 2.0
    bin_width: float = 1.0
    caliper: float = 2.0
    run_null: bool = False


US_LUNG_SPECS = (
    UsLungSpec('lung_within_state_d2_c2', 'lung', PRIMARY_COVS, run_null=True),
    UsLungSpec('lung_within_state_d2_c3', 'lung', PRIMARY_COVS, caliper=3.0),
    UsLungSpec('lung_within_state_d5_c3', 'lung', PRIMARY_COVS, delta=5.0, bin_width=2.0, caliper=3.0, run_null=True),
    UsLungSpec('lung_national_no_fe_d5_c3', 'lung', PRIMARY_COVS, within_state=False, delta=5.0, bin_width=2.0,
               caliper=3.0, run_null=True),
    UsLungSpec('lung_d2_drop_smoking', 'lung', DEMO_SES + ENV),
    UsLungSpec('lung_d2_drop_env', 'lung', DEMO_SES + SMOKING),
    UsLungSpec('lung_d2_drop_demo_ses', 'lung', SMOKING + ENV),
    UsLungSpec('lung_d2_plus_lifestyle', 'lung', PRIMARY_COVS + LIFESTYLE_SENS),
    UsLungSpec('male_lung_within_state_d2_c2', 'male_lung', DEMO_SES + SMOKING_SEX + ENV),
    UsLungSpec('female_lung_within_state_d2_c2', 'female_lung', DEMO_SES + SMOKING_SEX + ENV),
    UsLungSpec('breast_negctrl_d2_c2', 'breast', PRIMARY_COVS, run_null=True),
    UsLungSpec('prostate_negctrl_d2_c2', 'prostate', PRIMARY_COVS, run_null=True),
    UsLungSpec('colorectal_negctrl_d2_c2', 'colorectal', PRIMARY_COVS, run_null=True),
    UsLungSpec('melanoma_posctrl_no_uv_d2_c2', 'melanoma', DEMO_SES + SMOKING + ENV_NO_UV),
    UsLungSpec('melanoma_posctrl_with_uv_d2_c2', 'melanoma', PRIMARY_COVS),
    UsLungSpec('us_county_lbw_d2_c2', 'low_birthweight', PRIMARY_COVS, run_null=True),
)


def validate_us_lung_spec(outcome_col: str, cov_cols: Iterable[str]) -> None:
    """Refuse a spec whose covariates hold the outcome, a duplicate, or any post-outcome health/cancer column."""
    covs = list(cov_cols)
    if outcome_col in covs:
        raise ValueError(f'outcome {outcome_col!r} is listed as a covariate')
    hits = sorted(set(covs) & FORBIDDEN_COVARIATES)
    if hits:
        raise ValueError(f'post-outcome health/cancer columns {hits} are forbidden covariates')
    if len(set(covs)) != len(covs):
        raise ValueError('duplicate covariates')


def _fips5(series: pd.Series, field: str) -> pd.Series:
    """Normalise integer/float/zero-padded 5-digit county FIPS codes; reject missing, negative or >5-digit values."""
    from oxyformer.explore.anchors import integer_codes
    codes = integer_codes(series, field)
    if codes.isna().any():
        raise ValueError(f'{field} contains missing county FIPS values')
    if (codes.str.startswith('-') | (codes.str.len() > 5)).any():
        raise ValueError(f'{field} contains county FIPS outside 0..99999')
    return codes.str.zfill(5)


def _tract_id_key(series: pd.Series) -> pd.Series:
    """Canonical tract key: any finite nonnegative integral numeric representation (<=11 digits) zero-pads to 11."""
    from decimal import Decimal, InvalidOperation
    out = []
    for raw in series.tolist():
        if pd.isna(raw) or isinstance(raw, bool):
            raise ValueError('tract_id contains missing or boolean values')
        s = str(raw).strip()
        if not s:
            raise ValueError('tract_id contains blank values')
        try:
            dec = Decimal(s)
        except InvalidOperation:
            out.append(s)
            continue
        if not dec.is_finite() or dec != int(dec) or int(dec) < 0:
            raise ValueError(f'tract_id contains invalid numeric value {raw!r}')
        digits = str(int(dec))
        if len(digits) > 11:
            raise ValueError(f'tract_id {raw!r} exceeds 11-digit tract FIPS width')
        out.append(digits.zfill(11))
    return pd.Series(out, index=series.index, dtype='object')


def aggregate_atlas_county_exposure(atlas_df: pd.DataFrame) -> pd.DataFrame:
    """Population-weighted county ``P_IO2`` deficit from distributed, complete, populated, finite tract rows.

    Transform before aggregate: each tract's deficit is already on the mmHg scale, and the
    county value is ``sum(pop * deficit) / sum(pop)``. Centroid-scenario rows are dropped,
    and a tract that still appears twice is refused rather than double-counted.
    """
    missing = [c for c in ATLAS_COLUMNS if c not in atlas_df.columns]
    if missing:
        raise ValueError(f'atlas is missing columns {missing}')
    pop = pd.to_numeric(atlas_df['covered_population'], errors='coerce')
    deficit = pd.to_numeric(atlas_df['oxygen_deficit_mmhg'], errors='coerce')
    keep = ((atlas_df['scenario'] == 'distributed') & (atlas_df['status'] == 'complete') & np.isfinite(pop)
            & (pop > 0) & np.isfinite(deficit))
    if not bool(keep.any()):
        raise ValueError('no distributed, complete, populated atlas rows with a finite deficit')
    at = pd.DataFrame({'county_id': _fips5(atlas_df.loc[keep, 'county_id'], 'county_id'),
                       'tract_id': _tract_id_key(atlas_df.loc[keep, 'tract_id']),
                       'pop': pop[keep], 'w': (pop * deficit)[keep]})
    if at['tract_id'].duplicated().any():
        raise ValueError('a distributed tract appears more than once in the atlas')
    num_tract = at['tract_id'].map(lambda s: len(s) == 11 and s.isdigit())
    if bool((num_tract & (at['tract_id'].str[:5] != at['county_id'])).any()):
        raise ValueError('a numeric 11-digit tract_id disagrees with its county_id prefix')
    out = at.groupby('county_id', as_index=False).agg(pop_atlas=('pop', 'sum'), w=('w', 'sum'),
                                                      n_tracts=('tract_id', 'count'))
    out[EXPOSURE_COL] = out.pop('w') / out['pop_atlas']
    return out


def pair_elevcan_with_atlas(elevcan_df: pd.DataFrame, atlas_df: pd.DataFrame) -> pd.DataFrame:
    """Attach the county exposure to the elevcan county table (inner join on 5-digit FIPS)."""
    if 'fips' not in elevcan_df.columns:
        raise ValueError('elevcan table has no fips column')
    ev = elevcan_df.copy()
    ev['county_fips'] = _fips5(ev['fips'], 'fips')
    if ev['county_fips'].duplicated().any():
        raise ValueError('elevcan table repeats a county')
    ev['state_fips'] = ev['county_fips'].str[:2]
    exposure = aggregate_atlas_county_exposure(atlas_df)
    return ev.merge(exposure, left_on='county_fips', right_on='county_id', how='inner')


def load_elevcan_table(payload_tar: str | Path) -> pd.DataFrame:
    """Read ``county-data-extras.txt`` from the fetched payload (``us/elevcan_source.tar.gz`` inside)."""
    with tarfile.open(payload_tar, 'r') as outer:
        extracted = outer.extractfile('us/elevcan_source.tar.gz')
        if extracted is None:
            raise ValueError('payload tar is missing us/elevcan_source.tar.gz')
        raw = extracted.read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as inner:
        members = [m for m in inner.getmembers() if m.name.endswith('/county-data-extras.txt')]
        if len(members) != 1:
            raise ValueError(f'expected one county-data-extras.txt, found {len(members)}')
        return pd.read_csv(inner.extractfile(members[0]), sep='\t')


def run_us_lung_spec(
    df: pd.DataFrame, spec: UsLungSpec, *, county_locs: Mapping[str, tuple[float, float]],
    q_learners: Sequence[QLearner], g_learners: Sequence[GLearner],
    null_learners: tuple[Sequence[QLearner], Sequence[GLearner]] | None = None,
    combos: Sequence[tuple[str, str, str]] = DEFAULT_COMBOS, n_splits: int = 5, null_seed: int = 7701,
    n_null_perms: int = 1, log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Support, cross-fit and score one spec; the null runs only when ``spec.run_null`` and learners are given.

    Support aligns destination bins with the target-law pool (audit C7); ``n_null_perms`` seeds
    of the permutation null run (production: 20).
    """
    validate_us_lung_spec(spec.outcome, spec.covariates)
    needed = [spec.outcome, EXPOSURE_COL, 'county_fips', 'state_fips', *spec.covariates]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f'paired table is missing columns {missing}')
    y_all = pd.to_numeric(df[spec.outcome], errors='coerce').to_numpy(dtype=np.float64)
    a_all = df[EXPOSURE_COL].to_numpy(dtype=np.float64)
    rows = np.isfinite(y_all) & np.isfinite(a_all)
    sub = df[rows]
    a = sub[EXPOSURE_COL].to_numpy(dtype=np.float64)
    X = sub[list(spec.covariates)].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
    counties = sub['county_fips'].to_numpy(dtype=str)
    geo_states = sub['state_fips'].to_numpy(dtype=str)
    states = geo_states if spec.within_state else np.full(len(sub), 'US')
    support = compute_within_state_support(a, X, states, delta=spec.delta, bin_width=spec.bin_width,
                                           min_bin_tracts=2, caliper=spec.caliper, zero_iqr_mode='unit_scale')
    data = WithinStateInputs(ids=counties.copy(), a=a, y=y_all[rows], X=X,
                             counties=counties, states=states, target=support.supported, moved=support.moved)
    out = run_within_state(data, delta=spec.delta, county_locs=county_locs, q_learners=q_learners,
                           g_learners=g_learners, null_learners=null_learners if spec.run_null else None,
                           combos=combos, inference_states=geo_states, n_splits=n_splits,
                           null_seed=null_seed, n_null_perms=n_null_perms, log=log)
    return dict(LABELS, spec=spec._asdict(), n_matched=int(len(sub)), n_targets=support.n_targets,
                n_movers=support.n_movers, n_movers_unaligned=support.n_movers_unaligned,
                n_states=int(len(np.unique(geo_states[support.supported]))),
                n_strata=int(len(np.unique(states[support.supported]))),
                delivered_shift_mmhg=float(out['delivered_shift']), results=out['results'], folds=out['folds'],
                platt=out['platt'], ratio_gates=out['ratio_gates'], selected_g_learner=out['selected_g_learner'],
                inference_tier=out['inference_tier'], null_distribution=out['null_distribution'])


def _fmt(v: float | None, spec: str = '+.3f') -> str:
    return 'n/a' if v is None else format(v, spec)


def format_us_lung_markdown(runs: Sequence[Mapping[str, Any]]) -> str:
    """Per-mmHg one-step table with 100 km Conley and floored, design-df state ``CR1 + t`` intervals."""
    lines = ['# Exploratory US county lung cancer and built-in control cancers (elevcan)', '',
             f'**{EXPLORATORY_NOTE}** Owner authorization card `{OWNER_AUTHORIZATION}`.', '',
             '| Spec | Model | Targets / movers (states) | One-step /mmHg | SE 100 km | SE state CR1 | '
             'CI95 state CR1-t | max r_a / ESS% | G_eff |',
             '|---|---|---|---:|---:|---:|---|---|---:|']
    for run in runs:
        for label, r in run['results'].items():
            o = r['one_step']
            ci = o.get('ci95_state_cr1_t_per_mmhg')
            lines.append(f"| `{run['spec']['name']}` | `{label}` | {run['n_targets']} / {run['n_movers']} "
                         f"({run['n_states']}) | {o['per_mmhg']:+.3f} | {o['se_sp100_per_mmhg']:.3f} | "
                         f"{_fmt(o.get('se_state_cr1_per_mmhg'), '.3f')} | "
                         f"{'n/a' if ci is None else f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'} | "
                         f"{r['max_r_a']:.1f} / {r['landing_ess_pct']:.1f} | {o['inference']['g_eff']:.1f} |")
    return '\n'.join(lines) + '\n'
