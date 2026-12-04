"""Exploratory within-state USALEEP readout: ``usaleep_within_state_d2_c2``.

Exploratory; certifies no release criterion.

Owner decision ``a0d288a4-fedc-5d64-ab91-817f99584f5e`` (2026-11-27, recorded as
``owner_decisions.within_state_primary_amendment`` in ``configs/approvals.yaml``)
redefined the exploratory primary comparison stratum from county to state. This
module packages the cross-fitted one-step runner for that estimand:

* support: outcome-blind interior-bin ``2.0 IQR`` support within each state
  (:func:`compute_within_state_support`), using the ``design/support.py`` bin
  rules without the within-county and 25 km restrictions;
* folds: whole-county atomic outer folds balanced along each state's exposure
  gradient (:func:`make_balanced_county_folds`);
* features: exact one-hot state fixed effects plus within-state centred exposure
  (:func:`encode_features_onehot`), so no learner sees cross-state exposure
  contrasts;
* nuisances: pluggable ``Q`` regressors and ``g`` origin classifiers
  (:func:`fit_cross_fitted_within_state`). ``A6-Q`` is the frozen TabICLv2
  regressor; ``A7-g`` is the frozen TabICLv2 origin classifier with
  county-grouped inner out-of-fold Platt calibration. The amendment's
  ``density_ratio_benchmark_gate`` (G-SIM) completed on 2026-11-27 (Slurm
  175340 G1_within_county, 175341 G2_within_state; W&B fbod6ooi, c8dkdzvr):
  ``A7_tabicl_origin`` passed the prespecified G2_within_state gate (9/10 wins
  vs A0, RMSE 0.8455 vs 0.9992, calibration slope 0.847, null RMSE 0.0242);
  ``A5_riesz_nn`` failed (0/10) and is dropped. ``B0_gbm_origin`` also passed
  G2 and stays the ``g`` sensitivity comparator, per the gate's rule that a
  ratio estimator is never chosen on max ``r_a``, ESS or sign alone. Eval-row
  logits default to the mean of the inner-fold models (``eval_mode=
  'inner_ensemble'``), matching the context size Platt was fitted on; the
  legacy full-data refit stays available as ``'final_refit'``;
* inference and reporting: one-step and Hajek estimates, iid, county-clustered
  and spatial Conley standard errors of the per-mmHg *ratio* influence function
  (the delivered shift is estimated, never treated as fixed), state-clustered
  ``CR1 + t`` intervals on outcome-blind design-based Riesz-mass degrees of
  freedom with a cluster/Conley SE floor (:func:`compute_state_cluster_inference`,
  :func:`design_cluster_dof`), influence concentration, and the permanent
  reporting invariants (per-fold plug-in versus EIF correction, landing ESS,
  maximum ratio, delivered rather than nominal shift)
  (:func:`compute_conley_inference`, :func:`score_within_state_estimate`);
* an outcome-blind, target-weighted density-ratio calibration gate over every
  origin learner (:func:`evaluate_ratio_gate`, :func:`select_g_learner`) that sets
  each run's ``inference_tier``, and multi-seed permutation nulls
  (:func:`summarize_null_draws`).

Milestone D audit remediation (``brood-conclave`` 2026-12-03, items C1, C7, C8, C9):
support is aligned with the target-law training pool, ``df`` no longer depends on
realized squared scores, delivered-shift uncertainty enters every SE through the
ratio influence function, and the ratio gate is frozen before any outcome is read.

``tabicl``, ``torch`` and ``wandb`` are imported only when a TabICL learner is
built or a real run starts, so the module imports and its offline tests run
without them.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from importlib import import_module, metadata
import json
from fractions import Fraction
from math import floor
import os
from pathlib import Path
import time
from typing import Any, Literal, Protocol

import numpy as np
from scipy.special import logit
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oxyformer.provenance import file_hash, require

ESTIMAND_ID = 'usaleep_within_state_d2_c2'
OWNER_DECISION_ID = 'a0d288a4-fedc-5d64-ab91-817f99584f5e'
LABELS = dict(exploratory=True, estimand_id=ESTIMAND_ID, owner_decision=OWNER_DECISION_ID,
              effect_release_authorized=False, certifies_release_criteria=False)

# Context caps for the frozen TabICLv2 learners.
MAX_Q_CONTEXT_ROWS = 30_000
MAX_G_ORIGINAL_ROWS = 15_000          # 15,000 originals -> at most 30,000 paired rows.
MIN_STATE_SD = 0.25                   # mmHg floor for the within-state exposure scale.
PLATT_C = 10.0
PLATT_LOGIT_CLIP = 10.0
ODDS_LOG_CLIP = (-8.0, 6.0)           # numerical guard only; no trimming of the ratio.
PROBA_CLIP = 1e-4
Z95 = 1.959964
CONLEY_BANDWIDTHS_KM = (50.0, 100.0, 250.0)
EARTH_RADIUS_KM = 6371.0088
NULL_SEED = 20261127
N_NULL_PERMS_PRODUCTION = 20          # production runners; library default n_null_perms = 1 keeps tests fast
MIN_STRATUM_ROWS = 20
# Design-based state CR1 + t: G*_design is floored at 2, so df = G* - 1 >= 1 and t_crit <= t_{0.975}(1).
DF_EFF_FLOOR = 2.0
# Outcome-blind ratio gate (audit C8). The |kappa| cap and the tail-balance values are reported flags only.
RATIO_GATE_THRESHOLDS = dict(min_platt_slope=0.0, max_mass_error=0.10, max_shift_balance_error=0.20,
                             min_nu2_orth=0.0, kappa_flag_cap=0.25, tail_offsets_mmhg=(4.0, 2.0),
                             balance_tie_tolerance=0.01)
INFERENCE_TIERS = ('doubly_robust', 'descriptive_plugin_only')

TABICL_REPOSITORY = 'jingang/TabICL'
TABICL_REVISION = '4dcd344ece2c00be9e831fdd35bed57b5ad83e19'
TABICL_REGRESSOR_FILE = 'tabicl-regressor-v2-20260212.ckpt'
TABICL_CLASSIFIER_FILE = 'tabicl-classifier-v2-20260212.ckpt'

PRIMARY_LABEL = 'A6-Q + A7-g (primary TabICLv2)'
NULL_LABEL = 'NULL permuted-A within state (A6-Q + A7-g)'


class Regressor(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> Any: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


class Classifier(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> Any: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


RegressorFactory = Callable[[int], Regressor]
ClassifierFactory = Callable[[int], Classifier]
EvalMode = Literal['inner_ensemble', 'final_refit']


# ---------------------------------------------------------------------------
# Support
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WithinStateSupport:
    """Outcome-blind within-state support; every array is aligned with the input rows."""
    supported: np.ndarray       # query rows whose own exposure bin is an occupied interior bin
    moved: np.ndarray           # supported rows whose whole shift path stays on occupied interior bins
    scales: np.ndarray          # per-covariate IQR used for the caliper (1.0 where the IQR is zero)
    zero_iqr_columns: np.ndarray  # covariates whose pool IQR is zero
    delta: float
    caliper: float
    zero_iqr_mode: str = 'unit_scale'
    align_destination_to_target: bool = False
    moved_unaligned: np.ndarray | None = None   # legacy pool-occupancy path rule (diagnostic census only)

    @property
    def n_movers_unaligned(self) -> int:
        return int((self.moved if self.moved_unaligned is None else self.moved_unaligned).sum())

    @property
    def n_targets(self) -> int:
        return int(self.supported.sum())

    @property
    def n_movers(self) -> int:
        return int(self.moved.sum())

    @property
    def delivered_shift(self) -> float:
        """Mean shift over targets actually delivered by shift-or-stay (never the nominal delta)."""
        require(self.n_targets > 0, 'no supported targets')
        return float(self.delta * self.n_movers / self.n_targets)


ZERO_IQR_MODES = ('unit_scale', 'exact')


def covariate_iqr(X: np.ndarray) -> np.ndarray:
    """Per-column observed interquartile range."""
    return np.nanpercentile(X, 75, axis=0) - np.nanpercentile(X, 25, axis=0)


def covariate_scales(X: np.ndarray) -> np.ndarray:
    """Per-column observed IQR; a column whose IQR is exactly 0 gets scale 1.0 (see ``zero_iqr_mode``)."""
    iqr = covariate_iqr(X)
    return np.where(iqr > 0.0, iqr, 1.0)


def compute_within_state_support(
    a: np.ndarray, X: np.ndarray, states: np.ndarray, query: np.ndarray | None = None, *,
    delta: float = 2.0, caliper: float = 2.0, bin_width: float = 1.0, min_bin_tracts: int = 2,
    zero_iqr_mode: Literal['unit_scale', 'exact'] = 'unit_scale', align_destination_to_target: bool = True,
    comparator_groups: np.ndarray | None = None,
) -> WithinStateSupport:
    """Interior-bin support inside each state; reads exposure and covariates only.

    For a query row, its neighbours are the other rows of the same state with the
    identical missingness pattern whose observed covariates all lie within
    ``caliper * IQR`` (L-infinity). A neighbour bin ``b = floor(a / bin_width)`` is
    occupied when ``first < b < last`` over the neighbour bins and it holds at least
    ``min_bin_tracts`` neighbours (``design/support.py`` rules; tails are never
    support). The query is supported (a target) when its own bin is occupied. This
    target set is computed once on the whole interior pool and then frozen: it is
    never iterated to a fixed point, which would peel off the outer bins until no
    target remained.

    Movers (audit C7). The density ratio is fitted on *targets* only (the target-law
    training pool), so with ``align_destination_to_target=True`` (default) a target
    moves only when every bin from its own to ``floor((a + delta) / bin_width)`` is an
    occupied pool bin *and* holds at least ``min_bin_tracts`` **target** neighbours
    (same state, missingness pattern and caliper). No mover can then land in a bin
    with fewer than ``min_bin_tracts`` target-law comparators. ``False`` restores the
    legacy pool-only path rule (``support.recheck_support``), which is always kept in
    ``moved_unaligned`` for the census; aligned movers are a subset of it.

    ``query`` marks the rows to classify (default: all). Only rows with a finite
    exposure form the pool: they alone are neighbours and set the IQR scales. A row
    without exposure is outside the atlas; it can never stand in for a tail bin.

    ``comparator_groups`` (optional, aligned with the rows) names a persistent unit
    such as a physical survey PSU observed in several years: rows of the query's own
    group are never its neighbours, and a bin's occupancy counts distinct groups, so
    one site's repeated records cannot replicate a bin. ``None`` makes every row its
    own group (the default rule).

    ``zero_iqr_mode`` sets the rule for a covariate whose pool IQR is zero:
    ``'unit_scale'`` (default, the verified exploratory census code) uses scale 1.0,
    so the caliper is ``caliper`` raw units; ``'exact'`` requires exact equality,
    as ``design/support.py`` ``neighbors`` does for ``scale == 0``.
    """
    a = np.asarray(a, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    states = np.asarray(states)
    n = len(a)
    query = np.ones(n, dtype=bool) if query is None else np.asarray(query, dtype=bool)
    require(X.ndim == 2 and X.shape[0] == n and states.shape == (n,) and query.shape == (n,),
            'support inputs are misaligned')
    if comparator_groups is None:
        groups = np.arange(n)
    else:
        comparator_groups = np.asarray(comparator_groups)
        require(comparator_groups.shape == (n,), 'comparator groups are misaligned')
        groups = np.unique(comparator_groups.astype(str), return_inverse=True)[1].reshape(-1)
    pool = np.isfinite(a)
    require(pool[query].all(), 'support queries require finite exposures')
    require(not np.isinf(X).any(), 'support covariates must be finite or missing')
    require(np.isfinite(delta) and delta >= 0, 'delta must be finite and nonnegative')
    require(np.isfinite(caliper) and caliper > 0 and bin_width > 0 and min_bin_tracts >= 2,
            'invalid support recipe')
    require(zero_iqr_mode in ZERO_IQR_MODES, f'zero_iqr_mode must be one of {ZERO_IQR_MODES}')

    iqr = covariate_iqr(X[pool])
    zero_iqr = ~(iqr > 0.0)       # exactly zero (or no observed values), as support.py's scale == 0
    scales = np.where(zero_iqr, 1.0, iqr)
    # Per-column L-infinity tolerance in raw units (never divided by a tiny IQR); 0 means exact equality.
    tolerance = caliper * np.where(zero_iqr, 0.0 if zero_iqr_mode == 'exact' else 1.0, iqr)
    missing = np.isnan(X)
    _, pattern = np.unique(missing, axis=0, return_inverse=True)
    pattern = pattern.reshape(-1)
    bins = np.zeros(n, dtype=np.int64)
    bins[pool] = np.floor(a[pool] / bin_width).astype(np.int64)
    supported = np.zeros(n, dtype=bool)
    moved_pool = np.zeros(n, dtype=bool)

    def neighbours(q: int, rows: np.ndarray, eligible: np.ndarray) -> np.ndarray:
        candidates = rows[eligible[rows] & (pattern[rows] == pattern[q]) & (groups[rows] != groups[q])]
        if len(candidates) == 0:
            return candidates
        observed = ~missing[q]
        diff = np.abs(X[np.ix_(candidates, observed)] - X[q, observed])
        return candidates[(diff <= tolerance[observed]).all(axis=1)]

    def bin_counts(rows: np.ndarray) -> dict[int, int]:
        """Distinct comparator groups per bin (rows when every row is its own group)."""
        if comparator_groups is None:
            values, counts = np.unique(bins[rows], return_counts=True)
        else:
            pairs = np.unique(np.column_stack([bins[rows], groups[rows]]), axis=0)
            values, counts = np.unique(pairs[:, 0], return_counts=True)
        return {int(b): int(c) for b, c in zip(values, counts)}

    # Pass 1: targets and legacy movers on the whole interior pool; the target set is frozen here.
    occupied_of: dict[int, set[int]] = {}
    for state in np.unique(states):
        rows = np.flatnonzero(states == state)
        for q in rows[query[rows]]:
            near = neighbours(q, rows, pool)
            if len(near) == 0:
                continue
            neighbour_bins = bins[near]
            first, last = int(neighbour_bins.min()), int(neighbour_bins.max())
            occupied = {b for b, c in bin_counts(near).items() if first < b < last and c >= min_bin_tracts}
            origin = int(bins[q])
            if origin not in occupied:
                continue
            supported[q] = True
            occupied_of[int(q)] = occupied
            destination = int(floor((a[q] + delta) / bin_width))
            moved_pool[q] = all(b in occupied for b in range(origin, destination + 1))

    moved = moved_pool.copy()
    if align_destination_to_target:
        # Pass 2: every path bin must also hold >= min_bin_tracts target-law comparators of the query.
        moved[:] = False
        for state in np.unique(states):
            rows = np.flatnonzero(states == state)
            for q in rows[supported[rows] & moved_pool[rows]]:
                target_counts = bin_counts(neighbours(q, rows, supported))
                origin, destination = int(bins[q]), int(floor((a[q] + delta) / bin_width))
                moved[q] = all(b in occupied_of[int(q)] and target_counts.get(b, 0) >= min_bin_tracts
                               for b in range(origin, destination + 1))

    return WithinStateSupport(supported=supported, moved=moved, scales=scales, zero_iqr_columns=zero_iqr,
                              delta=float(delta), caliper=float(caliper), zero_iqr_mode=zero_iqr_mode,
                              align_destination_to_target=bool(align_destination_to_target),
                              moved_unaligned=moved_pool)


# ---------------------------------------------------------------------------
# Folds, features, subsampling
# ---------------------------------------------------------------------------

def balanced_county_fold_ids(counties: np.ndarray, states: np.ndarray, a: np.ndarray,
                             n_splits: int = 5, *, target: np.ndarray | None = None) -> np.ndarray:
    """Fold per row: counties sorted by mean exposure inside each state, dealt round-robin.

    The deal starts at ``state_index % n_splits`` so small states do not all fill fold 0.
    With ``target`` (a row mask) the counties holding a target and the other counties are
    dealt separately, each by one round-robin pointer running on across the states (still
    exposure-sorted within each state): every fold then holds ``floor`` or ``ceil`` of
    ``T / n_splits`` of the ``T`` target counties, which maximises the fewest target counties
    any fold trains on (``T - ceil(T / n_splits)``).
    """
    counties, states = np.asarray(counties), np.asarray(states)
    a = np.asarray(a, dtype=np.float64)
    require(n_splits >= 2 and counties.shape == states.shape == a.shape, 'invalid fold inputs')
    state_of: dict[Any, Any] = {}
    for c, s in zip(counties, states):
        require(state_of.setdefault(c, s) == s, f'county {c} spans more than one state')
    labels, inverse = np.unique(counties, return_inverse=True)
    means = np.bincount(inverse, weights=a) / np.bincount(inverse)
    county_mean = dict(zip(labels.tolist(), means.tolist()))
    fold_of: dict[Any, int] = {}
    ordered_states = sorted(set(state_of.values()))
    if target is None:
        for si, state in enumerate(ordered_states):
            members = sorted((c for c, s in state_of.items() if s == state), key=lambda c: (county_mean[c], c))
            for rank, c in enumerate(members):
                fold_of[c] = (rank + si) % n_splits
    else:
        mask = np.asarray(target, dtype=bool)
        require(mask.shape == counties.shape, 'target is misaligned with the counties')
        holds = dict(zip(labels.tolist(), (np.bincount(inverse.reshape(-1), weights=mask) > 0).tolist()))
        for group in (True, False):                 # target counties, then the others: one pointer each
            pointer = 0
            for state in ordered_states:
                members = sorted((c for c, s in state_of.items() if s == state and holds[c] is group),
                                 key=lambda c: (county_mean[c], c))
                for c in members:
                    fold_of[c] = pointer % n_splits
                    pointer += 1
    return np.asarray([fold_of[c] for c in counties.tolist()], dtype=int)


def make_balanced_county_folds(counties: np.ndarray, states: np.ndarray, a: np.ndarray,
                               n_splits: int = 5, *, target: np.ndarray | None = None
                               ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Whole-county atomic outer folds as ``(train_rows, eval_rows)`` pairs.

    Each county falls in exactly one evaluation fold, so train and eval never share
    a county, and each state's exposure gradient is spread across all folds. ``target``
    balances the target counties across folds separately (:func:`balanced_county_fold_ids`).
    """
    fold_ids = balanced_county_fold_ids(counties, states, a, n_splits, target=target)
    counties = np.asarray(counties)
    splits = []
    for fold in range(n_splits):
        ev, tr = np.flatnonzero(fold_ids == fold), np.flatnonzero(fold_ids != fold)
        require(set(counties[tr].tolist()).isdisjoint(counties[ev].tolist()), f'fold {fold} shares a county')
        splits.append((tr, ev))
    return splits


@dataclass(frozen=True)
class StateStats:
    """Training-partition exposure location and scale per state."""
    means: Mapping[Any, float]
    sds: Mapping[Any, float]
    global_mean: float
    global_sd: float

    def lookup(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = np.asarray([self.means.get(s, self.global_mean) for s in states.tolist()], dtype=np.float64)
        sd = np.asarray([self.sds.get(s, self.global_sd) for s in states.tolist()], dtype=np.float64)
        return m, sd


def fit_state_stats(a_train: np.ndarray, states_train: np.ndarray) -> StateStats:
    """Mean and sample SD (floored at 0.25 mmHg; 1.0 for a single row) of exposure per state."""
    a_train = np.asarray(a_train, dtype=np.float64)
    states_train = np.asarray(states_train)
    require(len(a_train) > 0 and a_train.shape == states_train.shape, 'invalid state-stat inputs')
    means, sds = {}, {}
    for s in np.unique(states_train).tolist():
        values = a_train[states_train == s]
        sd = float(np.std(values, ddof=1)) if len(values) > 1 else 1.0
        means[s], sds[s] = float(np.mean(values)), max(sd, MIN_STATE_SD)
    return StateStats(means=means, sds=sds, global_mean=float(np.mean(a_train)),
                      global_sd=float(np.std(a_train)) or 1.0)


def state_onehot(states: np.ndarray, all_states: Sequence[Any]) -> np.ndarray:
    """Exact indicator per state in ``all_states``; an unlisted state gets an all-zero row."""
    index = {s: i for i, s in enumerate(all_states)}
    out = np.zeros((len(states), len(all_states)), dtype=np.float64)
    for r, s in enumerate(np.asarray(states).tolist()):
        if s in index:
            out[r, index[s]] = 1.0
    return out


def encode_features_onehot(a: np.ndarray, X_imputed: np.ndarray, states: np.ndarray, stats: StateStats,
                           all_states: Sequence[Any], *, include_raw_a: bool = False) -> np.ndarray:
    """Columns: [raw A (opt-in)] + centred A + standardised A + imputed X + state one-hot.

    Raw A carries between-state exposure differences, so it is excluded by default.
    """
    a = np.asarray(a, dtype=np.float64)
    states = np.asarray(states)
    require(X_imputed.shape[0] == len(a) == len(states), 'feature inputs are misaligned')
    mean, sd = stats.lookup(states)
    centred = a - mean
    columns = [centred, centred / np.maximum(sd, MIN_STATE_SD)]
    if include_raw_a:
        columns.insert(0, a)
    return np.column_stack(columns + [X_imputed, state_onehot(states, all_states)])


def deterministic_subsample_idx(ids: np.ndarray, cap: int, salt: str) -> np.ndarray:
    """Sorted row positions of the ``cap`` ids with the smallest ``sha256(salt:id)``.

    Outcome-blind: reads ids only; all rows are kept when ``len(ids) <= cap``.
    """
    require(type(cap) is int and cap >= 1, 'cap must be a positive integer')
    ids = np.asarray(ids)
    if len(ids) <= cap:
        return np.arange(len(ids))
    hashes = np.asarray([sha256(f'{salt}:{oid}'.encode()).hexdigest() for oid in ids.tolist()])
    return np.sort(np.argsort(hashes, kind='stable')[:cap])


def permute_within_state(a: np.ndarray, moved: np.ndarray, states: np.ndarray,
                         seed: int = NULL_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Falsification null: permute A across all rows of each state; Y, X, target and moved stay fixed.

    ``a_null`` is then independent of (Y, X, target, moved) given state, so the true effect
    is zero; stratifying by target would let ``a_null`` carry the target/non-target
    exposure contrast into a pooled Q. ``moved`` is returned unchanged, so every state
    keeps its target mover count and the null's delivered shift is the original's.
    """
    a, moved, states = np.asarray(a, dtype=np.float64), np.asarray(moved, dtype=bool), np.asarray(states)
    require(moved.shape == states.shape == a.shape, 'permutation inputs are misaligned')
    rng = np.random.default_rng(seed)
    a_null = a.copy()
    for s in sorted(np.unique(states).tolist()):
        rows = np.flatnonzero(states == s)
        a_null[rows] = a[rng.permutation(rows)]
    return a_null, moved.copy()


# ---------------------------------------------------------------------------
# Learners
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QLearner:
    """Outcome regressor; fold seed = ``seed + fold``; ``context_cap`` bounds training rows."""
    name: str
    factory: RegressorFactory
    seed: int
    context_cap: int | None = None
    salt: str = 'ws-v2-q'


@dataclass(frozen=True)
class GLearner:
    """Origin classifier for the density ratio; fold seed = ``seed + 10 * fold``."""
    name: str
    factory: ClassifierFactory
    seed: int
    original_cap: int | None = None
    score: Literal['proba', 'decision'] = 'proba'
    inner_splits: int = 3
    salt: str = 'a7-v2'
    eval_mode: EvalMode = 'inner_ensemble'


def _version_pin() -> None:
    from oxyformer.models.tabicl_comparator import PACKAGE_PINS
    try:
        version = metadata.version('tabicl')
    except metadata.PackageNotFoundError as exc:
        raise ImportError('tabicl is required for A6-Q / A7-g learners') from exc
    require(version == PACKAGE_PINS['tabicl'], f'tabicl {version} differs from the approved pin')


def tabicl_regressor_factory(checkpoint: str | Path, device: str, n_estimators: int = 8) -> RegressorFactory:
    """A6-Q: frozen TabICLv2 regressor; ``tabicl`` is imported on first construction."""
    def make(seed: int) -> Regressor:
        _version_pin()
        module = import_module('tabicl')
        return module.TabICLRegressor(model_path=str(checkpoint), checkpoint_version=TABICL_REGRESSOR_FILE,
                                      allow_auto_download=False, device=str(device), random_state=seed,
                                      n_estimators=n_estimators)
    return make


def tabicl_classifier_factory(checkpoint: str | Path, device: str, n_estimators: int = 4) -> ClassifierFactory:
    """A7-g: frozen TabICLv2 classifier; ``tabicl`` is imported on first construction."""
    def make(seed: int) -> Classifier:
        _version_pin()
        module = import_module('tabicl')
        return module.TabICLClassifier(model_path=str(checkpoint), checkpoint_version=TABICL_CLASSIFIER_FILE,
                                       allow_auto_download=False, device=str(device), random_state=seed,
                                       n_estimators=n_estimators)
    return make


def gbm_regressor_factory(seed: int) -> Regressor:
    """B0_hist_gbm Q comparator."""
    return HistGradientBoostingRegressor(max_iter=350, max_depth=6, learning_rate=0.05,
                                         min_samples_leaf=20, random_state=seed)


def gbm_classifier_factory(seed: int) -> Classifier:
    """B0_hist_gbm origin classifier."""
    return HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, min_samples_leaf=30,
                                          l2_regularization=1.0, random_state=seed)


def logit_classifier_factory(seed: int) -> Classifier:
    """Smooth regularised logistic origin classifier (deterministic; seed unused)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=300))


def default_q_learners(regressor_checkpoint: str | Path, device: str) -> list[QLearner]:
    return [QLearner('A6-Q', tabicl_regressor_factory(regressor_checkpoint, device, 8), seed=1103,
                     context_cap=MAX_Q_CONTEXT_ROWS),
            QLearner('B0_hist_gbm', gbm_regressor_factory, seed=1103)]


def default_g_learners(classifier_checkpoint: str | Path, device: str) -> list[GLearner]:
    return [GLearner('A7-g', tabicl_classifier_factory(classifier_checkpoint, device, 4), seed=2207,
                     original_cap=MAX_G_ORIGINAL_ROWS),
            GLearner('B0_gbm_origin', gbm_classifier_factory, seed=3301),
            GLearner('B0_logit_origin', logit_classifier_factory, seed=4401, score='decision')]


def default_null_learners(regressor_checkpoint: str | Path, classifier_checkpoint: str | Path,
                          device: str) -> tuple[list[QLearner], list[GLearner]]:
    return ([QLearner('A6-Q', tabicl_regressor_factory(regressor_checkpoint, device, 4), seed=5501,
                      context_cap=MAX_Q_CONTEXT_ROWS)],
            [GLearner('A7-g', tabicl_classifier_factory(classifier_checkpoint, device, 4), seed=6601,
                      original_cap=MAX_G_ORIGINAL_ROWS)])


# ---------------------------------------------------------------------------
# Density ratio by origin classification
# ---------------------------------------------------------------------------

def _raw_logits(model: Any, X: np.ndarray, score: str) -> np.ndarray:
    if score == 'decision':
        return np.asarray(model.decision_function(X), dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(model.predict_proba(X), dtype=np.float64)[:, 1], PROBA_CLIP, 1.0 - PROBA_CLIP)
    return logit(p)


def platt_calibrate_odds(raw_logits_oof: np.ndarray, labels_oof: np.ndarray,
                         raw_logits_eval: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit Platt scaling on out-of-fold logits; return calibrated odds ``r = p / (1 - p)`` at eval rows."""
    model = _fit_platt(raw_logits_oof, labels_oof)
    return _platt_odds(model, raw_logits_eval), dict(slope=float(model.coef_[0, 0]),
                                                     intercept=float(model.intercept_[0]))


def _fit_platt(raw_logits_oof: np.ndarray, labels_oof: np.ndarray, sample_weight: np.ndarray | None = None) -> Any:
    clip = PLATT_LOGIT_CLIP
    model = LogisticRegression(C=PLATT_C, solver='lbfgs')
    model.fit(np.clip(raw_logits_oof, -clip, clip).reshape(-1, 1), np.asarray(labels_oof, dtype=int),
              sample_weight=sample_weight)
    return model


def _platt_odds(model: Any, raw_logits: np.ndarray) -> np.ndarray:
    """Calibrated odds of one eval array under a fitted Platt model (one call per array, never stacked)."""
    clip = PLATT_LOGIT_CLIP
    calibrated = model.decision_function(np.clip(raw_logits, -clip, clip).reshape(-1, 1))
    return np.exp(np.clip(calibrated, *ODDS_LOG_CLIP))


def fit_platt_calibrated_origin(
    F0: np.ndarray, F1: np.ndarray, F_eval: np.ndarray, counties: np.ndarray,
    make_classifier: ClassifierFactory, *, seed: int, ids: np.ndarray | None = None,
    cap: int | None = None, salt: str = 'a7-v2', inner_splits: int = 3,
    score: Literal['proba', 'decision'] = 'proba', eval_mode: EvalMode = 'inner_ensemble',
    F_eval_shifted: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """Density ratio ``dP(A_d, X) / dP(A, X)`` at eval rows by classifying origin (0) vs shifted (1).

    Each original row contributes its factual pair (``F0``, label 0) and shifted pair
    (``F1``, label 1); both carry the row's county. Inner folds group by county, so a
    county's factual and shifted pairs are never split across inner train and
    validation, matching the outer folds' county atomicity. Platt scaling is fitted on
    the inner out-of-fold logits. ``eval_mode='inner_ensemble'`` (default) applies it
    to the mean raw eval logit of the ``inner_splits`` inner models, which were trained
    on the same context size as the logits Platt saw; ``'final_refit'`` (legacy) fits a
    further classifier on every (capped) pair, whose larger context made the transferred
    calibration overconfident in the tails (3-seed A/B, Slurm 176208).

    ``F_eval_shifted`` (the eval rows at ``A + delta``) is scored by the same fitted models
    and Platt calibrator in separate calls, never stacked with ``F_eval``, so the factual
    ratio is bit-for-bit what it is without it even for batch-dependent classifiers; the
    result is then ``(ratio, ratio_shifted, diag)`` instead of ``(ratio, diag)``.
    """
    require(eval_mode in ('inner_ensemble', 'final_refit'), f'unknown eval_mode {eval_mode!r}')
    counties = np.asarray(counties)
    require(len(F0) == len(F1) == len(counties) and F0.shape[1] == F1.shape[1] == F_eval.shape[1],
            'origin-classifier inputs are misaligned')
    require(F_eval_shifted is None or np.shape(F_eval_shifted) == F_eval.shape, 'shifted eval rows are misaligned')
    evals = [F_eval] if F_eval_shifted is None else [F_eval, F_eval_shifted]
    keep = np.arange(len(F0))
    if cap is not None:
        require(ids is not None and len(ids) == len(F0), 'capped origin fits require row ids')
        keep = deterministic_subsample_idx(np.asarray(ids), cap=cap, salt=f'{salt}-{seed}')
    X_pair = np.vstack([F0[keep], F1[keep]])
    y_pair = np.concatenate([np.zeros(len(keep), dtype=int), np.ones(len(keep), dtype=int)])
    c_pair = np.concatenate([counties[keep], counties[keep]])
    require(len(np.unique(c_pair)) >= inner_splits, 'fewer counties than inner folds')

    oof = np.zeros(len(y_pair), dtype=np.float64)
    inner, eval_logits = [], [[] for _ in evals]
    for i, (tr, va) in enumerate(GroupKFold(n_splits=inner_splits).split(X_pair, y_pair, groups=c_pair)):
        shared = set(c_pair[tr].tolist()) & set(c_pair[va].tolist())
        require(not shared, f'inner fold {i} shares counties')
        model = make_classifier(seed + i)
        model.fit(X_pair[tr], y_pair[tr])
        oof[va] = _raw_logits(model, X_pair[va], score)
        if eval_mode == 'inner_ensemble':
            for logits, F in zip(eval_logits, evals):
                logits.append(_raw_logits(model, F, score))
        inner.append(dict(n_train=int(len(tr)), n_val=int(len(va)), shared_counties=len(shared)))
    if eval_mode == 'inner_ensemble':
        raw_evals = [np.mean(logits, axis=0) for logits in eval_logits]
    else:
        final = make_classifier(seed + 99)
        final.fit(X_pair, y_pair)
        raw_evals = [_raw_logits(final, F, score) for F in evals]
    platt = _fit_platt(oof, y_pair)
    diag = dict(slope=float(platt.coef_[0, 0]), intercept=float(platt.intercept_[0]), eval_mode=eval_mode,
                n_originals=int(len(keep)), n_pairs=int(len(y_pair)), inner_folds=inner)
    return (*(_platt_odds(platt, raw) for raw in raw_evals), diag)


# ---------------------------------------------------------------------------
# Cross-fitting
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WithinStateInputs:
    """Eligible (target or training) rows; ``target`` rows are scored, every row may train Q."""
    ids: np.ndarray
    a: np.ndarray
    y: np.ndarray
    X: np.ndarray
    counties: np.ndarray
    states: np.ndarray
    target: np.ndarray
    moved: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.ids)
        require(all(len(v) == n for v in (self.a, self.y, self.X, self.counties, self.states, self.target,
                                          self.moved)), 'within-state inputs are misaligned')
        require(len(set(np.asarray(self.ids).tolist())) == n, 'duplicate row ids')
        require(np.isfinite(self.a).all() and np.isfinite(self.y).all(), 'nonfinite exposure or outcome')
        require(bool(np.asarray(self.target).any()), 'no targets')

    def shifted(self, delta: float) -> np.ndarray:
        return self.a + np.where(self.moved, delta, 0.0)


@dataclass
class CrossFitResult:
    target_ids: np.ndarray
    fold_ids: np.ndarray
    mu_a: dict[str, np.ndarray] = field(default_factory=dict)
    mu_d: dict[str, np.ndarray] = field(default_factory=dict)
    r_a: dict[str, np.ndarray] = field(default_factory=dict)
    r_d: dict[str, np.ndarray] = field(default_factory=dict)    # ratio at the shifted point; r_a on non-movers
    platt: dict[str, list[dict]] = field(default_factory=dict)
    folds: list[dict] = field(default_factory=list)


def _r2(y: np.ndarray, mu: np.ndarray) -> float:
    total = float(np.sum((y - np.mean(y)) ** 2)) if len(y) else 0.0
    return float(1.0 - np.sum((y - mu) ** 2) / total) if total > 0 else float('nan')


def fit_cross_fitted_within_state(
    data: WithinStateInputs, splits: Sequence[tuple[np.ndarray, np.ndarray]], *, delta: float,
    q_learners: Sequence[QLearner], g_learners: Sequence[GLearner],
    all_states: Sequence[Any] | None = None, log: Callable[[str], None] | None = None,
) -> CrossFitResult:
    """Out-of-fold ``mu_a``, ``mu_d``, ``r_a`` and ``r_d`` at every target for each learner.

    Per outer fold: median imputation and state statistics come from the training
    partition only; Q trains on every training row; g trains on training targets
    (the target law), pairing each with its shifted copy. Each g is fitted once per
    fold and scores the factual and shifted eval rows in separate calls
    (``F_eval_shifted``), so ``r_a`` is unchanged and ``r_d`` (the ratio at
    ``(A + delta, X)``, equal to ``r_a`` for rows that stay) costs no extra fit.
    """
    require(np.isfinite(delta) and delta > 0, 'delta must be positive')
    names = [q.name for q in q_learners] + [g.name for g in g_learners]
    require(len(set(q.name for q in q_learners)) == len(q_learners)
            and len(set(g.name for g in g_learners)) == len(g_learners), f'duplicate learner names {names}')
    n = len(data.ids)
    evaluated = np.concatenate([ev for _, ev in splits]) if splits else np.array([], dtype=int)
    require(len(evaluated) == n and set(evaluated.tolist()) == set(range(n)),
            'outer folds must evaluate every row exactly once')
    all_states = sorted(np.unique(data.states).tolist()) if all_states is None else list(all_states)
    target = np.asarray(data.target, dtype=bool)
    t_pos = np.full(n, -1, dtype=int)
    t_pos[target] = np.arange(int(target.sum()))
    n_t = int(target.sum())
    a_d = data.shifted(delta)

    result = CrossFitResult(target_ids=np.asarray(data.ids)[target], fold_ids=np.full(n_t, -1, dtype=int))
    for q in q_learners:
        result.mu_a[q.name], result.mu_d[q.name] = np.zeros(n_t), np.zeros(n_t)
    for g in g_learners:
        result.r_a[g.name], result.r_d[g.name], result.platt[g.name] = np.zeros(n_t), np.zeros(n_t), []

    for fold, (tr, ev) in enumerate(splits):
        started = time.monotonic()
        require(set(data.counties[tr].tolist()).isdisjoint(data.counties[ev].tolist()),
                f'fold {fold} county leakage')
        ev_t, tr_t = ev[target[ev]], tr[target[tr]]
        slots = t_pos[ev_t]
        result.fold_ids[slots] = fold
        moved_ev = data.moved[ev_t]
        record: dict[str, Any] = dict(fold=fold, n_train=int(len(tr)), n_train_targets=int(len(tr_t)),
                                      n_eval_targets=int(len(ev_t)), shared_counties=0, q_context_rows={},
                                      skipped=len(ev_t) == 0)
        if record['skipped']:
            # Nothing to predict: no nuisance is fitted, so the fold costs nothing and changes no target.
            record['seconds'] = time.monotonic() - started
            result.folds.append(record)
            if log is not None:
                log(f'[fold {fold}] skipped: no evaluation targets')
            continue
        imputer = SimpleImputer(strategy='median').fit(data.X[tr])
        X_tr, X_tr_t, X_ev_t = (imputer.transform(data.X[rows]) for rows in (tr, tr_t, ev_t))

        stats = fit_state_stats(data.a[tr], data.states[tr])
        Fq_tr = encode_features_onehot(data.a[tr], X_tr, data.states[tr], stats, all_states)
        Fq_a = encode_features_onehot(data.a[ev_t], X_ev_t, data.states[ev_t], stats, all_states)
        Fq_d = encode_features_onehot(a_d[ev_t], X_ev_t, data.states[ev_t], stats, all_states)
        for q in q_learners:
            keep = (np.arange(len(tr)) if q.context_cap is None else
                    deterministic_subsample_idx(data.ids[tr], cap=q.context_cap, salt=f'{q.salt}-f{fold}'))
            model = q.factory(q.seed + fold)
            model.fit(Fq_tr[keep], data.y[tr][keep])
            mu_a = np.asarray(model.predict(Fq_a), dtype=np.float64).reshape(-1)
            mu_d = np.where(moved_ev, np.asarray(model.predict(Fq_d), dtype=np.float64).reshape(-1), mu_a)
            require(np.isfinite(mu_a).all() and np.isfinite(mu_d).all(), f'{q.name}: nonfinite prediction')
            result.mu_a[q.name][slots], result.mu_d[q.name][slots] = mu_a, mu_d
            record['q_context_rows'][q.name] = int(len(keep))

        if g_learners:
            stats_t = fit_state_stats(data.a[tr_t], data.states[tr_t])
            Fg_0 = encode_features_onehot(data.a[tr_t], X_tr_t, data.states[tr_t], stats_t, all_states)
            Fg_1 = encode_features_onehot(a_d[tr_t], X_tr_t, data.states[tr_t], stats_t, all_states)
            Fg_ev = encode_features_onehot(data.a[ev_t], X_ev_t, data.states[ev_t], stats_t, all_states)
            Fg_ev_d = encode_features_onehot(a_d[ev_t], X_ev_t, data.states[ev_t], stats_t, all_states)
        for g in g_learners:
            ratio, ratio_d, diag = fit_platt_calibrated_origin(
                Fg_0, Fg_1, Fg_ev, data.counties[tr_t], g.factory, seed=g.seed + 10 * fold,
                ids=data.ids[tr_t], cap=g.original_cap, salt=g.salt, inner_splits=g.inner_splits, score=g.score,
                eval_mode=g.eval_mode, F_eval_shifted=Fg_ev_d)
            require(np.isfinite(ratio).all() and (ratio > 0).all() and np.isfinite(ratio_d).all()
                    and (ratio_d > 0).all(), f'{g.name}: invalid density ratio')
            result.r_a[g.name][slots] = ratio
            result.r_d[g.name][slots] = np.where(moved_ev, ratio_d, ratio)
            result.platt[g.name].append(dict(diag, fold=fold))

        record['seconds'] = time.monotonic() - started
        result.folds.append(record)
        if log is not None:
            y_ev = data.y[ev_t]
            q_text = ' '.join(f'{q.name}_R2={_r2(y_ev, result.mu_a[q.name][slots]):.4f}' for q in q_learners)
            g_text = ' '.join(f'{g.name}(mean/max/slope)={result.r_a[g.name][slots].mean():.3f}/'
                              f'{result.r_a[g.name][slots].max():.1f}/{result.platt[g.name][-1]["slope"]:.2f}'
                              for g in g_learners if len(slots))
            log(f'[fold {fold}] ({record["seconds"]:.1f}s) n={len(slots)} {q_text} {g_text}')
    require((result.fold_ids >= 0).all(), 'a target was never evaluated')
    return result


# ---------------------------------------------------------------------------
# Inference and reporting
# ---------------------------------------------------------------------------

def haversine_km(coords_rad: np.ndarray) -> np.ndarray:
    lat, lon = coords_rad[:, 0:1], coords_rad[:, 1:2]
    h = np.sin((lat - lat.T) / 2.0) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin((lon - lon.T) / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def compute_conley_inference(eif_centered: np.ndarray, counties: np.ndarray,
                             county_locs: Mapping[str, tuple[float, float]],
                             bandwidths_km: Sequence[float] = CONLEY_BANDWIDTHS_KM) -> dict:
    """SEs of the mean of ``eif_centered``: iid, county-clustered, and spatial Conley.

    County scores ``U_g = sum_i u_i / n`` enter a Bartlett kernel ``max(0, 1 - d / bw)``
    on county-centroid distance. Counties without a centroid only correlate with
    themselves. Each spatial variance is floored at the clustered variance, so a
    spatial SE is never below the clustered SE. ``s_max`` is the largest county share
    ``U_g^2 / sum U_g^2`` and ``G_eff = 1 / sum s_g^2``.
    """
    eif_centered = np.asarray(eif_centered, dtype=np.float64)
    counties = np.asarray(counties).astype(str)
    n = len(eif_centered)
    require(n > 0 and counties.shape == (n,), 'inference inputs are misaligned')
    u = eif_centered / n
    labels, inverse = np.unique(counties, return_inverse=True)
    U = np.bincount(inverse, weights=u, minlength=len(labels))
    D = float(np.sum(U ** 2))
    shares = U ** 2 / D if D > 0 else np.zeros_like(U)
    concentration = float(np.sum(shares ** 2))
    order = np.argsort(shares, kind='stable')[::-1][:5]
    located = np.asarray([c in county_locs for c in labels.tolist()], dtype=bool)
    coords = np.radians(np.asarray([county_locs[c] if ok else (0.0, 0.0)
                                    for c, ok in zip(labels.tolist(), located)], dtype=np.float64).reshape(-1, 2))
    distance = haversine_km(coords)
    out = dict(se_iid=float(np.sqrt(np.sum(u ** 2))), se_cluster=float(np.sqrt(D)), n_counties=int(len(labels)),
               loc_coverage=float(located.mean()) if len(labels) else 0.0)
    for bw in bandwidths_km:
        K = np.maximum(0.0, 1.0 - distance / bw)
        K[~located, :] = 0.0
        K[:, ~located] = 0.0
        np.fill_diagonal(K, 1.0)
        out[f'se_spatial_{int(bw)}km'] = float(np.sqrt(max(float(U @ (K @ U)), D)))
    out.update(s_max=float(shares.max()) if len(shares) else 0.0,
               g_eff=float(1.0 / concentration) if concentration > 0 else 0.0,
               top5_counties=[dict(county=str(labels[i]), U_g=float(U[i]), s_g=float(shares[i])) for i in order])
    return out


def _normalised_target_weights(weights: np.ndarray | None, n: int) -> np.ndarray:
    if weights is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(weights, dtype=np.float64)
    require(w.shape == (n,) and np.isfinite(w).all() and (w >= 0).all() and (w > 0).any(),
            'target weights must be finite, nonnegative and aligned with a positive sum')
    unit = w / float(w.max())                  # in [0, 1] first: sum(w) overflows for weights near 1e308
    return unit / float(unit.sum())


def design_cluster_dof(states: np.ndarray, *, weights: np.ndarray | None = None,
                       r_a: np.ndarray | None = None) -> dict:
    """Outcome-blind design-based effective number of clusters ``G*_design`` (audit C1).

    Riesz mass per cluster ``v_s = sum_{i in s} q_i^2 (r_a_i - 1)^2`` with ``q`` the
    normalised target weights (uniform by default) and ``r_a`` the estimator's density
    ratio, and ``G*_design = 1 / sum_s (v_s / sum_h v_h)^2``. It reads the design (target
    weights and the outcome-blind ratio) only, never ``Y`` or a realized score, so the
    ``df`` it implies cannot co-vary with the SE it scales. When ``sum_s v_s <= 0`` (e.g.
    ``r_a == 1``) or ``r_a`` is not given it falls back to the equal-target state weight
    mass ``v_s = sum_{i in s} q_i``.
    """
    states = np.asarray(states).astype(str)
    n = len(states)
    require(n > 0 and states.ndim == 1, 'design dof inputs are misaligned')
    q = _normalised_target_weights(weights, n)
    _, inverse = np.unique(states, return_inverse=True)
    inverse = inverse.reshape(-1)
    v, source = None, 'target_mass'
    if r_a is not None:
        r_a = np.asarray(r_a, dtype=np.float64)
        require(r_a.shape == (n,) and np.isfinite(r_a).all(), 'design dof ratios are misaligned or nonfinite')
        v = np.bincount(inverse, weights=q ** 2 * (r_a - 1.0) ** 2)
        source = 'riesz_mass'
    if v is None or not float(v.sum()) > 0.0:
        v, source = np.bincount(inverse, weights=q), 'target_mass'
    shares = v / float(v.sum())
    return dict(g_star_design=float(1.0 / np.sum(shares ** 2)), design_mass_source=source,
                s_max_design=float(shares.max()), n_clusters=int(len(v)))


def compute_state_cluster_inference(eif_centered: np.ndarray, states: np.ndarray, *,
                                    weights: np.ndarray | None = None, r_a: np.ndarray | None = None,
                                    se_floor: float | None = None) -> dict:
    """State-clustered SE of the mean of ``eif_centered`` with a design-based ``CR1 + t`` interval.

    ``U_s = sum_{i in s} eif_centered_i``, ``D = sum_s U_s^2``, ``se_state = sqrt(D) / n`` and
    the realized concentration ``g_eff_state_realized = 1 / sum_s (U_s^2 / D)^2`` (diagnostic
    only: it co-varies with ``se_state``, which made the old ``t(g_eff_state - 1)`` interval
    explode whenever one state dominated the realized scores).

    Degrees of freedom (audit C1) come from :func:`design_cluster_dof` on ``weights`` and
    ``r_a``: ``df_eff = max(G*_design, 2)`` and ``df = min(df_eff - 1, n_states - 1)``, so
    ``df >= 1`` and ``t_crit = t_{0.975}(df) <= 12.706``; ``df < 1`` cannot occur. The CR1
    SE is ``se_state_cr1_unfloored = se_state * sqrt(df_eff / df)`` and the reported
    ``se_state_cr1 = max(se_state_cr1_unfloored, se_floor)``, where callers pass the
    cluster/Conley SE of the same influence function as ``se_floor``. With fewer than two
    states the state variance is degenerate: ``se_state_cr1`` and ``t_crit`` are ``None``.
    A zero state variance with at least two states gives ``se_state_cr1 = max(0, se_floor)``.

    Only rows with positive target weight count: with ``weights``, rows of weight 0 are
    dropped *before* the states are counted, so a state holding no target mass can never turn
    one effective state into two (``se_state`` keeps the caller's ``1 / n`` scaling).
    """
    eif_centered = np.asarray(eif_centered, dtype=np.float64)
    states = np.asarray(states).astype(str)
    n = len(eif_centered)
    require(n > 0 and states.shape == (n,), 'state inference inputs are misaligned')
    require(se_floor is None or (np.isfinite(se_floor) and se_floor >= 0), 'se_floor must be finite and >= 0')
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        require(weights.shape == (n,), 'state inference weights are misaligned')
        require(bool(np.isfinite(weights).all() and (weights >= 0).all()),
                'state inference weights must be finite and nonnegative')          # before any row is dropped
        active = weights > 0
        require(bool(active.any()), 'state inference needs a positive target weight')
        eif_centered, states, weights = eif_centered[active], states[active], weights[active]
        if r_a is not None:
            r_a = np.asarray(r_a, dtype=np.float64)
            require(r_a.shape == (n,), 'state inference ratios are misaligned')
            r_a = r_a[active]
    _, inverse = np.unique(states, return_inverse=True)
    U = np.bincount(inverse.reshape(-1), weights=eif_centered)
    G, D = int(len(U)), float(np.sum(U ** 2))
    shares = np.zeros_like(U) if D <= 0.0 else U ** 2 / D
    realized = None if G < 2 or D <= 0.0 else float(1.0 / np.sum(shares ** 2))
    design = design_cluster_dof(states, weights=weights, r_a=r_a)
    se_state = float(np.sqrt(D) / n)
    floor_value = None if se_floor is None else float(se_floor)
    out = dict(n_states=G, se_state=se_state, s_max_state=float(shares.max()) if G else 0.0,
               g_eff_state_realized=realized, g_star_design=design['g_star_design'],
               design_mass_source=design['design_mass_source'], s_max_design=design['s_max_design'],
               df_source=f'design_{design["design_mass_source"]}', df_eff=None, df=None, df_floored=None,
               se_state_cr1_unfloored=None, se_cluster_floor=floor_value, se_floor_binding=None,
               se_state_cr1=None, t_crit=None)
    if G < 2:
        return out
    df = min(max(design['g_star_design'], DF_EFF_FLOOR) - 1.0, G - 1.0)
    df_eff = df + 1.0
    unfloored = float(se_state * np.sqrt(df_eff / df))
    se_cr1 = unfloored if floor_value is None else max(unfloored, floor_value)
    out.update(df_eff=float(df_eff), df=float(df), df_floored=bool(design['g_star_design'] < DF_EFF_FLOOR),
               se_state_cr1_unfloored=unfloored, se_floor_binding=bool(floor_value is not None
                                                                       and floor_value > unfloored),
               se_state_cr1=float(se_cr1), t_crit=float(student_t.ppf(0.975, df)))
    return out


def _state_cr1_block(beta: float, u_ratio: np.ndarray, states: np.ndarray, r_a: np.ndarray,
                     inference: Mapping[str, Any], *, u_fixed: np.ndarray | None = None,
                     inference_fixed: Mapping[str, Any] | None = None) -> dict:
    """Per-mmHg state ``CR1 + t`` keys for one estimator on its ratio influence ``u_ratio``.

    ``df`` is design-based (:func:`design_cluster_dof` on uniform target weights and the
    estimator's ``r_a``) and the CR1 SE is floored at ``max(se_cluster, se_sp100)`` of the
    same influence function (``inference``), so a state interval is never narrower than the
    municipal/county or 100 km Conley interval. ``u_fixed`` (the fixed-dose influence
    divided by the delivered shift) adds the diagnostic ``se_fixed_dose_state_cr1_per_mmhg``.
    """
    floor = max(float(inference['se_cluster']), float(inference['se_spatial_100km']))
    inf = compute_state_cluster_inference(u_ratio, states, r_a=r_a, se_floor=floor)
    se, t = inf['se_state_cr1'], inf['t_crit']
    block = dict(se_state_per_mmhg=inf['se_state'], se_state_cr1_per_mmhg=se,
                 se_state_cr1_unfloored_per_mmhg=inf['se_state_cr1_unfloored'], se_cluster_floor_per_mmhg=floor,
                 t_crit_state_cr1=t, df_state_cr1=inf['df'], g_star_design=inf['g_star_design'],
                 g_eff_state_realized=inf['g_eff_state_realized'],
                 ci95_state_cr1_t_per_mmhg=None if se is None else [beta - t * se, beta + t * se],
                 state_inference=inf)
    if u_fixed is not None and inference_fixed is not None:
        floor_fixed = max(float(inference_fixed['se_cluster']), float(inference_fixed['se_spatial_100km']))
        fixed = compute_state_cluster_inference(u_fixed, states, r_a=r_a, se_floor=floor_fixed)
        block['se_fixed_dose_state_cr1_per_mmhg'] = fixed['se_state_cr1']
    return block


def riesz_diagnostics(r_a: np.ndarray, r_d: np.ndarray, weights: np.ndarray | None = None) -> dict:
    """Outcome-blind Riesz-representer summaries of one density ratio under target weights ``q``.

    ``nu2_plug = E_q[(r_a - 1)^2]``, ``nu2_orth = E_q[2 (r_d - r_a) - (r_a - 1)^2]`` (the
    orthogonal Riesz norm; ``0`` for the constant ``r == 1``), ``uLSIF = E_q[r_a^2 - 2 r_d]
    = -1 - nu2_orth`` and ``kappa = E_q[r_d] / E_q[r_a^2] - 1``. ``r_d`` is the ratio at the
    shifted point (``r_a`` for rows that stay). Within the float64 error bound of 0
    (:func:`_nu2_orth_window`), ``nu2_orth`` is recomputed in exact rational arithmetic on the
    weights as given (:func:`_exact_nu2_orth`) and rounded once, so its sign is never a rounding
    artefact (e.g. an exact ``2^-55`` that float64 reports as ``0.0``).
    """
    r_a, r_d = np.asarray(r_a, dtype=np.float64), np.asarray(r_d, dtype=np.float64)
    require(r_a.shape == r_d.shape and r_a.ndim == 1 and len(r_a) > 0, 'ratio diagnostics are misaligned')
    q = _normalised_target_weights(weights, len(r_a))
    nu2_orth = float(q @ (2.0 * (r_d - r_a) - (r_a - 1.0) ** 2))
    if abs(nu2_orth) <= _nu2_orth_window(r_a, r_d, q):
        nu2_orth = float(_exact_nu2_orth(r_a, r_d, weights))
    second = float(q @ r_a ** 2)
    kappa = float(q @ r_d) / second - 1.0 if second > 0 else None
    return dict(nu2_plug=float(q @ (r_a - 1.0) ** 2), nu2_orth=nu2_orth, ulsif=float(q @ (r_a ** 2 - 2.0 * r_d)),
                kappa=kappa, abs_kappa=None if kappa is None else abs(kappa))


def _balance_window(r_a: np.ndarray, a: np.ndarray, a_d: np.ndarray, q: np.ndarray, a_bar: float,
                    delivered: float, ratio: float) -> float:
    """Float64 error bound of the centred shift-balance ratio ``E_q[(r_a - 1)(A - A_bar)] / E_q[d - A]``.

    Both dot products carry absolute error up to ``4 (n + 4) eps`` times their absolute-value
    sums, which scale with ``|A|`` (``A_bar`` is rounded at the exposure's magnitude) rather than
    with the delivered shift, so the ratio's error is ``(err_num + |ratio| err_den) / |delivered|``:
    an exposure near 128 mmHg with a ``2^-28`` delivered shift leaves ~1e-3, far above any fixed
    tolerance. At least ``1e-7 (1 + |ratio|)``.
    """
    unit = 4.0 * (len(a) + 4) * float(np.finfo(np.float64).eps)
    err_num = unit * float(q @ ((np.abs(r_a) + 1.0) * (np.abs(a) + abs(a_bar))))
    err_den = unit * float(q @ (np.abs(a_d) + np.abs(a)))
    return max(1e-7 * (1.0 + abs(ratio)), (err_num + abs(ratio) * err_den) / abs(delivered))


def _nu2_orth_window(r_a: np.ndarray, r_d: np.ndarray, q: np.ndarray) -> float:
    """Float64 error bound of ``q @ (2 (r_d - r_a) - (r_a - 1)^2)`` (with normalised ``q``), at least ``1e-12``."""
    scale = float(q @ (2.0 * np.abs(r_d) + 2.0 * np.abs(r_a) + (np.abs(r_a) + 1.0) ** 2))
    return max(1e-12, 4.0 * (len(r_a) + 4) * float(np.finfo(np.float64).eps) * scale)


def _exact_nu2_orth(r_a: np.ndarray, r_d: np.ndarray, weights: np.ndarray | None) -> Fraction:
    """``nu2_orth = (2 sum w r_d - sum w r_a^2) / sum w - 1`` in exact rationals on the float64 inputs."""
    raw = np.ones(len(r_a)) if weights is None else np.asarray(weights, dtype=np.float64)
    fw = [Fraction(float(v)) for v in raw]
    num = sum((wi * (2 * Fraction(float(d)) - Fraction(float(a)) ** 2) for wi, a, d in zip(fw, r_a, r_d)),
              Fraction(0))
    return num / sum(fw, Fraction(0)) - 1


def _tail_balance(a: np.ndarray, a_d: np.ndarray, r_a: np.ndarray, q: np.ndarray, threshold: float,
                  lower: bool) -> dict:
    """Target-mass change in one tail under the shift versus under the ratio reweighting."""
    tail = (lambda x: x <= threshold) if lower else (lambda x: x >= threshold)  # noqa: E731
    base, shifted = float(q @ tail(a)), float(q @ tail(a_d))
    reweighted = float(q @ (r_a * tail(a)))
    shift_change, ratio_change = shifted - base, reweighted - base
    return dict(threshold_mmhg=float(threshold), target_mass=base, shift_change=shift_change,
                ratio_change=ratio_change,
                fraction_reproduced=ratio_change / shift_change if shift_change != 0 else None)


def evaluate_ratio_gate(r_a: np.ndarray, r_d: np.ndarray, a: np.ndarray, a_shifted: np.ndarray, *,
                        weights: np.ndarray | None = None, platt_slopes: Sequence[float] = (),
                        learner: str | None = None,
                        thresholds: Mapping[str, Any] = RATIO_GATE_THRESHOLDS) -> dict:
    """Frozen outcome-blind, target-weighted calibration gate for one origin learner (audit C8).

    Reads target exposures ``a``, their policy values ``a_shifted = d(A, X)``, the
    cross-fitted ratios ``r_a`` (factual) and ``r_d`` (at the shifted point) and the
    per-outer-fold Platt slopes; never ``Y``. With ``q`` the normalised target weights:

    * ``nonnegative``: every ``r_a`` and ``r_d`` is ``>= 0`` (a density ratio cannot be negative);
    * ``platt_slope_positive``: every outer-fold Platt slope is finite and ``> 0`` (an inverted
      origin classifier fails; a NaN slope fails wherever it sits, which ``min`` would miss);
    * ``mass``: ``|E_q[r_a] - 1| <= 0.10``, with ``E_q[r_a - 1]`` summed in exact rational
      arithmetic so rounding ``E_q[r_a]`` before subtracting 1 cannot flip the check;
    * ``centered_shift_balance``: ``|E_q[(r_a - 1)(A - E_q[A])] / E_q[d(A, X) - A] - 1| <= 0.20``
      (the reweighted mean exposure moves by the delivered shift), recomputed in exact rational
      arithmetic whenever the float64 error is within its rounding bound of the threshold
      (:func:`_balance_window`, which grows as ``|A| / |delivered|``);
    * ``nu2_orth_positive``: ``nu2_orth = E_q[2 (r_d - r_a) - (r_a - 1)^2] = -1 - uLSIF > 0``,
      i.e. the learner strictly beats the constant ``r == 1`` in held-out Riesz loss; within the
      float64 error bound of the threshold it is decided on the exact rational
      ``(2 sum w r_d - sum w r_a^2) / sum w - 1`` of the raw weights.

    ``passed`` requires all five. Reported but never gating: ``kappa = E_q[r_d] / E_q[r_a^2]
    - 1`` with the flag ``abs_kappa_within_cap`` (``|kappa| <= 0.25``), ``uLSIF``, and the
    lower/upper tail balance at ``min(A) + 4`` / ``+ 2`` and ``max(A) - 4`` / ``- 2`` mmHg
    (``fraction_reproduced`` is the ratio's tail-mass change over the shift's).
    """
    r_a, r_d = np.asarray(r_a, dtype=np.float64), np.asarray(r_d, dtype=np.float64)
    a, a_d = np.asarray(a, dtype=np.float64), np.asarray(a_shifted, dtype=np.float64)
    n = len(r_a)
    require(n > 0 and r_a.shape == r_d.shape == a.shape == a_d.shape, 'ratio gate inputs are misaligned')
    require(np.isfinite(r_a).all() and np.isfinite(r_d).all() and np.isfinite(a).all() and np.isfinite(a_d).all(),
            'ratio gate inputs must be finite')
    q = _normalised_target_weights(weights, n)
    slopes = [float(s) for s in platt_slopes]
    slopes_ok = bool(slopes) and all(np.isfinite(s) and s > float(thresholds['min_platt_slope']) for s in slopes)
    mean_r = float(q @ r_a)
    max_mass = float(thresholds['max_mass_error'])
    mass_float = abs(float(q @ (r_a - 1.0)))
    # Float64 dot-product error bound; only inside it is E_q[r_a - 1] summed in exact rational arithmetic.
    bound = 4.0 * (n + 2) * np.finfo(np.float64).eps * (1.0 + float(q @ np.abs(r_a - 1.0)))
    if abs(mass_float - max_mass) > bound:
        mass_error, mass_ok = mass_float, mass_float <= max_mass
    else:
        raw = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
        exact = abs(sum((Fraction(float(wi)) * (Fraction(float(ri)) - 1) for wi, ri in zip(raw, r_a)), Fraction(0))
                    / sum(map(Fraction, raw.tolist()), Fraction(0)))
        mass_error, mass_ok = float(exact), exact <= Fraction(max_mass)
    a_bar = float(q @ a)
    delivered = float(q @ (a_d - a))
    centered = float(q @ ((r_a - 1.0) * (a - a_bar)))
    balance_ratio = centered / delivered if delivered != 0 else None
    balance_error = abs(balance_ratio - 1.0) if balance_ratio is not None else None
    max_balance = float(thresholds['max_shift_balance_error'])
    if balance_error is not None and abs(balance_error - max_balance) <= _balance_window(
            r_a, a, a_d, q, a_bar, delivered, balance_ratio):
        # Near the threshold the float64 ratio of two centred dot products can round either way: recompute
        # sum w (r_a - 1)(A - A_bar) / sum w (d - A) exactly in rationals and decide on that.
        raw = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
        fw, fr, fa, fd = ([Fraction(float(v)) for v in x] for x in (raw, r_a, a, a_d))
        total = sum(fw, Fraction(0))
        a_mean = sum((wi * ai for wi, ai in zip(fw, fa)), Fraction(0)) / total
        den = sum((wi * (di - ai) for wi, ai, di in zip(fw, fa, fd)), Fraction(0))
        if den != 0:
            exact_ratio = sum((wi * (ri - 1) * (ai - a_mean) for wi, ri, ai in zip(fw, fr, fa)), Fraction(0)) / den
            balance_ratio, balance_error = float(exact_ratio), abs(exact_ratio - 1)
    if balance_error is None:
        balance_ok = False
    elif isinstance(balance_error, Fraction):
        balance_ok = balance_error <= Fraction(max_balance)
    else:
        balance_ok = balance_error <= max_balance
    if isinstance(balance_error, Fraction):
        balance_error = float(balance_error)
    riesz = riesz_diagnostics(r_a, r_d, weights)
    t = dict(thresholds)
    min_nu2 = float(t['min_nu2_orth'])
    nu2_ok = riesz['nu2_orth'] > min_nu2
    if abs(riesz['nu2_orth'] - min_nu2) <= _nu2_orth_window(r_a, r_d, q):
        nu2_ok = _exact_nu2_orth(r_a, r_d, weights) > Fraction(min_nu2)     # never a rounding artefact
    checks = dict(
        nonnegative=bool((r_a >= 0).all() and (r_d >= 0).all()),
        platt_slope_positive=slopes_ok,
        mass=bool(mass_ok),
        centered_shift_balance=bool(balance_ok),
        nu2_orth_positive=bool(nu2_ok))
    lo, hi = float(a.min()), float(a.max())
    tails = {}
    for offset in t['tail_offsets_mmhg']:
        tails[f'lower_min_plus_{offset:g}mmHg'] = _tail_balance(a, a_d, r_a, q, lo + offset, lower=True)
        tails[f'upper_max_minus_{offset:g}mmHg'] = _tail_balance(a, a_d, r_a, q, hi - offset, lower=False)
    return dict(learner=learner, outcome_blind=True, passed=bool(all(checks.values())),
                checks={k: bool(v) for k, v in checks.items()}, n=n, n_folds=len(slopes),
                platt_slopes=[s if np.isfinite(s) else None for s in slopes],
                min_platt_slope=min(slopes) if slopes and all(np.isfinite(s) for s in slopes) else None,
                n_nonfinite_platt_slopes=int(sum(not np.isfinite(s) for s in slopes)), weighted_mean_r_a=mean_r,
                mass_error=mass_error, delivered_shift_q=delivered, centered_shift_moment=centered,
                shift_balance_ratio=balance_ratio, shift_balance_error=balance_error, **riesz,
                abs_kappa_within_cap=None if riesz['abs_kappa'] is None
                else bool(riesz['abs_kappa'] <= t['kappa_flag_cap']),
                tail_balance=tails, thresholds={k: (list(v) if isinstance(v, tuple) else v) for k, v in t.items()})


def select_g_learner(gates: Mapping[str, Mapping[str, Any]], *,
                     tie_tolerance: float = RATIO_GATE_THRESHOLDS['balance_tie_tolerance']) -> dict:
    """Rank the gate-passing learners; ``inference_tier`` is ``'descriptive_plugin_only'`` when none passes.

    Passing learners are ranked by centered shift-balance error; learners within
    ``tie_tolerance`` of the best remaining error are tied and ordered by held-out
    ``uLSIF`` (lower is better), then by name. The first is ``selected_g_learner`` and the
    tier is ``'doubly_robust'``. A failing learner is never ranked, whatever its ``uLSIF``.
    """
    remaining = sorted(name for name, g in gates.items() if g['passed'])
    ranking = []
    while remaining:
        best = min(gates[name]['shift_balance_error'] for name in remaining)
        tied = [name for name in remaining if gates[name]['shift_balance_error'] <= best + tie_tolerance]
        pick = min(tied, key=lambda name: (gates[name]['ulsif'], gates[name]['shift_balance_error'], name))
        ranking.append(pick)
        remaining.remove(pick)
    return dict(selected_g_learner=ranking[0] if ranking else None,
                inference_tier=INFERENCE_TIERS[0] if ranking else INFERENCE_TIERS[1], ranking=ranking,
                failing=sorted(name for name, g in gates.items() if not g['passed']),
                tie_tolerance=float(tie_tolerance))


def summarize_null_draws(draws: Sequence[float], seeds: Sequence[int], observed: float | None,
                         observed_label: str | None = None, *, primary_observed: float | None = None,
                         primary_label: str | None = None) -> dict:
    """Permutation reference distribution of null per-mmHg estimates (one per seed).

    ``observed`` must be the *same estimator* (the null learners) on the unpermuted data:
    ``p_two_sided = (1 + #{|draw| >= |observed|}) / (1 + B)`` (``None`` without it) and it is
    reported as ``null_observed_per_mmhg``. ``primary_observed`` (the primary combination, which
    may use other learners, ensemble sizes or seeds) is reported as ``observed_per_mmhg`` for
    reference only and never enters the p-value. ``sd_per_mmhg`` uses ``ddof=1`` and is ``None``
    for a single draw, which is a falsification check, not a reference distribution.
    """
    d = np.asarray(draws, dtype=np.float64)
    require(len(d) > 0 and len(d) == len(seeds) and np.isfinite(d).all(), 'null draws are empty or nonfinite')
    p = None
    if observed is not None and np.isfinite(observed):
        p = float((1 + int(np.sum(np.abs(d) >= abs(float(observed))))) / (1 + len(d)))
    return dict(n_perms=int(len(d)), mean_per_mmhg=float(d.mean()),
                sd_per_mmhg=float(d.std(ddof=1)) if len(d) > 1 else None, p_two_sided=p,
                null_observed_per_mmhg=None if observed is None else float(observed), observed_label=observed_label,
                observed_per_mmhg=None if primary_observed is None else float(primary_observed),
                primary_label=primary_label, draws=[float(v) for v in d], seeds=[int(s) for s in seeds])


def _landing_ess(r_a: np.ndarray) -> tuple[float, float]:
    """Kish ESS of the positive excess weights ``max(r_a - 1, 0)``, and its percentage of their count."""
    excess = np.maximum(r_a - 1.0, 0.0)
    positive = excess[excess > 0]
    if not len(positive):
        return 0.0, 0.0
    ess = float(positive.sum() ** 2 / np.sum(positive ** 2))
    return ess, float(100.0 * ess / len(positive))


def _wmse(r_a: np.ndarray, residual_sq: np.ndarray) -> float:
    w = (r_a - 1.0) ** 2
    return float(np.sum(w * residual_sq) / np.sum(w)) if np.sum(w) > 0 else float(np.mean(residual_sq))


def score_within_state_estimate(
    label: str, y: np.ndarray, mu_a: np.ndarray, mu_d: np.ndarray, r_a: np.ndarray, fold_ids: np.ndarray,
    counties: np.ndarray, county_locs: Mapping[str, tuple[float, float]], delivered_shift: float,
    flags: np.ndarray | None = None, *, moved: np.ndarray | None = None, delta: float | None = None,
    states: np.ndarray | None = None,
) -> dict:
    """One-step and Hajek estimates per delivered mmHg with every permanent reporting invariant.

    ``psi = mean(mu_d - mu_a + (r_a - 1)(y - mu_a))`` and ``beta = psi / s_bar`` with the
    delivered shift ``s_bar = mean(s)``, ``s_i = delta * moved_i`` (every row receives
    ``delivered_shift`` when ``moved`` / ``delta`` are not given). Flag strata (USALEEP
    abridged life-table flag 1 vs 3) are post-hoc descriptive only; the flag is never a model
    feature. Each stratum is normalised by the shift delivered within it (``None`` per-mmHg
    values when nothing in the stratum moves), with the same ratio influence and the same
    exact-proportionality recheck (:func:`_exact_proportional`) as the full sample.

    Variance (audit C9). ``s_bar`` is estimated from the same rows, so every SE (iid,
    county-clustered, Conley 50/100/250 km and state ``CR1 + t``) aggregates the ratio
    influence function ``u_i = (phi_i - beta s_i) / s_bar`` (one-step) or
    ``[(phi^H_i - psi^H) - beta^H (s_i - s_bar)] / s_bar`` (Hajek), matching
    ``anchors.per_mmhg_influence`` and :func:`_robustness_blocks`' ``loo_state``. A
    zero-noise linear shift ``phi = beta s`` therefore has SE exactly 0. ``inference`` holds
    these per-mmHg SEs; the legacy fixed-dose SEs (numerator SE / ``s_bar``, valid only for a
    fixed-geography target) are kept as ``se_fixed_dose_*`` with ``inference_fixed_dose``
    in numerator units.

    ``hajek_one_step`` normalises the ratio by its mean: it is the weighted-intercept
    identity-link TMLE (``estimator='hajek_weighted_intercept_identity_tmle'``).

    When ``states`` (aligned with the rows) is given, both blocks also carry the state
    ``CR1 + t`` interval of :func:`_state_cr1_block` (design-based ``df``, cluster/Conley floor).
    """
    y, mu_a, mu_d, r_a = (np.asarray(v, dtype=np.float64) for v in (y, mu_a, mu_d, r_a))
    fold_ids, counties = np.asarray(fold_ids), np.asarray(counties)
    n = len(y)
    require(all(len(v) == n for v in (mu_a, mu_d, r_a, fold_ids, counties)), 'scoring inputs are misaligned')
    require(np.isfinite(delivered_shift) and delivered_shift > 0, 'delivered shift must be positive')
    require(np.isfinite(r_a).all() and (r_a >= 0).all() and float(np.mean(r_a)) > 0,
            'density ratio must be finite and nonnegative with a positive mean')
    require((moved is None) == (delta is None), 'moved and delta are supplied together')
    if moved is None:
        shift_per_row = np.full(n, float(delivered_shift))
        s_bar = float(delivered_shift)
    else:
        moved = np.asarray(moved, dtype=bool)
        require(moved.shape == (n,) and np.isfinite(delta) and delta > 0, 'moved or delta is invalid')
        shift_per_row = np.where(moved, float(delta), 0.0)
        # The row shifts define s_bar (their exact mean, rounded once); the caller's figure is only checked, so a
        # rounded delivered_shift (e.g. 0.333333333) can never break an exactly proportional shift.
        s_bar = exact_delivered_shift(delta, int(moved.sum()), n)
        require(abs(s_bar - delivered_shift) <= 1e-9 * max(1.0, delivered_shift),
                'delivered shift differs from delta * mean(moved)')
    plugin = mu_d - mu_a
    correction = (r_a - 1.0) * (y - mu_a)
    eif = plugin + correction
    psi = float(np.mean(eif))
    beta = psi / s_bar
    # Uncentred ratio residual first, centred second: when phi == beta s identically it is exactly 0.0,
    # where eif - psi - beta (s - s_bar) leaves float64 cancellation residue.
    resid = eif - beta * shift_per_row
    beta, resid = _exact_proportional(eif, shift_per_row, beta, resid)
    u_ratio = (resid - float(np.mean(resid))) / s_bar
    inf = compute_conley_inference(u_ratio, counties, county_locs)
    inf_fixed = compute_conley_inference(eif - psi, counties, county_locs)
    # Hajek: psi = mean(plugin) + mean(r e) / mean(r) - mean(e), e = y - mu_a, c = mean(r e) / mean(r). Its
    # influence carries the delta-method term for mean(r): (r / r_bar)(e - c) - e + c = ((r - r_bar) / r_bar)(e - c).
    mean_r = float(r_a[0]) if bool((r_a == r_a[0]).all()) else float(np.mean(r_a))   # a constant is its own mean
    residual = y - mu_a
    # A constant residual is its own ratio-weighted mean (exactly): e - c is then exactly 0 on every row.
    c_hajek = (float(residual[0]) if bool((residual == residual[0]).all())
               else float(np.mean(r_a * residual)) / mean_r)
    # Uncentred Hajek row score phi^H = plugin + ((r - r_bar) / r_bar)(e - c), mean psi^H: the augmentation is one
    # product, never (r / r_bar)(e - c) - e with c re-added, so a constant ratio leaves exactly the plug-in.
    phi_hajek = plugin + ((r_a - mean_r) / mean_r) * (residual - c_hajek)
    psi_hajek = float(np.mean(phi_hajek))
    beta_hajek = psi_hajek / s_bar
    eif_hajek_c = phi_hajek - psi_hajek
    resid_hajek = phi_hajek - beta_hajek * shift_per_row
    beta_hajek, resid_hajek = _exact_proportional(phi_hajek, shift_per_row, beta_hajek, resid_hajek)
    u_ratio_hajek = (resid_hajek - float(np.mean(resid_hajek))) / s_bar
    inf_hajek = compute_conley_inference(u_ratio_hajek, counties, county_locs)
    inf_hajek_fixed = compute_conley_inference(eif_hajek_c, counties, county_locs)
    residual_sq = (y - mu_a) ** 2
    ess, ess_pct = _landing_ess(r_a)
    per_mmhg = lambda v: v / s_bar  # noqa: E731

    per_fold = {}
    for f in np.unique(fold_ids).tolist():
        m = fold_ids == f
        ess_f, ess_pct_f = _landing_ess(r_a[m])
        per_fold[str(f)] = dict(n=int(m.sum()), plugin=float(np.mean(plugin[m])),
            correction=float(np.mean(correction[m])), one_step=float(np.mean(eif[m])),
            r2=_r2(y[m], mu_a[m]), wmse=_wmse(r_a[m], residual_sq[m]), mean_r_a=float(np.mean(r_a[m])),
            max_r_a=float(np.max(r_a[m])), landing_ess=ess_f, landing_ess_pct=ess_pct_f)

    strata = {}
    if flags is not None:
        flags = np.asarray(flags)
        require(flags.shape == (n,), 'flags are misaligned')
        for flag in (1, 3):
            m = flags == flag
            if m.sum() >= MIN_STRATUM_ROWS:
                est = float(np.mean(eif[m]))
                # The stratum's exact row-shift mean, as the full sample's s_bar (a constant shift is itself).
                stratum_shift = (exact_delivered_shift(delta, int(moved[m].sum()), int(m.sum()))
                                 if moved is not None else s_bar)
                se_c = se_100 = per_stratum = None
                if stratum_shift > 0:
                    b = est / stratum_shift
                    resid_f = eif[m] - b * shift_per_row[m]
                    b, resid_f = _exact_proportional(eif[m], shift_per_row[m], b, resid_f)   # as the full sample
                    u_f = (resid_f - float(np.mean(resid_f))) / stratum_shift
                    inf_f = compute_conley_inference(u_f, counties[m], county_locs)
                    se_c, se_100, per_stratum = inf_f['se_cluster'], inf_f['se_spatial_100km'], b
                strata[f'flag_{flag}'] = dict(n=int(m.sum()), delivered_shift_mmhg=stratum_shift,
                    plugin=float(np.mean(plugin[m])), correction=float(np.mean(correction[m])), one_step=est,
                    per_mmhg=per_stratum, se_cluster_per_mmhg=se_c, se_sp100_per_mmhg=se_100)

    def ses(prefix: str, src: Mapping[str, Any], scale: Callable[[float], float]) -> dict:
        return {f'{prefix}iid_per_mmhg': scale(src['se_iid']), f'{prefix}cluster_per_mmhg': scale(src['se_cluster']),
                f'{prefix}sp50_per_mmhg': scale(src['se_spatial_50km']),
                f'{prefix}sp100_per_mmhg': scale(src['se_spatial_100km']),
                f'{prefix}sp250_per_mmhg': scale(src['se_spatial_250km'])}

    ident = lambda v: v  # noqa: E731
    sp100, sp100_h = inf['se_spatial_100km'], inf_hajek['se_spatial_100km']
    state_one_step = state_hajek = {}
    if states is not None:
        states = np.asarray(states)
        require(states.shape == (n,), 'states are misaligned')
        state_one_step = _state_cr1_block(beta, u_ratio, states, r_a, inf, u_fixed=(eif - psi) / s_bar,
                                          inference_fixed=_scaled_inference(inf_fixed, s_bar))
        state_hajek = _state_cr1_block(beta_hajek, u_ratio_hajek, states, r_a, inf_hajek,
                                       u_fixed=eif_hajek_c / s_bar,
                                       inference_fixed=_scaled_inference(inf_hajek_fixed, s_bar))
    return dict(
        label=label, n=n, delivered_shift_mmhg=s_bar, r2=_r2(y, mu_a),
        wmse=_wmse(r_a, residual_sq), mean_r_a=mean_r, p99_r_a=float(np.percentile(r_a, 99)),
        max_r_a=float(np.max(r_a)), landing_ess=ess, landing_ess_pct=ess_pct,
        plugin=float(np.mean(plugin)), correction=float(np.mean(correction)),
        one_step=dict(psi=psi, per_mmhg=beta, variance='ratio_influence', **ses('se_', inf, ident),
                      ci95_sp100_per_mmhg=[beta - Z95 * sp100, beta + Z95 * sp100], inference=inf,
                      **ses('se_fixed_dose_', inf_fixed, per_mmhg), inference_fixed_dose=inf_fixed,
                      **state_one_step),
        hajek_one_step=dict(psi=psi_hajek, per_mmhg=beta_hajek, estimator='hajek_weighted_intercept_identity_tmle',
                            variance='ratio_influence', **ses('se_', inf_hajek, ident),
                            ci95_sp100_per_mmhg=[beta_hajek - Z95 * sp100_h, beta_hajek + Z95 * sp100_h],
                            inference=inf_hajek, **ses('se_fixed_dose_', inf_hajek_fixed, per_mmhg),
                            inference_fixed_dose=inf_hajek_fixed, **state_hajek),
        per_fold=per_fold, flag_stratified_descriptive=strata)


def exact_delivered_shift(delta: float, n_movers: int, n: int) -> float:
    """``delta * n_movers / n`` in exact rationals, rounded once (``1.5 * 1 / 5`` is exactly ``0.3``)."""
    require(n > 0 and 0 <= n_movers <= n, 'invalid mover count')
    return float(Fraction(float(delta)) * int(n_movers) / int(n))


def _exact_proportional(phi: np.ndarray, shifts: np.ndarray, beta: float,
                        resid: np.ndarray) -> tuple[float, np.ndarray]:
    """``(beta, resid)``, made exact when ``phi`` is exactly proportional to the row shifts.

    When the float64 residual ``phi - beta s`` is within ``1e-12 max(1, max |phi|)`` of zero, the
    check ``phi_i * mean(s) == mean(phi) * s_i`` is redone in exact rational arithmetic on every
    row; if it holds, ``beta = mean(phi) / mean(s)`` (rounded once) and the residual is exactly
    zero, so an exactly linear zero-noise shift has SE exactly 0 (``0.06 / 0.6`` would otherwise
    leave a one-ulp residue). Any other case is returned unchanged.
    """
    if not len(phi) or float(np.max(np.abs(resid))) > 1e-12 * max(1.0, float(np.max(np.abs(phi)))):
        return beta, resid
    fphi, fs = [Fraction(float(v)) for v in phi], [Fraction(float(v)) for v in shifts]
    phi_mean, s_mean = sum(fphi, Fraction(0)) / len(fphi), sum(fs, Fraction(0)) / len(fs)
    if s_mean == 0 or any(p * s_mean != phi_mean * s for p, s in zip(fphi, fs)):
        return beta, resid
    return float(phi_mean / s_mean), np.zeros_like(resid)


def _scaled_inference(inf: Mapping[str, Any], s_bar: float) -> dict:
    """The cluster and 100 km Conley SEs of a numerator inference, per delivered mmHg (fixed dose)."""
    return dict(se_cluster=float(inf['se_cluster']) / s_bar, se_spatial_100km=float(inf['se_spatial_100km']) / s_bar)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _robustness_blocks(scored: Mapping[str, Any], y: np.ndarray, mu_a: np.ndarray, mu_d: np.ndarray,
                       r_a: np.ndarray, r_d: np.ndarray, moved: np.ndarray, delta: float, counties: np.ndarray,
                       states: np.ndarray, *, ratio_gate_passed: bool = False) -> dict:
    """Robustness diagnostics for one scored estimate (:mod:`oxyformer.explore.robustness`).

    ``cv_tmle``: the legacy identity-link ``r_d``-covariate CV-TMLE on the same nuisances,
    flagged ``diagnostic_only`` (audit C3: its gap to the one-step is ``P_q(r_a e) * kappa``,
    so it is reported beside ``kappa`` / ``uLSIF``, never as a confirmation; the
    weighted-intercept identity TMLE is ``hajek_one_step``). Its SEs use the ratio
    influence (``row_shifts``). ``loo_state`` / ``loo_county``: exact leave-one-group-out
    re-estimates per delivered mmHg (``None`` with fewer than two groups).
    ``confounding_bounds``: Chernozhukov et al. (2026) nonparametric DML/Riesz OVB bounds
    (:func:`robustness.compute_dml_ovb_bounds`; ``None`` robustness values unless the
    estimate's ratio gate passed), with ``rv_q1_alpha`` on the floored state ``CR1 + t``
    interval (else the Sp-100 interval). No ``df_eff - 1`` OLS Cinelli-Hazlett value is emitted.
    """
    from oxyformer.explore import robustness    # lazy: robustness imports this module

    delivered = float(scored['delivered_shift_mmhg'])
    shifts = np.where(moved, float(delta), 0.0)
    phi = (mu_d - mu_a) + (r_a - 1.0) * (y - mu_a)
    loo = {key: robustness.leave_one_group_out_audit(phi, groups, delivered_shift=delivered, row_shifts=shifts)
           if len(np.unique(groups)) >= 2 else None
           for key, groups in (('loo_state', states), ('loo_county', counties))}
    o = scored['one_step']
    ci = o.get('ci95_state_cr1_t_per_mmhg') or o['ci95_sp100_per_mmhg']
    bounds = robustness.compute_dml_ovb_bounds(
        y, mu_a, r_a, r_d, estimate_per_mmhg=o['per_mmhg'], delivered_shift=delivered, clusters=counties,
        ratio_gate_passed=ratio_gate_passed, ci95_per_mmhg=ci,
        ci_source='state_cr1_t' if o.get('ci95_state_cr1_t_per_mmhg') else 'conley_sp100', outcome_kind='continuous')
    return dict(cv_tmle=robustness.cv_tmle_confirmation(y, mu_a, mu_d, r_a, r_d, delivered_shift=delivered,
                                                        clusters=counties, states=states, row_shifts=shifts),
                confounding_bounds=bounds, **loo)


DEFAULT_COMBOS = (
    (PRIMARY_LABEL, 'A6-Q', 'A7-g'),
    ('A6-Q + B0_gbm_origin (g sensitivity)', 'A6-Q', 'B0_gbm_origin'),
    ('A6-Q + B0_logit_origin (smooth g sensitivity)', 'A6-Q', 'B0_logit_origin'),
    ('B0_hist_gbm + A7-g (Q sensitivity)', 'B0_hist_gbm', 'A7-g'),
    ('B0_hist_gbm + B0_gbm_origin (classical)', 'B0_hist_gbm', 'B0_gbm_origin'),
)


def _ratio_gates(fits: CrossFitResult, names: Sequence[str], a_t: np.ndarray, a_d_t: np.ndarray) -> dict[str, dict]:
    return {name: evaluate_ratio_gate(fits.r_a[name], fits.r_d[name], a_t, a_d_t, learner=name,
                                      platt_slopes=[p['slope'] for p in fits.platt[name]]) for name in names}


def min_training_target_counties(splits: Sequence[tuple[np.ndarray, np.ndarray]], counties: np.ndarray,
                                 target: np.ndarray) -> int:
    """The fewest distinct target counties any active fold (evaluating >=1 target) trains on."""
    counties, target = np.asarray(counties), np.asarray(target, dtype=bool)
    counts = [len(np.unique(counties[tr[target[tr]]])) for tr, ev in splits if np.any(target[ev])]
    return min(counts) if counts else 0


def _null_folds_feasible(splits: Sequence[tuple[np.ndarray, np.ndarray]], counties: np.ndarray,
                         target: np.ndarray, required: int, ids: np.ndarray | None,
                         g_learners: Sequence[Any]) -> bool:
    """Every active fold (evaluating >=1 target) trains on ``required`` target counties, also after each capped g's cap.

    A g with ``original_cap`` keeps ``deterministic_subsample_idx(ids, cap, f'{salt}-{seed + 10 fold}')``
    of a fold's training targets (as :func:`fit_cross_fitted_within_state` and the anchors' g fits
    draw it); those rows must still span ``g.inner_splits`` counties.
    """
    if min_training_target_counties(splits, counties, target) < required:
        return False
    for g in g_learners:
        cap = getattr(g, 'original_cap', None)
        if cap is None or ids is None:
            continue
        for fold, (tr, ev) in enumerate(splits):
            if not np.any(target[ev]):
                continue
            tr_t = tr[target[tr]]
            keep = deterministic_subsample_idx(ids[tr_t], cap=int(cap), salt=f'{g.salt}-{g.seed + 10 * fold}')
            if len(np.unique(counties[tr_t][keep])) < int(g.inner_splits):
                return False
    return True


def null_draw_folds(counties: np.ndarray, states: np.ndarray, a_null: np.ndarray, n_splits: int,
                    target: np.ndarray, required: int, observed: Sequence[tuple[np.ndarray, np.ndarray]], *,
                    ids: np.ndarray | None = None, g_learners: Sequence[Any] = ()) -> tuple[list, str]:
    """One permutation draw's (or the unpermuted null refit's) outer folds and how they were built.

    ``'exposure_balanced'``: rebuilt from the draw's own exposures, as the observed folds were.
    When that leaves some fold fewer than ``required`` training target counties (the g learners'
    inner folds), or fewer than ``g.inner_splits`` after a capped g's deterministic cap (``ids``,
    ``g_learners``), ``'target_balanced'``: target and other counties balanced separately, which
    trains every fold on at least ``T - ceil(T / n_splits)`` target counties, never fewer than the
    observed folds did. ``'observed'``: the observed folds, only if even that falls short.
    """
    counties, target = np.asarray(counties), np.asarray(target, dtype=bool)
    ids = None if ids is None else np.asarray(ids)

    def _try_rotations(cand: Sequence[tuple[np.ndarray, np.ndarray]]) -> list | None:
        from itertools import islice, permutations
        base = list(cand)
        k = len(base)
        for perm in islice(permutations(range(k)), 1, 121):
            rot = [base[i] for i in perm]
            if _null_folds_feasible(rot, counties, target, required, ids, g_learners):
                return rot
        return None

    exp_splits = make_balanced_county_folds(counties, states, a_null, n_splits, target=None)
    if _null_folds_feasible(exp_splits, counties, target, required, ids, g_learners):
        return exp_splits, 'exposure_balanced'
    tgt_splits = make_balanced_county_folds(counties, states, a_null, n_splits, target=target)
    if _null_folds_feasible(tgt_splits, counties, target, required, ids, g_learners):
        return tgt_splits, 'target_balanced'
    if _null_folds_feasible(observed, counties, target, required, ids, g_learners):
        return list(observed), 'observed'
    for scheme, cand in (('exposure_balanced', exp_splits), ('target_balanced', tgt_splits), ('observed', observed)):
        ok = _try_rotations(cand)
        if ok is not None:
            return ok, scheme
    # Deterministic tie-order search over county labels preserving state & exposure balance when a cap collapses a fold.
    uniq_c, inv_c = np.unique(counties, return_inverse=True)
    n_c = len(uniq_c)
    rng = np.random.default_rng(20261203)
    for _ in range(min(64, max(8, n_c * 2))):
        perm_names = np.asarray([f'{r:08d}' for r in rng.permutation(n_c)], dtype=object)
        remapped = perm_names[inv_c]
        for balance in (None, target):
            cand = make_balanced_county_folds(remapped, states, a_null, n_splits, target=balance)
            if _null_folds_feasible(cand, counties, target, required, ids, g_learners):
                return cand, 'target_balanced' if balance is not None else 'exposure_balanced'
            ok = _try_rotations(cand)
            if ok is not None:
                return ok, 'target_balanced' if balance is not None else 'exposure_balanced'
    return list(observed), 'observed'


def _indicator(values: Any, name: str) -> np.ndarray:
    """A boolean mask from a boolean or 0/1 (int or float) indicator; anything else raises."""
    v = np.asarray(values)
    if v.dtype == bool:
        return v
    require(v.ndim == 1 and bool(np.isin(v, (0, 1)).all()), f'{name} must be a boolean or 0/1 indicator')
    return v == 1


def run_within_state(
    data: WithinStateInputs, *, delta: float, county_locs: Mapping[str, tuple[float, float]],
    q_learners: Sequence[QLearner], g_learners: Sequence[GLearner],
    null_learners: tuple[Sequence[QLearner], Sequence[GLearner]] | None = None,
    combos: Sequence[tuple[str, str, str]] = DEFAULT_COMBOS, flags: np.ndarray | None = None,
    inference_states: np.ndarray | None = None,
    n_splits: int = 5, null_seed: int = NULL_SEED, n_null_perms: int = 1,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Cross-fit every learner on shared folds, then score each (Q, g) combination and the null.

    ``flags`` aligns with the target rows. ``inference_states`` (default ``data.states``)
    gives the state cluster labels used for state-clustered CR1 inference, allowing no-FE
    comparisons to keep geographic state clustering.

    Ratio gate (audit C8). Before any estimate is scored, :func:`evaluate_ratio_gate`
    checks every g learner on its cross-fitted ratios (uniform target weights); each
    result carries its g's ``ratio_gate`` and ``inference_tier``, and the run reports
    ``ratio_gates``, ``selected_g_learner`` and ``inference_tier``
    (:func:`select_g_learner`; ``'descriptive_plugin_only'`` when no learner passes).

    Nulls. Each of ``n_null_perms`` draws permutes A within state with seed
    ``null_seed + k`` (moved fixed), rebuilds the exposure-balanced outer folds from its own
    exposures (:func:`null_draw_folds`, which never starves the null g learners' inner folds;
    ``null_fold_schemes`` records the recipe used) and scores the null's first Q with its first g. Draw 0 is reported in full as ``NULL_LABEL``; ``null_distribution``
    (:func:`summarize_null_draws`) compares all draws with the *same* null estimator on the
    unpermuted data (``null_observed_per_mmhg``): the primary combination's value is reused only
    when a combination uses the identical null learner objects (same config and seeds),
    otherwise the null learners are cross-fitted once more on the unpermuted data. The primary
    estimate is reported beside it (``observed_per_mmhg``) but never enters the p-value. The
    default ``n_null_perms=1`` keeps offline tests fast; production runners pass
    ``N_NULL_PERMS_PRODUCTION`` (20).

    Every scored result also carries the robustness diagnostics of
    :func:`_robustness_blocks`: ``cv_tmle`` (diagnostic only), ``loo_state``, ``loo_county``
    and ``confounding_bounds``.
    """
    require(n_splits >= 2, 'at least two outer folds required')
    require(isinstance(n_null_perms, (int, np.integer)) and n_null_perms >= 1, 'n_null_perms must be >= 1')
    labels = [label for label, _, _ in combos]
    require(len(set(labels)) == len(labels), f'duplicate combination labels {labels}')
    require(null_learners is None or NULL_LABEL not in labels,
            f'a combination may not be labelled {NULL_LABEL!r} when the permutation null is run')
    inf_states = np.asarray(data.states if inference_states is None else inference_states)
    require(len(inf_states) == len(data.a), 'inference_states is misaligned')
    # Boolean masks first: a 0/1 float target cannot index, and a 0/1 int one would index rows 0 and 1.
    target, moved = _indicator(data.target, 'target'), _indicator(data.moved, 'moved')
    data = replace(data, target=target, moved=moved)        # every later use (fits, nulls, shifts) sees masks
    obs_raw = make_balanced_county_folds(data.counties, data.states, data.a, n_splits)
    req_obs = max((int(g.inner_splits) for g in g_learners), default=1)
    splits, _ = null_draw_folds(data.counties, data.states, data.a, n_splits, target, req_obs, obs_raw,
                                ids=data.ids, g_learners=g_learners)
    all_states = sorted(np.unique(data.states).tolist())
    n_t = int(target.sum())
    n_m = int(moved[target].sum())
    require(n_m > 0, 'no movers among targets')
    delivered = exact_delivered_shift(delta, n_m, n_t)          # the scorer's own s_bar, bitwise
    fits = fit_cross_fitted_within_state(data, splits, delta=delta, q_learners=q_learners,
                                         g_learners=g_learners, all_states=all_states, log=log)
    y_t, c_t, s_t = data.y[target], np.asarray(data.counties)[target], inf_states[target]
    a_t = data.a[target]
    gates = _ratio_gates(fits, [g.name for g in g_learners], a_t, data.shifted(delta)[target])
    selection = select_g_learner(gates)
    results = {}
    unpermuted: dict[tuple[str, str], tuple[str, float]] = {}      # (Q, g) -> (label, per-mmHg estimate)
    for label, q, g in combos:
        require(q in fits.mu_a and g in fits.r_a, f'{label}: unknown learner {q} or {g}')
        results[label] = score_within_state_estimate(label, y_t, fits.mu_a[q], fits.mu_d[q], fits.r_a[g],
                                                     fits.fold_ids, c_t, county_locs, delivered, flags,
                                                     moved=data.moved[target], delta=delta, states=s_t)
        results[label].update(_robustness_blocks(results[label], y_t, fits.mu_a[q], fits.mu_d[q], fits.r_a[g],
                                                 fits.r_d[g], data.moved[target], delta, c_t, s_t,
                                                 ratio_gate_passed=gates[g]['passed']),
                              g_learner=g, ratio_gate=gates[g],
                              inference_tier=INFERENCE_TIERS[0] if gates[g]['passed'] else INFERENCE_TIERS[1])
        unpermuted.setdefault((q, g), (label, results[label]['one_step']['per_mmhg']))
    null = null_distribution = null_gate = fold_schemes = None
    null_delivered = None
    if null_learners is not None:
        nq, ng = null_learners
        require(bool(nq) and bool(ng), 'null requires a Q and a g learner')
        qn, gn = nq[0].name, ng[0].name
        required = max([int(getattr(g, 'inner_splits', 2)) for g in ng] + [2])
        draws, seeds, fold_schemes = [], [], []
        for k in range(int(n_null_perms)):
            seed_k = int(null_seed) + k
            a_null, moved_null = permute_within_state(data.a, data.moved, data.states, seed_k)
            null_data = WithinStateInputs(ids=data.ids, a=a_null, y=data.y, X=data.X, counties=data.counties,
                                          states=data.states, target=data.target, moved=moved_null)
            # The folds are exposure-balanced: each draw rebuilds them from its own exposures, as the observed
            # statistic did, unless that would starve the g learners' inner folds of target counties.
            splits_k, scheme_k = null_draw_folds(data.counties, data.states, a_null, n_splits, target, required,
                                                 splits, ids=data.ids, g_learners=ng)
            fold_schemes.append(scheme_k)
            fit_k = fit_cross_fitted_within_state(null_data, splits_k, delta=delta,
                                                  q_learners=nq if k == 0 else nq[:1],
                                                  g_learners=ng if k == 0 else ng[:1], all_states=all_states, log=log)
            d_k = exact_delivered_shift(delta, int(moved_null[target].sum()), n_t)   # as `delivered`, bitwise
            score_k = score_within_state_estimate(
                NULL_LABEL, y_t, fit_k.mu_a[qn], fit_k.mu_d[qn], fit_k.r_a[gn], fit_k.fold_ids, c_t, county_locs,
                d_k, flags, moved=moved_null[target], delta=delta, states=s_t)
            draws.append(score_k['one_step']['per_mmhg'])
            seeds.append(seed_k)
            if k == 0:
                null, null_delivered = fit_k, d_k
                null_gate = _ratio_gates(fit_k, [gn], a_null[target], null_data.shifted(delta)[target])[gn]
                score_k.update(_robustness_blocks(
                    score_k, y_t, fit_k.mu_a[qn], fit_k.mu_d[qn], fit_k.r_a[gn], fit_k.r_d[gn], moved_null[target],
                    delta, c_t, s_t, ratio_gate_passed=null_gate['passed']), g_learner=gn, ratio_gate=null_gate,
                    inference_tier=INFERENCE_TIERS[0] if null_gate['passed'] else INFERENCE_TIERS[1])
                results[NULL_LABEL] = score_k
        reference = PRIMARY_LABEL if PRIMARY_LABEL in results else (combos[0][0] if combos else None)
        primary_observed = results[reference]['one_step']['per_mmhg'] if reference is not None else None
        q_of, g_of = {q.name: q for q in q_learners}, {g.name: g for g in g_learners}
        same = next((key for key in unpermuted if q_of.get(key[0]) is nq[0] and g_of.get(key[1]) is ng[0]), None)
        # Always determine the draws' fold recipe on the unpermuted exposures first.
        splits_0, _ = null_draw_folds(data.counties, data.states, data.a, n_splits, target, required, splits,
                                      ids=data.ids, g_learners=ng)
        same_splits = len(splits_0) == len(splits) and all(
            np.array_equal(tr0, tr1) and np.array_equal(ev0, ev1)
            for (tr0, ev0), (tr1, ev1) in zip(splits_0, splits)
        )
        if same is not None and same_splits:      # identical estimator objects AND identical folds
            null_observed, source = unpermuted[same][1], f'combo:{unpermuted[same][0]}'
        else:                                     # the null estimator itself on the unpermuted data
            fit_0 = fit_cross_fitted_within_state(data, splits_0, delta=delta, q_learners=nq[:1], g_learners=ng[:1],
                                                  all_states=all_states, log=log)
            null_observed = score_within_state_estimate(
                NULL_LABEL, y_t, fit_0.mu_a[qn], fit_0.mu_d[qn], fit_0.r_a[gn], fit_0.fold_ids, c_t, county_locs,
                delivered, flags, moved=data.moved[target], delta=delta, states=s_t)['one_step']['per_mmhg']
            source = 'null_learners_on_unpermuted_data'
        null_distribution = summarize_null_draws(draws, seeds, null_observed, source,
                                                 primary_observed=primary_observed, primary_label=reference)
        results[NULL_LABEL]['null_distribution'] = null_distribution
    return dict(results=results, fits=fits, null=null, n_targets=n_t, n_movers=n_m, delivered_shift=delivered,
                null_delivered_shift=null_delivered, null_fold_schemes=fold_schemes, folds=fits.folds, platt=fits.platt, ratio_gates=gates,
                null_ratio_gate=null_gate, selected_g_learner=selection['selected_g_learner'],
                inference_tier=selection['inference_tier'], g_selection=selection,
                null_distribution=null_distribution)


# ---------------------------------------------------------------------------
# Real-data loading and CLI
# ---------------------------------------------------------------------------

def load_geography_metadata(path: str | Path) -> tuple[dict[str, tuple[float, float]], dict[str, int]]:
    """County centroids (mean tract latitude/longitude) and tract outcome flags from geography.json."""
    rows = json.loads(Path(path).read_text())['payload']['rows']
    lats: dict[str, list[float]] = {}
    lons: dict[str, list[float]] = {}
    flags: dict[str, int] = {}
    for row in rows:
        oid = str(row['original_id']).strip().zfill(11)
        county = str(row['county']).strip().zfill(5)
        flags[oid] = int(row['outcome_flag'])
        lat, lon = row.get('latitude'), row.get('longitude')
        if lat is not None and lon is not None:
            lats.setdefault(county, []).append(float(lat))
            lons.setdefault(county, []).append(float(lon))
    return {c: (float(np.mean(lats[c])), float(np.mean(lons[c]))) for c in lats}, flags


@dataclass(frozen=True)
class EndpointFrame:
    ids: np.ndarray
    a: np.ndarray
    y: np.ndarray
    X: np.ndarray
    counties: np.ndarray
    states: np.ndarray
    eligible: np.ndarray
    feature_names: tuple[str, ...]


def endpoint_frame(endpoint: Any) -> EndpointFrame:
    """Frame arrays from a prepared endpoint; eligible = outer role ``target`` or ``training``."""
    manifest = endpoint.data.manifest
    names = tuple(name for name, _ in endpoint.feature_kinds)
    ids = np.asarray(manifest.original_ids, dtype=object)
    a = np.asarray(endpoint.data.column(manifest.exposure_field), dtype=np.float64)
    y = np.asarray([np.nan if v is None else float(v) for v in endpoint.data.column(manifest.outcome_field)])
    counties = np.asarray([str(c).zfill(5) for c in endpoint.data.county_routing(endpoint.county_field)])
    X = np.asarray([[np.nan if v is None else float(v) for v in row]
                    for row in endpoint.data.covariates(names).values], dtype=np.float64)
    roles = dict(zip(endpoint.outer.frame_ids, endpoint.outer.membership_roles))
    eligible = np.asarray([roles.get(oid) in ('target', 'training') for oid in ids], dtype=bool)
    return EndpointFrame(ids=ids, a=a, y=y, X=X, counties=counties, states=np.asarray([c[:2] for c in counties]),
                         eligible=eligible, feature_names=names)


def default_checkpoint(filename: str) -> Path:
    hub = Path(os.environ.get('HF_HUB_CACHE', Path.home() / '.cache' / 'huggingface' / 'hub'))
    return hub / f'models--{TABICL_REPOSITORY.replace("/", "--")}' / 'snapshots' / TABICL_REVISION / filename


def verify_checkpoint(path: str | Path, filename: str) -> Path:
    """Require the registered TabICL identity: filename, revision pin and SHA-256."""
    from oxyformer.models.tabicl_comparator import REGISTERED_CHECKPOINTS
    path = Path(path)
    registered = {(r[4], r[5]) for r in REGISTERED_CHECKPOINTS
                  if r[0] == 'tabicl' and r[2] == TABICL_REPOSITORY and r[3] == TABICL_REVISION}
    digests = [d for name, d in registered if name == filename]
    require(len(digests) == 1, f'{filename} is not a registered TabICL checkpoint')
    require(path.name == filename and path.is_file(), f'{path}: local {filename} required; downloads are forbidden')
    require(file_hash(path) == digests[0], f'{path}: checkpoint SHA-256 mismatch')
    return path


def check_support_settings(amendment: Mapping[str, Any], approvals: Mapping[str, Any], delta: float,
                           caliper: float) -> None:
    """The amendment's recipe runs as-is; other delta/caliper need the sensitivity approval bounds."""
    from oxyformer.explore import real_fit
    recipe = amendment['support_recipe']
    design = dict(support=dict(bin_width_mmhg=float(recipe['bin_width_mmhg']),
                               min_bin_tracts=int(recipe['min_bin_tracts']),
                               raw_x_radius=float(recipe['raw_x_radius_iqr'])))
    if (delta, caliper) != (float(recipe['delta_mmhg']), float(recipe['raw_x_radius_iqr'])):
        real_fit.validate_support_settings(design, approvals, delta, caliper)


def _fmt(value: float | None, spec: str = '.4f') -> str:
    return 'n/a' if value is None else format(value, spec)


def _readout(payload: dict, wall_seconds: float) -> str:
    lines = [f'# Exploratory readout: `{ESTIMAND_ID}`', '',
             f'**Exploratory; certifies no release criterion.** Owner decision `{OWNER_DECISION_ID}`.',
             'G-SIM passed A7_tabicl_origin on G2_within_state (Slurm 175341); B0_gbm_origin, which also '
             'passed, is the g sensitivity comparator.',
             f'Support zero-IQR mode: `{payload["config"]["zero_iqr_mode"]}`.', '',
             f'Identification: {payload["identification_disclosure"]}', '',
             f'Support: `{payload["n_targets"]:,}` targets, `{payload["n_movers"]:,}` movers; nominal shift '
             f'`{payload["delta"]}` mmHg, **delivered shift `{payload["delivered_shift_mmhg"]:.4f}` mmHg** '
             f'(estimates per delivered mmHg). Wall time `{wall_seconds:.1f}` s.',
             f'Census vs approved outcome-blind census: `{payload["config"]["census"]}`.', '',
             '## One-step estimates', '',
             '| Model | OOF R^2 | wMSE | Plug-in (y) | Correction (y) | One-step (y/mmHg) | Cluster SE | '
             'Sp-50 SE | Sp-100 SE | Sp-250 SE | 95% CI (Sp-100) | Mean / p99 / max r_a | Landing ESS (%) | '
             's_max / G_eff |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|']
    for label, res in payload['results'].items():
        o, inf = res['one_step'], res['one_step']['inference']
        lo, hi = o['ci95_sp100_per_mmhg']
        lines.append(
            f'| `{label}` | {res["r2"]:.4f} | {res["wmse"]:.3f} | {res["plugin"]:+.4f} | {res["correction"]:+.4f} | '
            f'**{o["per_mmhg"]:+.4f}** | {o["se_cluster_per_mmhg"]:.4f} | {o["se_sp50_per_mmhg"]:.4f} | '
            f'{o["se_sp100_per_mmhg"]:.4f} | {o["se_sp250_per_mmhg"]:.4f} | [{lo:+.4f}, {hi:+.4f}] | '
            f'{res["mean_r_a"]:.3f} / {res["p99_r_a"]:.2f} / {res["max_r_a"]:.1f} | '
            f'{res["landing_ess"]:.0f} ({res["landing_ess_pct"]:.1f}%) | {inf["s_max"]:.3f} / {inf["g_eff"]:.1f} |')
    for label, res in payload['results'].items():
        lines += ['', f'## Per-fold decomposition: `{label}`', '',
                  '| Fold | n | OOF R^2 | wMSE | Plug-in (y) | Correction (y) | One-step (y) | Mean r_a | Max r_a | '
                  'Landing ESS (%) |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for f, v in res['per_fold'].items():
            lines.append(f'| {f} | {v["n"]:,} | {v["r2"]:.4f} | {v["wmse"]:.3f} | {v["plugin"]:+.4f} | '
                         f'{v["correction"]:+.4f} | {v["one_step"]:+.4f} | {v["mean_r_a"]:.3f} | '
                         f'{v["max_r_a"]:.1f} | {v["landing_ess"]:.0f} ({v["landing_ess_pct"]:.1f}%) |')
        if res['flag_stratified_descriptive']:
            lines += ['', 'Post-hoc flag strata (descriptive; flag never in X):', '']
            for k, v in res['flag_stratified_descriptive'].items():
                lines.append(f'- `{k}`: n={v["n"]:,}, delivered shift {v["delivered_shift_mmhg"]:.4f} mmHg, '
                             f'plug-in {v["plugin"]:+.4f}, correction {v["correction"]:+.4f}, one-step '
                             f'{_fmt(v["per_mmhg"], "+.4f")} y/mmHg (cluster SE {_fmt(v["se_cluster_per_mmhg"])}, '
                             f'Sp-100 SE {_fmt(v["se_sp100_per_mmhg"])})')
    lines += ['', '## Hajek-normalised ratio sensitivity (`r_a / mean(r_a)`; weighted-intercept identity TMLE)', '']
    for label, res in payload['results'].items():
        h = res['hajek_one_step']
        lines.append(f'- `{label}`: {h["per_mmhg"]:+.4f} ± {h["se_sp100_per_mmhg"]:.4f} y/mmHg (Sp-100; cluster '
                     f'{h["se_cluster_per_mmhg"]:.4f}; raw mean r_a {res["mean_r_a"]:.4f})')
    lines += ['', '## State CR1 + t (design-based df, floored at max(cluster, Sp-100) SE; ratio influence)', '',
              '| Model | SE state CR1 (unfloored) | Floor | df | t_crit | 95% CI |', '|---|---:|---:|---:|---:|---|']
    for label, res in payload['results'].items():
        o = res['one_step']
        ci = o.get('ci95_state_cr1_t_per_mmhg')
        ci_text = 'n/a' if ci is None else f'[{ci[0]:+.4f}, {ci[1]:+.4f}]'
        lines.append(f'| `{label}` | {_fmt(o.get("se_state_cr1_per_mmhg"))} '
                     f'({_fmt(o.get("se_state_cr1_unfloored_per_mmhg"))}) | {_fmt(o.get("se_cluster_floor_per_mmhg"))} '
                     f'| {_fmt(o.get("df_state_cr1"), ".2f")} | {_fmt(o.get("t_crit_state_cr1"), ".3f")} | {ci_text} |')
    gates = payload.get('ratio_gates') or {}
    if gates:
        lines += ['', f'## Outcome-blind ratio gate: inference tier `{payload.get("inference_tier")}`, selected g '
                      f'`{payload.get("selected_g_learner")}`', '',
                  '| g | Pass | min Platt slope | E_q[r_a] | shift balance error | nu2_orth | uLSIF | kappa |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for name, gate in gates.items():
            lines.append(f'| `{name}` | {gate["passed"]} | {_fmt(gate["min_platt_slope"], ".3f")} | '
                         f'{gate["weighted_mean_r_a"]:.4f} | {_fmt(gate["shift_balance_error"], ".3f")} | '
                         f'{gate["nu2_orth"]:+.4f} | {gate["ulsif"]:+.4f} | {_fmt(gate["kappa"], "+.3f")} |')
    nd = payload.get('null_distribution')
    if nd:
        lines += ['', f'Permutation null: {nd["n_perms"]} draw(s), mean {nd["mean_per_mmhg"]:+.4f}, SD '
                      f'{_fmt(nd["sd_per_mmhg"])} y/mmHg, two-sided p {_fmt(nd["p_two_sided"], ".3f")} against the '
                      f'null estimator on unpermuted A ({_fmt(nd["null_observed_per_mmhg"], "+.4f")}; '
                      f'`{nd["observed_label"]}`)' + (' (a single draw is a falsification check, not a reference '
                                                      'distribution).' if nd['n_perms'] < 2 else '.')]
    return '\n'.join(lines) + '\n'


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='python -m oxyformer.explore.within_state', description=__doc__.split('\n')[0])
    parser.add_argument('--prepared-dir', type=Path, required=True, help='prepared real endpoint directory')
    parser.add_argument('--geography-json', type=Path, required=True, help='tract-inputs geography.json')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--delta', type=float, default=2.0, help='nominal shift in mmHg')
    parser.add_argument('--caliper', type=float, default=2.0, help='raw-X caliper in IQR units')
    parser.add_argument('--zero-iqr-mode', choices=ZERO_IQR_MODES, default='unit_scale',
                        help="zero-IQR covariates: 'unit_scale' (scale 1.0) or 'exact' (design/support.py equality)")
    parser.add_argument('--wandb', action='store_true', help='log the run to W&B (goodarzilab/oxyformer-v2)')
    parser.add_argument('--device', default=None, help='torch device (default: cuda:0 when available)')
    parser.add_argument('--regressor-checkpoint', type=Path, default=default_checkpoint(TABICL_REGRESSOR_FILE))
    parser.add_argument('--classifier-checkpoint', type=Path, default=default_checkpoint(TABICL_CLASSIFIER_FILE))
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--skip-null', action='store_true', help='skip the permuted-A falsification null')
    parser.add_argument('--n-null-perms', type=int, default=N_NULL_PERMS_PRODUCTION,
                        help='within-state permutation null draws (seeds null_seed + k)')
    parser.add_argument('--no-align-destination', action='store_true',
                        help='legacy pool-occupancy mover rule (default: destination bins need target comparators)')
    parser.add_argument('--allow-census-drift', action='store_true',
                        help='run although the support census differs from the approved outcome-blind census')
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from oxyformer.design import gate
    from oxyformer.execution.runner import read_mapping
    from oxyformer.explore import real_fit

    started = time.monotonic()
    out = real_fit.write_directory(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    approvals = read_mapping(gate.OWNER_APPROVALS)
    amendment = approvals['owner_decisions']['within_state_primary_amendment']
    require(amendment['new_estimand_id'] == ESTIMAND_ID, 'within-state amendment missing')
    check_support_settings(amendment, approvals, args.delta, args.caliper)
    recipe = amendment['support_recipe']

    county_locs, flag_map = load_geography_metadata(args.geography_json)
    endpoint, _, audit = real_fit.load_prepared(args.prepared_dir)
    frame = endpoint_frame(endpoint)
    support = compute_within_state_support(frame.a, frame.X, frame.states, frame.eligible, delta=args.delta,
                                           caliper=args.caliper, bin_width=float(recipe['bin_width_mmhg']),
                                           min_bin_tracts=int(recipe['min_bin_tracts']),
                                           zero_iqr_mode=args.zero_iqr_mode,
                                           align_destination_to_target=not args.no_align_destination)
    target = support.supported & frame.eligible
    approved = amendment['outcome_blind_census']
    census = dict(targets=support.n_targets, movers=support.n_movers, delivered_shift_mmhg=support.delivered_shift,
                  movers_unaligned=support.n_movers_unaligned,
                  align_destination_to_target=support.align_destination_to_target,
                  approved_targets=approved['target_tracts'], approved_movers=approved['mover_tracts'],
                  zero_iqr_mode=args.zero_iqr_mode,
                  zero_iqr_columns=[n for n, z in zip(frame.feature_names, support.zero_iqr_columns) if z],
                  approved_recipe=(args.delta, args.caliper) == (float(recipe['delta_mmhg']),
                                                                 float(recipe['raw_x_radius_iqr'])))
    census['matches_approval'] = census['approved_recipe'] and (support.n_targets, support.n_movers) == (
        approved['target_tracts'], approved['mover_tracts'])
    # The approved census predates the C7 target-aligned mover rule; this records whether the drift is that rule only.
    census['unaligned_matches_approval'] = census['approved_recipe'] and (
        support.n_targets, support.n_movers_unaligned) == (approved['target_tracts'], approved['mover_tracts'])
    require(census['matches_approval'] or not census['approved_recipe'] or args.allow_census_drift,
            f'support census {support.n_targets}/{support.n_movers} differs from the approved '
            f'{approved["target_tracts"]}/{approved["mover_tracts"]}; pass --allow-census-drift to run and record it')
    eligible = frame.eligible
    require(np.isfinite(frame.y[eligible]).all(), 'nonfinite outcomes among eligible rows')
    data = WithinStateInputs(ids=frame.ids[eligible], a=frame.a[eligible], y=frame.y[eligible], X=frame.X[eligible],
                             counties=frame.counties[eligible], states=frame.states[eligible],
                             target=target[eligible], moved=support.moved[eligible])
    t_ids = data.ids[data.target]
    flags = np.asarray([flag_map.get(str(oid).strip().zfill(11), -1) for oid in t_ids.tolist()], dtype=int)

    import torch
    device = args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    reg = verify_checkpoint(args.regressor_checkpoint, TABICL_REGRESSOR_FILE)
    cls = verify_checkpoint(args.classifier_checkpoint, TABICL_CLASSIFIER_FILE)
    config = dict(LABELS, delta=args.delta, caliper=args.caliper, zero_iqr_mode=args.zero_iqr_mode,
                  n_splits=args.n_splits, census=census, n_null_perms=args.n_null_perms,
                  align_destination_to_target=not args.no_align_destination,
                  n_targets=support.n_targets, n_movers=support.n_movers, delivered_shift_mmhg=support.delivered_shift,
                  prepared_hash=audit['prepared_hash'], checkout=real_fit.checkout_identity(), device=device,
                  regressor=TABICL_REGRESSOR_FILE, classifier=TABICL_CLASSIFIER_FILE, revision=TABICL_REVISION)
    run = None
    if args.wandb:
        wandb = import_module('wandb')
        run = wandb.init(entity='goodarzilab', project='oxyformer-v2', name=f'explore-{ESTIMAND_ID}',
                         config=config, dir=str(out), tags=['exploratory', 'within-state-d2-c2', 'A6-Q', 'A7-g'])
    print(f'{support.n_targets} targets, {support.n_movers} movers, delivered {support.delivered_shift:.4f} mmHg; '
          f'{len(county_locs)} county centroids', flush=True)
    outcome = run_within_state(
        data, delta=args.delta, county_locs=county_locs, q_learners=default_q_learners(reg, device),
        g_learners=default_g_learners(cls, device),
        null_learners=None if args.skip_null else default_null_learners(reg, cls, device),
        flags=flags, n_splits=args.n_splits, n_null_perms=args.n_null_perms,
        log=lambda line: print(line, flush=True))

    fits, null = outcome['fits'], outcome['null']
    arrays = dict(target_ids=t_ids.astype(str), counties=data.counties[data.target], flags=flags,
                  fold_ids=fits.fold_ids, y=data.y[data.target], moved=data.moved[data.target])
    for kind in ('mu_a', 'mu_d', 'r_a', 'r_d'):
        for name, values in getattr(fits, kind).items():
            arrays[f'{kind}__{name}'] = values
        for name, values in (getattr(null, kind).items() if null is not None else ()):
            arrays[f'null_{kind}__{name}'] = values
    np.savez_compressed(out / 'oof_nuisances.npz', **arrays)
    payload = dict(LABELS, config=config, delta=args.delta, n_targets=outcome['n_targets'],
                   n_movers=outcome['n_movers'], delivered_shift_mmhg=outcome['delivered_shift'],
                   identification_disclosure=amendment['identification_disclosure'], results=outcome['results'],
                   folds=outcome['folds'], platt=outcome['platt'],
                   null_platt=null.platt if null is not None else None, ratio_gates=outcome['ratio_gates'],
                   null_ratio_gate=outcome['null_ratio_gate'], selected_g_learner=outcome['selected_g_learner'],
                   inference_tier=outcome['inference_tier'], g_selection=outcome['g_selection'],
                   null_distribution=outcome['null_distribution'])
    (out / f'{ESTIMAND_ID}.json').write_text(json.dumps(payload, indent=2) + '\n')
    readout = _readout(payload, time.monotonic() - started)
    (out / f'{ESTIMAND_ID}.md').write_text(readout)
    print(readout, flush=True)
    if run is not None:
        for label, res in outcome['results'].items():
            run.log({f'{label}/{k}': v for k, v in dict(
                per_mmhg=res['one_step']['per_mmhg'], se_cluster_per_mmhg=res['one_step']['se_cluster_per_mmhg'],
                se_sp100_per_mmhg=res['one_step']['se_sp100_per_mmhg'], r2=res['r2'], wmse=res['wmse'],
                mean_r_a=res['mean_r_a'], max_r_a=res['max_r_a'], landing_ess_pct=res['landing_ess_pct']).items()})
        run.finish()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
