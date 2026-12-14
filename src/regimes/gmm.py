"""Causal walk-forward market-regime detection with a Gaussian mixture model (architecture §6).

Inputs
------
``regime_features``: one row per session (``DatetimeIndex``), columns
``log_rv_20, mom_20, mom_60, efficiency_60, drawdown_252``. Every value on row ``t`` is a
trailing statistic that uses sessions ``<= t`` only (built by
``src.features.engineering.build_regime_features``).

Procedure and timing
--------------------
1. **Warm-up.** Rows with any NaN/inf regime feature are dropped (never filled). Positions
   ``p = 0 .. N-1`` below refer to the remaining rows.
2. **Walk-forward fits.** Fits are made at ``T_j = (min_train_size - 1) + j * refit_every`` for every
   ``T_j < N - 1``. Fit ``j`` uses rows ``0 .. T_j`` only (expanding window): a ``StandardScaler``
   ``z = (x - mean_train) / std_train`` and a ``GaussianMixture`` on ``z`` are both fitted on those rows.
3. **Causal out-of-sample posteriors.** Fit ``j`` scores rows ``T_j + 1 .. min(T_j + refit_every, N - 1)``:
   ``P(state s | x_p) = w_s N(z_p; mu_s, Sigma_s) / sum_c w_c N(z_p; mu_c, Sigma_c)``.
   Row ``p`` is scored with its own features (known at the close of ``p``) by a model whose
   training rows all precede ``p``; so each historical posterior was computable at the close of
   its own session and no row is ever scored by a model that saw it or any later row. The first
   out-of-sample row is ``p = min_train_size``.
4. **State identity.** The first fit orders its components by mean ``log_rv_20`` ascending
   (``S1`` = calmest). Every later fit is matched to the *previous* fit's component means in
   original feature units: ``d(s, c) = || (m_prev_s - m_new_c) / std_train_current ||_2`` (Euclidean
   distance in units of the current training standard deviation), and the assignment minimising
   the total distance is found with ``scipy.optimize.linear_sum_assignment``. If a matched
   distance exceeds ``relabel_distance_warning`` the refit is flagged (``relabel_warning``) because
   a state's meaning may have changed at that date.
5. **Current regime.** A final fit on all rows ``0 .. N-1`` (causal as of the last close, but
   in-sample for the last row), matched to the last walk-forward fit's identities. Its training
   rows define ``profiles`` and ``labels`` (see ``src.regimes.labeling``).
6. **Retrospective.** Optional in-sample posteriors of that same full-sample fit for every row.
   Refitting on identical rows with the identical seed would reproduce the final fit, so the
   final fit is reused (identity match). Always labelled RETROSPECTIVE; never used for the
   causal history, transitions or durations.

Posterior probabilities are *within the fitted mixture*: they are not probabilities of profit,
of future direction or of the state persisting (:data:`REGIME_DISCLAIMER`).
"""

from __future__ import annotations

import json
import logging
import threading
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.config import RegimeConfig
from src.data.errors import InsufficientHistoryError, ResearchError
from src.regimes.labeling import (
    EMPTY_STATE_LABEL,
    IN_DRAWDOWN,
    NEAR_HIGHS,
    REGIME_DISCLAIMER,
    RETROSPECTIVE_LABEL,
    StateKeyDict,
    compute_label_thresholds,
    format_state,
    label_states,
    state_column,
)

logger = logging.getLogger(__name__)

REGIME_FEATURE_COLUMNS: tuple[str, ...] = ("log_rv_20", "mom_20", "mom_60", "efficiency_60", "drawdown_252")
"""Required input columns (mirrors ``src.features.engineering.REGIME_FEATURES``)."""

ORDERING_FEATURE: str = "log_rv_20"
GMM_MAX_ITER: int = 300
MIN_PROFILE_ROWS: int = 20
"""States with fewer hard-assigned training rows than this get an "imprecise profile" warning."""
MAX_LISTED_DATES: int = 8
"""At most this many refit dates are spelled out in the relabel warning (the refit table has all)."""


NUMERIC_THREADS: int = 1
"""BLAS/OpenMP threads used while fitting (see :func:`run_regime_detection`)."""

_THREAD_LIMIT_LOCK = threading.Lock()
"""Serialises runs so concurrent ``threadpool_limits`` contexts cannot restore limits out of order."""


class RegimeFitError(ResearchError):
    """The Gaussian mixture could not be fitted (e.g. collapsed components with ``reg_covar=0``)."""

PROFILE_COLUMNS: tuple[str, ...] = (
    "label", "ann_vol", "mom_20", "mom_60", "efficiency_60", "drawdown_252", "weight", "n_train_rows",
)
"""Contract columns of ``RegimeResult.profiles`` (always first, in this order)."""

PROFILE_LABEL_COLUMNS: tuple[str, ...] = (
    "mom_60_ann", "vol_pctile", "vol_level", "trend", "efficiency_pctile", "efficiency_level",
    "drawdown_level", "in_drawdown", "near_highs", "qualifiers", "base_label", "comparison", "rationale",
    "display",
)
"""Extra ``profiles`` columns that show the characteristics behind each label (after the contract ones)."""

REGIME_METHOD_SUMMARY: str = (
    "Gaussian mixture on standardised trailing features (20-session log realised volatility, "
    "20- and 60-session log momentum, 60-session efficiency ratio, 252-session drawdown). "
    "The scaler and mixture are refitted on an expanding window of past sessions only; each "
    "historical session is scored by the most recent model fitted strictly before it "
    "(causal, out-of-sample). State ids are carried across refits by matching component means; "
    "large moves are flagged. Descriptions come from the latest fit's training-period averages: "
    "volatility and trend-efficiency words are relative to the asset's own training history, "
    "direction and drawdown words use fixed thresholds, and states that would share a description "
    "are told apart by the characteristic that differs most."
)


# --------------------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------------------
@dataclass
class RegimeResult:
    """Output of :func:`run_regime_detection` (fields as in architecture §6, plus extras at the end).

    * ``probabilities`` / ``assignments`` / ``fit_dates`` — causal out-of-sample history
      (columns ``"S1".."Sk"``; ``assignments`` holds int ids ``1..k``).
    * ``current`` / ``profiles`` / ``labels`` — from the final fit through the last session.
      ``current`` keys: ``date``, ``state_id`` (int), ``label``, ``display`` ("S2 · ..."),
      ``probability`` (posterior of ``state_id``), ``probabilities`` (``{"S1": p, ...}``),
      ``fit_train_start``, ``fit_train_end``, ``n_train``, ``walkforward_state_id`` and
      ``walkforward_fit_date`` (the causal walk-forward assignment of the same session), ``method``.
      ``labels``, ``avg_duration`` (int keys) and ``current["probabilities"]`` (``"S<id>"`` keys) are
      :class:`~src.regimes.labeling.StateKeyDict` instances: plain dicts whose lookups also accept
      the other key spelling (``labels["S2"]``, ``current["probabilities"][2]``).
    * ``transitions`` / ``transition_counts`` — int state ids on both axes (``from_state`` rows,
      ``to_state`` columns), over consecutive causal assignments only.
    * ``refits`` — one row per fit (``kind`` = "walk_forward" or "final"), with the contract
      columns plus training/prediction ranges, convergence and each fit's state descriptions.
    * ``retrospective`` — in-sample, look-ahead; flagged via ``attrs["retrospective"] = True`` and
      ``attrs["label"] = RETROSPECTIVE_LABEL``.
    """

    n_states: int
    feature_names: list[str]
    probabilities: pd.DataFrame
    assignments: pd.Series
    labels: dict[int, str]
    profiles: pd.DataFrame
    current: dict
    transitions: pd.DataFrame | None
    transition_counts: pd.DataFrame | None
    avg_duration: dict[int, float]
    refits: pd.DataFrame
    retrospective: pd.DataFrame | None
    oos_start: pd.Timestamp | None
    warnings: list[str]
    # --- extras (not in the contract; optional for consumers) ---------------------------
    fit_dates: pd.Series | None = None
    """For each causal row, the date of the last training row of the model that scored it."""
    label_thresholds: dict = field(default_factory=dict)
    """Numbers the labelling rule used for the final fit (JSON-serialisable; see
    :meth:`src.regimes.labeling.LabelThresholds.to_dict`): training-row vol cut points
    (``vol_cut_points`` at ``vol_percentile_edges``), efficiency cut points, the fixed
    direction/drawdown thresholds, ``characteristic_sd`` and ``min_separation_sd`` for comparative
    qualifiers, the training range, and ``rules`` (the rules as sentences with these numbers).
    ``profiles["rationale"]`` applies them to each state."""
    disclaimer: str = REGIME_DISCLAIMER

    def display_labels(self) -> dict[int, str]:
        """``{state_id: "S<id> · <label>"}`` for every state."""
        return {sid: format_state(sid, label) for sid, label in self.labels.items()}


@dataclass(frozen=True, eq=False)
class MixtureFit:
    """One fitted scaler + mixture with its component -> state-id mapping.

    ``order[s]`` is the mixture component index that carries state id ``s + 1``;
    ``state_means[s]`` is that component's mean in original feature units.
    """

    train_end_pos: int
    scaler: StandardScaler
    model: GaussianMixture
    order: np.ndarray
    state_means: np.ndarray
    match_distances: np.ndarray | None

    @property
    def n_train(self) -> int:
        return self.train_end_pos + 1

    def state_probabilities(self, X: np.ndarray) -> np.ndarray:
        """Posterior membership probabilities of rows ``X`` (original units), columns in state order."""
        proba = self.model.predict_proba(self.scaler.transform(X))
        return proba[:, self.order]


# --------------------------------------------------------------------------------------
# Small pure helpers
# --------------------------------------------------------------------------------------
def validate_regime_config(cfg: RegimeConfig) -> None:
    """Raise ``ValueError`` for configurations the procedure cannot run with."""
    if cfg.n_states < 2:
        raise ValueError("n_states must be at least 2")
    if cfg.refit_every < 1:
        raise ValueError("refit_every must be >= 1")
    if cfg.min_train_size < max(2, cfg.n_states):
        raise ValueError("min_train_size must be at least max(2, n_states)")
    if cfg.n_init < 1:
        raise ValueError("n_init must be >= 1")
    if cfg.reg_covar < 0:
        raise ValueError("reg_covar must be non-negative")


def prepare_regime_features(regime_features: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Select the required columns as float64, turn +/-inf into NaN and drop incomplete rows.

    Nothing is filled or interpolated. Returns the usable frame (index named ``"date"``) and
    user-readable notes about rows skipped after the warm-up.
    """
    if not isinstance(regime_features, pd.DataFrame):
        raise TypeError("regime_features must be a pandas DataFrame")
    missing = [c for c in REGIME_FEATURE_COLUMNS if c not in regime_features.columns]
    if missing:
        raise ValueError(f"regime_features is missing required columns: {missing}")
    index = regime_features.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("regime_features must have a DatetimeIndex")
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError("regime_features index must be strictly increasing (sorted, no duplicates)")

    frame = regime_features.loc[:, list(REGIME_FEATURE_COLUMNS)].astype("float64")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    complete = frame.notna().all(axis=1).to_numpy()
    notes: list[str] = []
    if complete.any():
        first = int(np.argmax(complete))
        last = int(len(complete) - 1 - np.argmax(complete[::-1]))
        interior = int((~complete[first : last + 1]).sum())
        trailing = int(len(complete) - 1 - last)
        if interior:
            notes.append(
                f"{interior} session(s) after the warm-up lacked complete regime features and were "
                "skipped (no values were filled)."
            )
        if trailing:
            notes.append(
                f"Regime features are incomplete for the last {trailing} session(s); the current "
                f"regime is as of {index[last].date().isoformat()}."
            )
    usable = frame.loc[complete]
    usable.index = usable.index.rename("date")
    return usable, notes


def walkforward_fit_positions(n_rows: int, min_train_size: int, refit_every: int) -> list[int]:
    """Training-end positions ``T_j = min_train_size - 1 + j * refit_every`` with ``T_j < n_rows - 1``."""
    first = min_train_size - 1
    return list(range(first, n_rows - 1, refit_every))


def component_means_original(scaler: StandardScaler, model: GaussianMixture) -> np.ndarray:
    """Mixture component means mapped back to original feature units: ``mu * std + mean``."""
    return scaler.inverse_transform(model.means_)


def initial_state_order(means: np.ndarray, ordering_index: int) -> np.ndarray:
    """First-fit ordering: components sorted by the ordering feature's mean, ascending (stable)."""
    return np.argsort(means[:, ordering_index], kind="stable")


def match_components(
    prev_state_means: np.ndarray, new_means: np.ndarray, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Match new mixture components to the previous fit's states.

    ``cost[s, c] = || (prev_state_means[s] - new_means[c]) / scale ||_2`` and the permutation
    minimising ``sum_s cost[s, order[s]]`` is found with ``linear_sum_assignment``.

    Returns ``(order, distances)``: ``order[s]`` is the new component index that inherits state
    ``s + 1``; ``distances[s] = cost[s, order[s]]``.
    """
    prev = np.asarray(prev_state_means, dtype=float)
    new = np.asarray(new_means, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if prev.shape != new.shape:
        raise ValueError("previous and new means must have the same shape")
    safe_scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    diff = (prev[:, None, :] - new[None, :, :]) / safe_scale
    cost = np.sqrt(np.sum(diff * diff, axis=2))
    rows, cols = linear_sum_assignment(cost)
    order = np.empty(prev.shape[0], dtype=np.int64)
    order[rows] = cols
    distances = cost[np.arange(prev.shape[0]), order]
    return order, distances


def fit_mixture(
    X: np.ndarray,
    train_end_pos: int,
    cfg: RegimeConfig,
    prev_state_means: np.ndarray | None,
    ordering_index: int,
) -> MixtureFit:
    """Fit scaler + mixture on rows ``0 .. train_end_pos`` of ``X`` and assign state ids.

    Only ``X[: train_end_pos + 1]`` is read. Deterministic given ``cfg.random_seed``.
    Raises :class:`RegimeFitError` (a ``ResearchError``) if the mixture cannot be estimated.
    """
    train = X[: train_end_pos + 1]
    scaler = StandardScaler().fit(train)
    model = GaussianMixture(
        n_components=cfg.n_states,
        covariance_type=cfg.covariance_type,
        n_init=cfg.n_init,
        reg_covar=cfg.reg_covar,
        max_iter=GMM_MAX_ITER,
        random_state=cfg.random_seed,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            model.fit(scaler.transform(train))
    except ValueError as exc:  # sklearn's "ill-defined empirical covariance"; also numpy LinAlgError
        raise RegimeFitError(
            f"The {cfg.n_states}-state regime mixture could not be fitted on the first "
            f"{train_end_pos + 1} sessions ({exc}). Use fewer states or a larger reg_covar "
            f"(currently {cfg.reg_covar:g})."
        ) from exc
    means = component_means_original(scaler, model)
    if prev_state_means is None:
        order = initial_state_order(means, ordering_index)
        distances = None
    else:
        order, distances = match_components(prev_state_means, means, scaler.scale_)
    return MixtureFit(
        train_end_pos=train_end_pos,
        scaler=scaler,
        model=model,
        order=order,
        state_means=means[order],
        match_distances=distances,
    )


def hard_states(probabilities: np.ndarray) -> np.ndarray:
    """State ids ``1..k`` of the posterior argmax (first maximum on ties)."""
    return np.argmax(probabilities, axis=1).astype(np.int64) + 1


def compute_profiles(train: pd.DataFrame, states: np.ndarray, n_states: int) -> tuple[pd.DataFrame, dict]:
    """Training-period profile and description of each state from rows hard-assigned to it.

    For state ``s`` with rows ``A_s``: ``ann_vol = mean(exp(log_rv_20))``; ``mom_20, mom_60,
    efficiency_60, drawdown_252`` are plain means; ``weight = |A_s| / n_train``;
    ``n_train_rows = |A_s|``. ``label`` follows ``src.regimes.labeling.label_states`` with cut
    points and standard deviations taken over *these training rows only*. The extra columns
    (:data:`PROFILE_LABEL_COLUMNS`) show what supports each label: ``mom_60_ann``
    (``mom_60 * 252/60``), ``vol_pctile`` / ``efficiency_pctile`` (0-100, where the state's mean
    sits among the training rows), the words ``vol_level``, ``trend``, ``efficiency_level``,
    ``drawdown_level`` (flags ``in_drawdown``, ``near_highs``), ``qualifiers``, ``base_label``
    (before comparison with other states), ``comparison`` (comparative qualifier, if any),
    ``rationale`` (plain-English account of the numbers) and ``display`` ("S2 · ...").

    Returns ``(profiles, label_thresholds)``; states with no rows have NaN statistics and
    :data:`~src.regimes.labeling.EMPTY_STATE_LABEL`. ``label_thresholds`` is JSON-serialisable.
    """
    states = np.asarray(states)
    n_train = len(train)
    thresholds = compute_label_thresholds(train)
    ann_vol_rows = np.exp(train["log_rv_20"].to_numpy(dtype=float))
    stat_cols = ("mom_20", "mom_60", "efficiency_60", "drawdown_252")
    stats: dict[int, dict[str, float]] = {}
    counts: dict[int, int] = {}
    for sid in range(1, n_states + 1):
        mask = states == sid
        n_s = int(mask.sum())
        counts[sid] = n_s
        if n_s:
            sub = train.loc[mask]
            stats[sid] = {"ann_vol": float(ann_vol_rows[mask].mean()),
                          **{c: float(sub[c].mean()) for c in stat_cols}}
        else:
            stats[sid] = dict.fromkeys(("ann_vol", *stat_cols), float("nan"))
    described = label_states(stats, thresholds, vol_rows=ann_vol_rows,
                             efficiency_rows=train["efficiency_60"].to_numpy(dtype=float))
    records: list[dict] = []
    for sid in range(1, n_states + 1):
        d = described[sid]
        st = stats[sid]
        records.append({
            "label": d.label,
            "ann_vol": st["ann_vol"],
            "mom_20": st["mom_20"],
            "mom_60": st["mom_60"],
            "efficiency_60": st["efficiency_60"],
            "drawdown_252": st["drawdown_252"],
            "weight": counts[sid] / n_train if n_train else float("nan"),
            "n_train_rows": counts[sid],
            "mom_60_ann": d.mom_60_ann,
            "vol_pctile": d.vol_pctile,
            "vol_level": d.vol_level,
            "trend": d.trend,
            "efficiency_pctile": d.efficiency_pctile,
            "efficiency_level": d.efficiency_level,
            "drawdown_level": d.drawdown_level,
            "in_drawdown": d.drawdown_level == IN_DRAWDOWN,
            "near_highs": d.drawdown_level == NEAR_HIGHS,
            "qualifiers": d.qualifiers,
            "base_label": d.base_label,
            "comparison": d.comparison,
            "rationale": d.rationale,
            "display": format_state(sid, d.label),
        })
    profiles = pd.DataFrame.from_records(records, index=pd.Index(range(1, n_states + 1), name="state"))
    profiles = profiles.loc[:, [*PROFILE_COLUMNS, *PROFILE_LABEL_COLUMNS]]
    profiles["n_train_rows"] = profiles["n_train_rows"].astype("int64")
    profiles["in_drawdown"] = profiles["in_drawdown"].astype(bool)
    profiles["near_highs"] = profiles["near_highs"].astype(bool)
    n_empty = sum(1 for d in described.values() if d.base_label == EMPTY_STATE_LABEL)
    logger.debug("regime labels (%d states, %d unpopulated): %s", n_states, n_empty,
                 {sid: d.label for sid, d in described.items()})
    return profiles, thresholds.to_dict()


def transition_counts(assignments: pd.Series | np.ndarray, n_states: int) -> pd.DataFrame:
    """Counts of consecutive-row state pairs ``(a_t, a_{t+1})``; index ``from_state``, columns ``to_state``."""
    a = np.asarray(assignments, dtype=np.int64)
    counts = np.zeros((n_states, n_states), dtype=np.int64)
    if a.size >= 2:
        np.add.at(counts, (a[:-1] - 1, a[1:] - 1), 1)
    ids = range(1, n_states + 1)
    return pd.DataFrame(
        counts,
        index=pd.Index(ids, name="from_state"),
        columns=pd.Index(ids, name="to_state"),
    )


def transition_matrix(counts: pd.DataFrame) -> pd.DataFrame:
    """Row-normalised transition matrix ``P[i, j] = counts[i, j] / sum_j counts[i, j]``.

    Rows of states with no outgoing observation are NaN (not invented).
    """
    row_sums = counts.sum(axis=1).astype(float)
    return counts.astype(float).div(row_sums.where(row_sums > 0), axis=0)


def run_lengths(assignments: pd.Series | np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of identical consecutive states as ``(state_id, length)`` in time order."""
    a = np.asarray(assignments, dtype=np.int64)
    if a.size == 0:
        return []
    change = np.flatnonzero(a[1:] != a[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [a.size]))
    return [(int(a[s]), int(e - s)) for s, e in zip(starts, ends, strict=True)]


def average_durations(assignments: pd.Series | np.ndarray, n_states: int) -> dict[int, float]:
    """Mean run length (sessions) per state; NaN for states that never occur.

    The first and last runs are censored by the sample boundaries, so averages are slightly
    biased downwards for short samples.
    """
    lengths: dict[int, list[int]] = {sid: [] for sid in range(1, n_states + 1)}
    for sid, length in run_lengths(assignments):
        lengths[sid].append(length)
    return {sid: (float(np.mean(v)) if v else float("nan")) for sid, v in lengths.items()}


def _refit_record(
    fit: MixtureFit,
    kind: str,
    index: pd.DatetimeIndex,
    predict_stop: int | None,
    threshold: float,
    labels: dict[int, str],
    n_label_changes: int,
) -> dict:
    """One row of the ``refits`` table."""
    has_prev = fit.match_distances is not None
    max_dist = float(np.max(fit.match_distances)) if has_prev else float("nan")
    predict_start = index[fit.train_end_pos + 1] if predict_stop is not None else pd.NaT
    predict_end = index[predict_stop] if predict_stop is not None else pd.NaT
    return {
        "refit_date": index[fit.train_end_pos],
        "kind": kind,
        "n_train": fit.n_train,
        "train_start": index[0],
        "train_end": index[fit.train_end_pos],
        "predict_start": predict_start,
        "predict_end": predict_end,
        "n_predict": (predict_stop - fit.train_end_pos) if predict_stop is not None else 0,
        "max_match_distance": max_dist,
        "relabel_warning": bool(has_prev and max_dist > threshold),
        "converged": bool(fit.model.converged_),
        "n_iter": int(fit.model.n_iter_),
        "state_labels": json.dumps({state_column(k): v for k, v in labels.items()}),
        "n_label_changes": int(n_label_changes),
    }


def _count_label_changes(prev: dict[int, str] | None, new: dict[int, str]) -> int:
    if prev is None:
        return 0
    return sum(1 for sid, label in new.items() if prev.get(sid) != label)


def _state_frame(values: np.ndarray, index: pd.Index, n_states: int) -> pd.DataFrame:
    columns = [state_column(s) for s in range(1, n_states + 1)]
    return pd.DataFrame(values, index=index, columns=columns)


# --------------------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------------------
def run_regime_detection(regime_features: pd.DataFrame, cfg: RegimeConfig) -> RegimeResult:
    """Causal walk-forward Gaussian-mixture regime detection (see module docstring for timing).

    Raises ``InsufficientHistoryError`` when fewer than ``cfg.min_train_size + 1`` rows have
    complete regime features (at least one out-of-sample row is required), and
    :class:`RegimeFitError` if a mixture cannot be estimated.

    Performance: the BLAS and OpenMP thread pools are limited to :data:`NUMERIC_THREADS` (1) for
    the duration of the run. The problems are tiny (``N x 5`` features, ``k <= 8`` components), and
    with one thread per core the k-means initialisation and the BLAS calls are dominated by
    thread start-up and, on a busy machine, by oversubscription. On a 16-core machine with other
    processes busy, the default configuration on ~2,300 rows took 55-92 s with default pools
    against about 2 s single-threaded. The limit is process-wide while it is held, so runs are
    serialised with a lock.
    """
    with _THREAD_LIMIT_LOCK, threadpool_limits(limits=NUMERIC_THREADS):
        return _run_regime_detection(regime_features, cfg)


def _run_regime_detection(regime_features: pd.DataFrame, cfg: RegimeConfig) -> RegimeResult:
    """Implementation of :func:`run_regime_detection` (called with thread pools limited)."""
    started = time.perf_counter()
    validate_regime_config(cfg)
    frame, result_warnings = prepare_regime_features(regime_features)
    n_rows = len(frame)
    need = cfg.min_train_size + 1
    if n_rows < need:
        since = f" (from {frame.index[0].date().isoformat()})" if n_rows else ""
        raise InsufficientHistoryError(
            f"Regime detection needs at least {need} sessions with complete regime features "
            f"({cfg.min_train_size} training sessions plus at least one out-of-sample session); "
            f"have {n_rows}{since}. Sessions still inside the trailing-window warm-up (the "
            "252-session drawdown window is the longest) do not count."
        )

    feature_names = list(REGIME_FEATURE_COLUMNS)
    index = frame.index
    X = np.ascontiguousarray(frame.to_numpy(dtype=np.float64))
    k = cfg.n_states
    ordering_index = feature_names.index(ORDERING_FEATURE)

    # ---- walk-forward (causal, out-of-sample) --------------------------------------
    prob_blocks: list[np.ndarray] = []
    fit_date_blocks: list[np.ndarray] = []
    refit_rows: list[dict] = []
    all_labels: list[dict[int, str]] = []
    prev_fit: MixtureFit | None = None
    prev_labels: dict[int, str] | None = None
    for train_end in walkforward_fit_positions(n_rows, cfg.min_train_size, cfg.refit_every):
        fit = fit_mixture(X, train_end, cfg, None if prev_fit is None else prev_fit.state_means, ordering_index)
        stop = min(train_end + cfg.refit_every, n_rows - 1)
        # A one-row BLAS call can round differently from a matrix call. Score each
        # refit in fixed-size batches so a later append cannot change an earlier
        # probability, even in the last bit. Bound memory for very long refit periods.
        batch_size = min(cfg.refit_every, 128)
        for start in range(train_end + 1, stop + 1, batch_size):
            batch = X[start : min(start + batch_size, stop + 1)]
            n = len(batch)
            if n < batch_size:
                # Posterior scoring is row-wise. Repeat only an observed row and
                # discard the padding immediately. No extra rows enter any fit.
                batch = np.pad(batch, ((0, batch_size - n), (0, 0)), mode="edge")
            prob_blocks.append(fit.state_probabilities(batch)[:n])
        fit_date_blocks.append(np.repeat(index[train_end].to_datetime64(), stop - train_end))
        train_states = hard_states(fit.state_probabilities(X[: train_end + 1]))
        fit_profiles, _ = compute_profiles(frame.iloc[: train_end + 1], train_states, k)
        fit_labels = {int(sid): str(text) for sid, text in fit_profiles["label"].items()}
        refit_rows.append(
            _refit_record(fit, "walk_forward", index, stop, cfg.relabel_distance_warning,
                          fit_labels, _count_label_changes(prev_labels, fit_labels))
        )
        all_labels.append(fit_labels)
        prev_fit, prev_labels = fit, fit_labels
        logger.debug("regime fit through %s: n_train=%d, predicts %d rows", index[train_end].date(),
                     train_end + 1, stop - train_end)

    oos_index = index[cfg.min_train_size :]
    probs = np.vstack(prob_blocks)
    probabilities = _state_frame(probs, oos_index, k)
    assignments = pd.Series(hard_states(probs), index=oos_index, name="state")
    fit_dates = pd.Series(np.concatenate(fit_date_blocks), index=oos_index, name="fit_date")

    # ---- final fit through the last session (current regime, profiles, labels) -----
    if prev_fit is None:  # unreachable: n_rows >= min_train_size + 1 guarantees one walk-forward fit
        raise RuntimeError("no walk-forward regime fit was produced")
    final = fit_mixture(X, n_rows - 1, cfg, prev_fit.state_means, ordering_index)
    final_probs = final.state_probabilities(X)
    final_states = hard_states(final_probs)
    profiles, label_thresholds = compute_profiles(frame, final_states, k)
    labels = StateKeyDict({int(s): str(profiles.at[s, "label"]) for s in profiles.index})
    final_labels = dict(labels)
    refit_rows.append(
        _refit_record(final, "final", index, None, cfg.relabel_distance_warning,
                      final_labels, _count_label_changes(prev_labels, final_labels))
    )
    all_labels.append(final_labels)
    refits = pd.DataFrame.from_records(refit_rows)

    last_p = final_probs[-1]
    current_state = int(final_states[-1])
    current = {
        "date": index[-1],
        "state_id": current_state,
        "label": labels[current_state],
        "display": format_state(current_state, labels[current_state]),
        "probability": float(last_p[current_state - 1]),
        "probabilities": StateKeyDict({state_column(s): float(last_p[s - 1]) for s in range(1, k + 1)}),
        "fit_train_start": index[0],
        "fit_train_end": index[-1],
        "n_train": n_rows,
        "walkforward_state_id": int(assignments.iloc[-1]),
        "walkforward_fit_date": pd.Timestamp(fit_dates.iloc[-1]),
        "method": (
            "Final mixture fitted on all sessions through the last close; causal as of that close "
            "(the last session is in-sample for this fit)."
        ),
    }

    # ---- retrospective (in-sample, look-ahead; labelled) ----------------------------
    retrospective: pd.DataFrame | None = None
    if cfg.include_retrospective:
        retrospective = _state_frame(final_probs, index, k)
        retrospective["state"] = final_states
        retrospective.attrs["retrospective"] = True
        retrospective.attrs["label"] = RETROSPECTIVE_LABEL

    # ---- transitions and durations over causal assignments --------------------------
    n_transitions = max(len(assignments) - 1, 0)
    counts: pd.DataFrame | None = None
    trans: pd.DataFrame | None = None
    if n_transitions >= cfg.min_transition_obs:
        counts = transition_counts(assignments, k)
        trans = transition_matrix(counts)
    else:
        result_warnings.append(
            f"Only {n_transitions} consecutive out-of-sample state observations; transition "
            f"statistics need at least {cfg.min_transition_obs} and are not shown."
        )
    avg_duration = StateKeyDict(average_durations(assignments, k))

    result_warnings.extend(_diagnostic_warnings(refits, profiles, all_labels, cfg))
    note = current_consistency_note(current)
    if note:
        result_warnings.append(note)
    elapsed = time.perf_counter() - started
    logger.info(
        "Regime detection: %d usable rows, %d walk-forward fits + final fit, %d OOS rows, %.2fs",
        n_rows, len(refits) - 1, len(assignments), elapsed,
    )
    return RegimeResult(
        n_states=k,
        feature_names=feature_names,
        probabilities=probabilities,
        assignments=assignments,
        labels=labels,
        profiles=profiles,
        current=current,
        transitions=trans,
        transition_counts=counts,
        avg_duration=avg_duration,
        refits=refits,
        retrospective=retrospective,
        oos_start=oos_index[0] if len(oos_index) else None,
        warnings=result_warnings,
        fit_dates=fit_dates,
        label_thresholds=label_thresholds,
    )


def _diagnostic_warnings(
    refits: pd.DataFrame, profiles: pd.DataFrame, all_labels: list[dict[int, str]], cfg: RegimeConfig
) -> list[str]:
    """User-readable warnings about relabelling, convergence, sparse states and label drift.

    Relabel flags are summarised in ONE warning (count, dates, largest distance) so that a run
    with many flagged refits does not flood the warning list; the refit table has every value.
    """
    out: list[str] = []
    flagged = refits.loc[refits["relabel_warning"]]
    if len(flagged):
        dates = [pd.Timestamp(d).date().isoformat() for d in flagged["refit_date"]]
        listed = ", ".join(dates[:MAX_LISTED_DATES])
        if len(dates) > MAX_LISTED_DATES:
            listed += f" and {len(dates) - MAX_LISTED_DATES} more"
        out.append(
            f"State identities may not be comparable across some refits: at {len(flagged)} of "
            f"{len(refits)} fits (training ending {listed}) a state's mean moved more than "
            f"{cfg.relabel_distance_warning:.2f} training standard deviations from the matched "
            f"state of the previous fit (largest move {flagged['max_match_distance'].max():.2f}; "
            f"Euclidean distance over the {len(REGIME_FEATURE_COLUMNS)} standardised features). "
            "A state id before and after these dates may not describe comparable conditions; see "
            "the refit table."
        )
    n_unconverged = int((~refits["converged"]).sum())
    if n_unconverged:
        out.append(
            f"The mixture did not converge within {GMM_MAX_ITER} EM iterations in {n_unconverged} "
            f"of {len(refits)} fits; posteriors from those fits are less reliable."
        )
    for sid, row in profiles.iterrows():
        n_s = int(row["n_train_rows"])
        if n_s == 0:
            out.append(
                f"{state_column(sid)} is not the most likely state for any training session of the "
                "latest fit, so it has no profile or description; its posterior probabilities are "
                "still reported."
            )
        elif n_s < MIN_PROFILE_ROWS:
            out.append(
                f"{state_column(sid)} is assigned to only {n_s} training session(s) in the latest "
                "fit; its profile and description are imprecise."
            )
    changed = sorted({sid for a, b in zip(all_labels, all_labels[1:]) for sid in a if a[sid] != b.get(sid)})
    if changed:
        names = ", ".join(state_column(s) for s in changed)
        out.append(
            f"Descriptions are recomputed at every refit; those of {names} changed at least once "
            f"across the {len(all_labels)} fits (see the refit table). Descriptions shown are from "
            "the latest fit, so a historical session is described by the latest fit's averages, "
            "which may differ from how that state looked when the session was classified."
        )
    return out


def current_consistency_note(current: dict) -> str | None:
    """Note when the final fit and the causal walk-forward model disagree about the last session.

    ``current["state_id"]`` comes from the final fit (trained through the last session), whereas
    the causal history (``assignments``) scores the last session with the most recent walk-forward
    fit. Both are legitimate, but a reader comparing the current-regime display with the last
    shaded session of the causal chart deserves an explanation when they differ.
    """
    wf_state = current.get("walkforward_state_id")
    state = current.get("state_id")
    if wf_state is None or state is None or int(wf_state) == int(state):
        return None
    date = pd.Timestamp(current["date"]).date().isoformat()
    wf_date = current.get("walkforward_fit_date")
    wf_text = f" fitted through {pd.Timestamp(wf_date).date().isoformat()}" if wf_date is not None else ""
    return (
        f"For the last session ({date}) the final fit, trained on every session through that close, "
        f"assigns {state_column(int(state))}, while the causal walk-forward model{wf_text} assigned "
        f"{state_column(int(wf_state))}. The current regime uses the final fit; the historical "
        "causal assignments (and their chart) use the walk-forward models."
    )


__all__ = [
    "MAX_LISTED_DATES",
    "MIN_PROFILE_ROWS",
    "MixtureFit",
    "ORDERING_FEATURE",
    "PROFILE_COLUMNS",
    "PROFILE_LABEL_COLUMNS",
    "REGIME_DISCLAIMER",
    "REGIME_FEATURE_COLUMNS",
    "REGIME_METHOD_SUMMARY",
    "RETROSPECTIVE_LABEL",
    "RegimeFitError",
    "RegimeResult",
    "StateKeyDict",
    "average_durations",
    "compute_profiles",
    "current_consistency_note",
    "fit_mixture",
    "format_state",
    "hard_states",
    "initial_state_order",
    "match_components",
    "prepare_regime_features",
    "run_lengths",
    "run_regime_detection",
    "transition_counts",
    "transition_matrix",
    "validate_regime_config",
    "walkforward_fit_positions",
]
