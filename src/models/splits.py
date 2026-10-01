"""Purged, chronological walk-forward splitting (docs/architecture.md §0 and §4).

Everything here works on integer row positions ``p`` of the modelling frame. The target on
row ``p`` covers returns ``p+1 .. p+h`` and becomes observable at the close of session
``p + h``.

Construction of one refit window at session ``T`` (horizon ``h``, calibration size ``C``)::

    observable labelled rows at the close of T : p <= T - h
    calibration rows                           : c0 .. T - h,  c0 = T - h - C + 1
    training rows (purged)                     : first_pos .. c0 - h   (p + h <= c0)
                                                 (rolling: at most max_train_size rows,
                                                  ending at c0 - h)
    prediction rows                            : T .. predict_until - 1
    point-model training rows                  : first_pos .. T - h   (every observable label;
                                                 rolling: at most max_train_size rows)

The *training* rows above are those of the calibration ("companion") model. With
``ModelConfig.point_model_training == "all_observable"`` (default) the point forecast comes from
a second fit on ``point_train_idx`` -- every row whose label is observable at the close of T --
so the point model is as fresh as the data allow; the calibration residuals still come from
the companion model that never saw the calibration segment. With ``"before_calibration"`` the
point model is the companion model itself (strict split layout).

so every training target window ends no later than session ``c0`` (it never overlaps a
calibration target window, which starts at ``c0 + 1``) and every calibration target window
ends no later than ``T``. Prediction target windows start at ``T + 1``.

Row counts. With ``first_pos = 0`` the number of training rows at ``T`` is
``T - 2h - C + 2``; the earliest refit with at least ``min_train`` training rows is therefore

    T0 = first_pos + min_train + C + 2h - 2
       = first_pos + min_train + (h - 1) + C + (h - 1)

i.e. ``min_train`` training rows, ``h - 1`` purged rows between training and calibration,
``C`` calibration rows and ``h - 1`` rows between the last calibration row and ``T`` whose
labels are not yet observable. To obtain ``min_eval`` *labelled* out-of-sample rows
(``T0 .. N-1-h``) the frame needs

    N >= T0 + min_eval + h        (the final h rows never have a label)

which is :func:`minimum_rows_required`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.errors import InsufficientHistoryError

logger = logging.getLogger(__name__)

SEGMENTS: tuple[str, ...] = ("dev", "gap", "holdout", "unlabeled")
_FLOAT_TOL = 1e-9


@dataclass(frozen=True)
class RefitWindow:
    """Row positions used by one model fit at ``refit_pos`` (all int64, sorted)."""

    refit_pos: int
    train_idx: np.ndarray
    cal_idx: np.ndarray
    predict_idx: np.ndarray
    point_train_idx: np.ndarray | None = None   # every row with a label observable at refit_pos

    @property
    def n_train(self) -> int:
        return int(self.train_idx.size)

    @property
    def n_cal(self) -> int:
        return int(self.cal_idx.size)


# ---------------------------------------------------------------------------------------
# Requirements
# ---------------------------------------------------------------------------------------
def first_refit_position(horizon: int, min_train: int, cal_size: int, first_pos: int = 0) -> int:
    """Earliest refit ``T0 = first_pos + min_train + cal_size + 2*horizon - 2`` (see module doc)."""
    _check_positive(horizon=horizon, min_train=min_train, cal_size=cal_size)
    return first_pos + min_train + cal_size + 2 * horizon - 2


def minimum_rows_required(horizon: int, min_train: int, cal_size: int, min_eval: int) -> int:
    """Modelling rows needed for at least ``min_eval`` labelled out-of-sample rows.

    ``min_train + (horizon - 1) + cal_size + (horizon - 1) + min_eval + horizon``: minimum
    training rows, two purge gaps of ``horizon - 1`` rows (training->calibration and
    calibration->first forecast), calibration rows, labelled evaluation rows, and the final
    ``horizon`` rows whose targets are not yet observable.
    """
    if min_eval < 0:
        raise ValueError("min_eval must be >= 0")
    return first_refit_position(horizon, min_train, cal_size) + min_eval + horizon


def requirement_breakdown(horizon: int, min_train: int, cal_size: int, min_eval: int) -> list[tuple[str, int]]:
    """Components of :func:`minimum_rows_required` as ``(description, rows)`` pairs."""
    return [
        ("minimum training rows", min_train),
        (f"purge gap between training and calibration targets (horizon - 1 = {horizon - 1})", horizon - 1),
        ("calibration rows", cal_size),
        (f"purge gap before the first out-of-sample forecast (horizon - 1 = {horizon - 1})", horizon - 1),
        ("labelled out-of-sample evaluation rows", min_eval),
        (f"final rows without an observable {horizon}-session target", horizon),
    ]


# No "use a shorter horizon" remedy: the pipeline always computes the 20-session forecast for
# the volatility-targeting backtest (src.config.BACKTEST_HORIZON), and a 5-session run needs
# fewer rows than a 20-session one, so switching the displayed horizon never removes a shortfall.
HISTORY_REMEDIES: str = (
    "Remedies: choose an earlier start date (more history), or reduce the minimum training "
    "size / calibration size in the model configuration. Newly listed securities may simply "
    "not have enough history yet."
)


def insufficient_history_message(available: int, horizon: int, min_train: int, cal_size: int,
                                 min_eval: int, context: str = "the walk-forward evaluation") -> str:
    """User-readable explanation of why ``available`` modelling rows are not enough."""
    needed = minimum_rows_required(horizon, min_train, cal_size, min_eval)
    parts = "; ".join(f"{rows} {desc}" for desc, rows in requirement_breakdown(horizon, min_train, cal_size, min_eval))
    return (
        f"Not enough price history for {context} at the {horizon}-session horizon: "
        f"{available} modelling rows (sessions after the feature warm-up) are available but "
        f"{needed} are needed ({parts}). " + HISTORY_REMEDIES
    )


def single_refit_message(available: int, horizon: int, min_train: int, cal_size: int) -> str:
    """Explanation when not even ONE refit fits: ``T0 + 1`` rows are needed (``T0`` 0-based).

    Components: ``min_train`` training rows, ``h - 1`` purged rows, ``cal_size`` calibration
    rows, ``h - 1`` rows whose labels are not yet observable at the refit, and the refit row
    itself (its forecast needs no label).
    """
    needed = first_refit_position(horizon, min_train, cal_size) + 1
    return (
        f"Not enough price history for a single walk-forward refit at the {horizon}-session horizon: "
        f"{available} modelling rows are available but {needed} are needed ({min_train} minimum "
        f"training rows; {horizon - 1} purge gap between training and calibration targets; "
        f"{cal_size} calibration rows; {horizon - 1} rows whose targets are not yet observable at "
        f"the refit; 1 forecast row). " + HISTORY_REMEDIES
    )


# ---------------------------------------------------------------------------------------
# Windows and schedules
# ---------------------------------------------------------------------------------------
def make_refit_window(refit_pos: int, horizon: int, cal_size: int, first_pos: int = 0,
                      max_train_size: int | None = None, predict_until: int | None = None) -> RefitWindow:
    """Exact §0 construction of the train / calibration / prediction rows for a fit at ``T``.

    * calibration: ``c0 .. T - h`` with ``c0 = T - h - cal_size + 1``
    * training:    ``max(first_pos, c0 - h - max_train_size + 1) .. c0 - h``
    * prediction:  ``T .. predict_until - 1`` (default ``predict_until = T + 1``)

    Raises ``ValueError`` if the calibration block would start before ``first_pos`` or if
    no training row remains.
    """
    _check_positive(horizon=horizon, cal_size=cal_size)
    if max_train_size is not None and max_train_size < 1:
        raise ValueError("max_train_size must be >= 1 or None")
    T = int(refit_pos)
    if predict_until is None:
        predict_until = T + 1
    if predict_until <= T:
        raise ValueError(f"predict_until ({predict_until}) must be > refit_pos ({T})")
    cal_end = T - horizon
    c0 = cal_end - cal_size + 1
    if c0 < first_pos:
        raise ValueError(
            f"refit at position {T}: calibration rows would start at {c0} < first_pos {first_pos}"
        )
    train_end = c0 - horizon
    train_start = first_pos if max_train_size is None else max(first_pos, train_end - max_train_size + 1)
    if train_end < train_start:
        raise ValueError(f"refit at position {T}: no training rows remain after purging")
    point_end = T - horizon
    point_start = first_pos if max_train_size is None else max(first_pos, point_end - max_train_size + 1)
    return RefitWindow(
        refit_pos=T,
        train_idx=np.arange(train_start, train_end + 1, dtype=np.int64),
        cal_idx=np.arange(c0, cal_end + 1, dtype=np.int64),
        predict_idx=np.arange(T, int(predict_until), dtype=np.int64),
        point_train_idx=np.arange(point_start, point_end + 1, dtype=np.int64),
    )


def make_walkforward_schedule(n_rows: int, horizon: int, min_train: int, cal_size: int,
                              refit_every: int, first_pos: int = 0,
                              max_train_size: int | None = None,
                              end_pos: int | None = None) -> list[RefitWindow]:
    """Refit windows whose prediction blocks tile ``[T0, end_pos)`` without gaps/overlaps.

    ``T0`` is the earliest refit with ``len(train) >= min_train`` (see
    :func:`first_refit_position`); later refits happen every ``refit_every`` rows and each
    window predicts ``T .. min(T + refit_every, end) - 1``. Every window is checked with
    :func:`assert_no_overlap`. Raises :class:`InsufficientHistoryError` if ``T0 >= end``.
    """
    _check_positive(horizon=horizon, min_train=min_train, cal_size=cal_size, refit_every=refit_every)
    if max_train_size is not None and max_train_size < min_train:
        raise ValueError(f"max_train_size ({max_train_size}) must be >= min_train ({min_train})")
    end = n_rows if end_pos is None else int(end_pos)
    if end > n_rows:
        raise ValueError(f"end_pos ({end}) cannot exceed n_rows ({n_rows})")
    t0 = first_refit_position(horizon, min_train, cal_size, first_pos)
    if t0 >= end:
        # One prediction row (position T0, i.e. T0 + 1 rows from first_pos) is the minimum a
        # schedule can deliver; that row needs no observable label.
        raise InsufficientHistoryError(single_refit_message(end - first_pos, horizon, min_train, cal_size))
    windows: list[RefitWindow] = []
    for T in range(t0, end, refit_every):
        w = make_refit_window(T, horizon, cal_size, first_pos=first_pos,
                              max_train_size=max_train_size, predict_until=min(T + refit_every, end))
        assert_no_overlap(w, horizon)
        windows.append(w)
    logger.debug("walk-forward schedule: %d refits from %d to %d (h=%d, cal=%d, every=%d)",
                 len(windows), t0, end, horizon, cal_size, refit_every)
    return windows


def assert_no_overlap(window: RefitWindow, horizon: int) -> None:
    """Raise ``AssertionError`` if the window leaks future labels (explicit checks, not ``assert``).

    Checks: index arrays are sorted integers; every training row ``p`` satisfies
    ``p + h <= c0`` (first calibration row; ``<= T`` if there is no calibration block);
    every calibration row ``c`` satisfies ``c + h <= T``; every prediction row is ``>= T``;
    train, calibration and prediction rows are pairwise disjoint; every point-model training
    row ``p`` (if present) satisfies ``p + h <= T`` and is disjoint from the prediction rows.
    """
    T = int(window.refit_pos)
    arrays = {"train": window.train_idx, "cal": window.cal_idx, "predict": window.predict_idx}
    for name, arr in arrays.items():
        a = np.asarray(arr)
        if a.ndim != 1 or (a.size and not np.issubdtype(a.dtype, np.integer)):
            raise AssertionError(f"{name}_idx must be a 1-D integer array")
        if a.size > 1 and np.any(np.diff(a) <= 0):
            raise AssertionError(f"{name}_idx must be strictly increasing")
    train, cal, pred = (np.asarray(window.train_idx), np.asarray(window.cal_idx), np.asarray(window.predict_idx))
    if cal.size:
        c0 = int(cal.min())
        if train.size and int(train.max()) + horizon > c0:
            raise AssertionError(
                f"refit {T}: training row {int(train.max())} has a target window ending at "
                f"{int(train.max()) + horizon} > first calibration row {c0} (purge violated)"
            )
        if int(cal.max()) + horizon > T:
            raise AssertionError(
                f"refit {T}: calibration row {int(cal.max())} label is observable only at "
                f"{int(cal.max()) + horizon} > refit {T}"
            )
    elif train.size and int(train.max()) + horizon > T:
        raise AssertionError(f"refit {T}: training row {int(train.max())} label not observable at refit")
    if pred.size and int(pred.min()) < T:
        raise AssertionError(f"refit {T}: prediction row {int(pred.min())} precedes the refit")
    if window.point_train_idx is not None:
        point = np.asarray(window.point_train_idx)
        if point.ndim != 1 or (point.size and not np.issubdtype(point.dtype, np.integer)):
            raise AssertionError("point_train_idx must be a 1-D integer array")
        if point.size > 1 and np.any(np.diff(point) <= 0):
            raise AssertionError("point_train_idx must be strictly increasing")
        if point.size and int(point.max()) + horizon > T:
            raise AssertionError(
                f"refit {T}: point-model training row {int(point.max())} label is observable only at "
                f"{int(point.max()) + horizon} > refit {T}"
            )
        if np.intersect1d(point, pred).size:
            raise AssertionError(f"refit {T}: point-model training and prediction rows overlap")
    for (n1, a1), (n2, a2) in (
        (("train", train), ("cal", cal)), (("train", train), ("predict", pred)), (("cal", cal), ("predict", pred))
    ):
        if np.intersect1d(a1, a2).size:
            raise AssertionError(f"refit {T}: {n1} and {n2} rows overlap")


# ---------------------------------------------------------------------------------------
# Evaluation segments
# ---------------------------------------------------------------------------------------
def holdout_size(n_labelled: int, holdout_fraction: float, min_holdout: int) -> int:
    """``min(n, max(ceil(holdout_fraction * n), min_holdout))`` with a float-rounding guard.

    ``ceil`` is taken of ``holdout_fraction * n - 1e-9`` so that e.g. ``0.55 * 100`` (which is
    ``55.00000000000001`` in binary floating point) gives 55, not 56.
    """
    if n_labelled <= 0:
        return 0
    raw = math.ceil(holdout_fraction * n_labelled - _FLOAT_TOL)
    return int(min(n_labelled, max(raw, min_holdout)))


def assign_segments(n_rows: int, oos_start: int, horizon: int, holdout_fraction: float,
                    min_holdout: int, n_dev_folds: int) -> pd.DataFrame:
    """Evaluation segment and fold for every out-of-sample position ``p >= oos_start``.

    With ``last = n_rows - 1 - horizon`` (last labelled row) and ``n = last - oos_start + 1``
    labelled OOS rows:

    * ``holdout``: the last ``max(ceil(holdout_fraction * n), min_holdout)`` labelled rows
      (capped at ``n``), fold ``"H"``;
    * ``gap``: the ``horizon`` rows before the holdout (their labels are observable only after
      the holdout begins), fold ``""``;
    * ``dev``: all earlier labelled rows, split into ``min(n_dev_folds, n_dev)`` contiguous,
      near-equal folds ``"D1".."Dk"`` (``numpy.array_split`` sizes);
    * ``unlabeled``: rows ``> last``, fold ``""``.

    Returns a DataFrame indexed by position (name ``"pos"``) with columns ``segment``, ``fold``.
    """
    _check_positive(horizon=horizon)
    if not 0 <= oos_start <= n_rows:
        raise ValueError(f"oos_start ({oos_start}) must be within [0, n_rows={n_rows}]")
    positions = np.arange(oos_start, n_rows, dtype=np.int64)
    segment = np.full(positions.size, "unlabeled", dtype=object)
    fold = np.full(positions.size, "", dtype=object)
    last_labelled = n_rows - 1 - horizon
    n_lab = max(0, last_labelled - oos_start + 1)
    n_hold = holdout_size(n_lab, holdout_fraction, min_holdout)
    if n_lab > 0:
        hold_start = last_labelled - n_hold + 1
        gap_start = max(oos_start, hold_start - horizon)
        rel = positions - oos_start
        segment[(positions >= hold_start) & (positions <= last_labelled)] = "holdout"
        fold[(positions >= hold_start) & (positions <= last_labelled)] = "H"
        segment[(positions >= gap_start) & (positions < hold_start)] = "gap"
        n_dev = gap_start - oos_start
        if n_dev > 0:
            segment[rel < n_dev] = "dev"
            k = max(1, min(int(n_dev_folds), n_dev))
            for i, chunk in enumerate(np.array_split(np.arange(n_dev), k), start=1):
                fold[chunk] = f"D{i}"
    return pd.DataFrame(
        {"segment": segment.astype(str), "fold": fold.astype(str)},
        index=pd.Index(positions, name="pos"),
    )


# ---------------------------------------------------------------------------------------
def _check_positive(**values: int) -> None:
    for name, value in values.items():
        if int(value) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
