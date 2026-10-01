"""Out-of-sample diagnostics for the forecast prediction intervals.

The walk-forward layer (``src.models.intervals`` / ``src.models.walkforward``) produces, for
every out-of-sample (OOS) row ``t``, a nominal ``nominal`` (e.g. 80%) prediction interval
``[lower_t, upper_t]`` for the forward realised volatility ``y_t`` over sessions
``t+1..t+h``. This module only *measures* how those intervals behaved once the outcomes
became observable; it never re-calibrates anything.

Definitions (all computed over the "evaluated rows", see below)
-----------------------------------------------------------------
* hit_t              = 1 if ``lower_t <= y_t <= upper_t`` else 0      (closed interval)
* realised coverage  = mean(hit_t)
* average width      = mean(upper_t - lower_t)                          (decimal vol units)
* rolling coverage   = trailing ``window``-row mean of hit_t (``min_periods=window``), computed
  over evaluated rows in chronological order, i.e. rows, not calendar days.

Evaluated rows are the OOS rows whose target is observable (``y_true`` finite) and whose
interval exists (``lower``/``upper`` not NaN; an unbounded ``upper = +inf`` is allowed and counts
as a hit when ``y_t >= lower_t``). ``segment`` optionally restricts them to one evaluation
segment ("dev", "holdout", "gap"). Rows of the final ``h`` sessions have no target and are
never evaluated.

Interpretation caveats
----------------------
Realised coverage is an *estimate* with sampling error. Consecutive h-session targets overlap
(rows ``t`` and ``t+1`` share ``h-1`` returns) and volatility clusters, so hits are strongly
positively autocorrelated: the effective number of independent observations can be far below
``n`` (a rough guide is the number of non-overlapping h-session windows, about ``n / h``).
Coverage can also drift away from nominal because the calibration
residuals come from an earlier period than the forecasts (regime shifts, changing volatility
level). Nominal coverage is therefore a design target, not a guarantee.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MIN_COVERAGE_OBS: int = 60
"""Below this many evaluated rows a 'too few observations' warning is emitted."""

COVERAGE_TOLERANCE: float = 0.10
"""Absolute deviation |realised - nominal| above which a miscalibration warning is emitted."""

DEFAULT_ROLLING_WINDOW: int = 63

_FOLD_COLUMNS: list[str] = ["segment", "start", "end", "n", "realized_coverage", "avg_width",
                            "nominal", "coverage_minus_nominal"]


@dataclass
class IntervalDiagnostics:
    """Measured behaviour of the prediction intervals over a set of labelled OOS rows.

    ``realized_coverage``/``avg_width``/``start``/``end`` are ``None`` when no row could be
    evaluated. ``by_fold`` is indexed by fold label ("D1".."Dk", "H"); rows whose fold label
    is empty (the purge gap) are not part of any fold and are omitted from it.
    """

    nominal: float
    realized_coverage: float | None
    n: int
    avg_width: float | None
    start: str | None
    end: str | None
    by_fold: pd.DataFrame
    rolling_coverage: pd.Series  # trailing `window`-row hit rate on the evaluated rows
    warnings: list[str] = field(default_factory=list)
    segment: str | None = None
    window: int = DEFAULT_ROLLING_WINDOW
    n_unbounded: int = 0  # evaluated rows whose interval has an infinite bound

    def to_dict(self) -> dict:
        """JSON-friendly scalar summary (tables excluded)."""
        return {
            "nominal": self.nominal,
            "realized_coverage": self.realized_coverage,
            "n": self.n,
            "avg_width": self.avg_width,
            "start": self.start,
            "end": self.end,
            "segment": self.segment,
            "window": self.window,
            "n_unbounded": self.n_unbounded,
            "warnings": list(self.warnings),
        }


def _iso(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def interval_hits(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Element-wise hit indicator ``lower <= y <= upper`` as float (1.0/0.0).

    Inputs must already be filtered to evaluable rows (finite ``y``, non-NaN bounds).
    """
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return ((lo <= y) & (y <= hi)).astype(float)


def _mean_finite_width(lower: np.ndarray, upper: np.ndarray) -> tuple[float | None, int]:
    """Mean of ``upper - lower`` over rows with a finite width; also returns #unbounded rows."""
    width = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    finite = np.isfinite(width)
    n_unbounded = int((~finite).sum())
    if not finite.any():
        return None, n_unbounded
    return float(np.mean(width[finite])), n_unbounded


def _evaluable_rows(pred_df: pd.DataFrame, segment: str | None) -> tuple[pd.DataFrame, int]:
    """Rows usable for coverage and the number of labelled rows dropped for a missing interval."""
    for col in ("y_true", "lower", "upper"):
        if col not in pred_df.columns:
            raise ValueError(f"interval_diagnostics: predictions frame lacks column {col!r}")
    df = pred_df
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
    if segment is not None:
        if "segment" not in df.columns:
            raise ValueError("interval_diagnostics: a segment was requested but the frame has no 'segment' column")
        df = df.loc[df["segment"].astype(str).to_numpy() == segment]
    y = df["y_true"].to_numpy(dtype=float)
    lo = df["lower"].to_numpy(dtype=float)
    hi = df["upper"].to_numpy(dtype=float)
    labelled = np.isfinite(y)
    has_interval = ~np.isnan(lo) & ~np.isnan(hi)
    usable = labelled & has_interval
    n_missing_interval = int((labelled & ~has_interval).sum())
    return df.loc[usable], n_missing_interval


def _by_fold_table(rows: pd.DataFrame, hits: np.ndarray, nominal: float) -> pd.DataFrame:
    """Coverage per validation fold (D1..Dk in numeric order, then H)."""
    empty = pd.DataFrame(columns=_FOLD_COLUMNS, index=pd.Index([], name="fold"))
    if "fold" not in rows.columns or rows.empty:
        return empty
    folds = rows["fold"].fillna("").astype(str).to_numpy()
    records: dict[str, dict] = {}
    for label in _ordered_fold_labels(folds):
        sel = folds == label
        sub = rows.loc[sel]
        cov = float(np.mean(hits[sel]))
        width, _ = _mean_finite_width(sub["lower"].to_numpy(dtype=float), sub["upper"].to_numpy(dtype=float))
        seg = _single_segment(sub)
        records[label] = {
            "segment": seg,
            "start": _iso(sub.index[0]),
            "end": _iso(sub.index[-1]),
            "n": int(sel.sum()),
            "realized_coverage": cov,
            "avg_width": width,
            "nominal": nominal,
            "coverage_minus_nominal": cov - nominal,
        }
    if not records:
        return empty
    out = pd.DataFrame.from_dict(records, orient="index")[_FOLD_COLUMNS]
    out.index.name = "fold"
    return out


def _single_segment(sub: pd.DataFrame) -> str:
    if "segment" not in sub.columns:
        return ""
    values = pd.unique(sub["segment"].astype(str))
    return str(values[0]) if len(values) == 1 else "mixed"


def _ordered_fold_labels(folds: np.ndarray) -> list[str]:
    """Non-empty fold labels ordered D1, D2, ..., Dk (numerically), then H, then anything else."""
    labels = [f for f in pd.unique(folds) if f and f.lower() != "nan"]

    def key(label: str) -> tuple[int, int, str]:
        if label.startswith("D") and label[1:].isdigit():
            return (0, int(label[1:]), label)
        if label == "H":
            return (1, 0, label)
        return (2, 0, label)

    return sorted(labels, key=key)


def interval_diagnostics(pred_df: pd.DataFrame, nominal: float, segment: str | None = None,
                         window: int = DEFAULT_ROLLING_WINDOW) -> IntervalDiagnostics:
    """Realised coverage, width and stability of the OOS prediction intervals.

    Parameters
    ----------
    pred_df:
        Walk-forward predictions frame (index = date) with at least ``y_true, lower, upper``;
        ``segment`` and ``fold`` are used when present.
    nominal:
        Nominal coverage of the intervals, in (0, 1), e.g. 0.8.
    segment:
        Restrict to one evaluation segment ("dev", "holdout", ...); ``None`` = every labelled
        OOS row (dev, gap and holdout).
    window:
        Row window of the rolling hit rate (default 63 rows, about one quarter).

    Warnings are produced when fewer than ``MIN_COVERAGE_OBS`` rows are evaluated and when
    ``|realised - nominal| > COVERAGE_TOLERANCE``; the latter explains that time dependence and
    regime shifts can make realised coverage differ from nominal.
    """
    if not 0.0 < nominal < 1.0:
        raise ValueError(f"nominal coverage must be in (0, 1), got {nominal}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    rows, n_missing_interval = _evaluable_rows(pred_df, segment)
    n = int(len(rows))
    where = f" in the {segment} segment" if segment else ""
    warnings: list[str] = []

    if n_missing_interval:
        warnings.append(
            f"{n_missing_interval} labelled out-of-sample row(s){where} have no prediction interval "
            "(for example, insufficient calibration history) and are excluded from coverage."
        )

    if n == 0:
        warnings.append(f"No labelled out-of-sample rows with prediction intervals{where}; coverage cannot be assessed.")
        logger.info("interval_diagnostics: no evaluable rows%s", where)
        return IntervalDiagnostics(
            nominal=float(nominal), realized_coverage=None, n=0, avg_width=None, start=None, end=None,
            by_fold=_by_fold_table(rows, np.array([]), nominal),
            rolling_coverage=pd.Series(dtype=float, name="rolling_coverage"),
            warnings=warnings, segment=segment, window=window, n_unbounded=0,
        )

    y = rows["y_true"].to_numpy(dtype=float)
    lo = rows["lower"].to_numpy(dtype=float)
    hi = rows["upper"].to_numpy(dtype=float)
    hits = interval_hits(y, lo, hi)
    realized = float(np.mean(hits))
    avg_width, n_unbounded = _mean_finite_width(lo, hi)

    if "in_interval" in rows.columns:
        stored = rows["in_interval"].to_numpy(dtype=float)
        known = np.isfinite(stored)
        mismatches = int((stored[known] != hits[known]).sum())
        if mismatches:
            logger.warning("interval_diagnostics: %d rows where stored in_interval disagrees with "
                           "lower <= y_true <= upper; using the recomputed value", mismatches)

    if n < MIN_COVERAGE_OBS:
        warnings.append(
            f"Only {n} labelled observations{where}: too few observations to assess interval "
            f"coverage reliably (at least {MIN_COVERAGE_OBS} recommended)."
        )
    gap = realized - nominal
    # Tiny slack so that a deviation of exactly 10 percentage points (e.g. 70/100 vs 0.80,
    # which is 0.10000000000000009 in floating point) does not trigger the warning.
    if abs(gap) > COVERAGE_TOLERANCE + 1e-9:
        direction = "below" if gap < 0 else "above"
        warnings.append(
            f"Realised coverage {realized:.1%}{where} is {abs(gap) * 100:.1f} percentage points "
            f"{direction} the nominal {nominal:.0%}. Time dependence (overlapping multi-session targets, volatility "
            "clustering) and regime shifts between the calibration and evaluation periods can make "
            "actual coverage differ from nominal; coverage is not guaranteed."
        )
    if n_unbounded:
        warnings.append(
            f"{n_unbounded} interval(s){where} have an unbounded upper limit (calibration sample too "
            "small for the requested quantile); they are excluded from the average width."
        )

    rolling = pd.Series(hits, index=rows.index, name="rolling_coverage").rolling(window, min_periods=window).mean()

    return IntervalDiagnostics(
        nominal=float(nominal),
        realized_coverage=realized,
        n=n,
        avg_width=avg_width,
        start=_iso(rows.index[0]),
        end=_iso(rows.index[-1]),
        by_fold=_by_fold_table(rows, hits, nominal),
        rolling_coverage=rolling,
        warnings=warnings,
        segment=segment,
        window=window,
        n_unbounded=n_unbounded,
    )
