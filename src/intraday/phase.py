"""Exact cut positions and duration weights for realised variance on one observed trade path."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Distribution:
    """One value on each successive (left, end] interval. The last value also applies at zero."""

    end: np.ndarray
    rv: np.ndarray

    @property
    def widths(self) -> np.ndarray:
        return np.diff(self.end, prepend=0)

    @property
    def mean(self) -> float:
        return float((self.rv * self.widths).sum() / self.end[-1])

    def percentiles(self) -> np.ndarray:
        """A weighted inverse CDF. Choose the lower value at an exact probability boundary."""
        order = np.argsort(self.rv)
        cdf = self.widths[order].cumsum()
        # Integer thresholds avoid changing the selected step by a rounding error.
        ranks = np.array([(i * int(cdf[-1]) + 99) // 100 for i in range(101)])
        return self.rv[order[cdf.searchsorted(ranks)]]


def _log_change(a, b):
    close = abs(a - b) < np.minimum(a, b)
    out = np.log(a) - np.log(b)
    out[close] = np.log1p((a[close] - b[close]) / b[close])
    return out


def _length(number) -> int:
    if (
        not isinstance(number, (int, np.integer))
        or isinstance(number, bool)
        or not 0 < int(number) <= np.iinfo(np.int64).max
    ):
        raise ValueError("require positive integer clock durations")
    return int(number)


def distribution(times, prices, prior: float, *, step: int, span: int) -> Distribution:
    """Sweep every phase, keeping endpoints fixed. No interpolation between transactions.

    Let the clock run from 0 to span in integer ticks, with transaction times in [0, span).
    Each interior price cut uses the last trade strictly before it. When a cut moves across
    a print, only two increments change. Sort these changes by time modulo the grid spacing.
    O(n log n) time and O(n) space, irrespective of clock resolution or the number of cuts.
    """
    step, span = _length(step), _length(span)
    t, p = np.asarray(times), np.asarray(prices)
    if t.ndim != 1 or t.shape != p.shape or (t.size and t.dtype.kind not in "iu"):
        raise ValueError("expected paired vectors and integer times")
    t = t.astype(np.int64, copy=False)
    if t.size and (t[0] < 0 or t[-1] >= span or np.any(t[1:] < t[:-1])):
        raise ValueError("trade clock outside the interval or out of order")
    if p.dtype.kind not in "iuf" or np.ndim(prior) or np.asarray(prior).dtype.kind not in "iuf":
        raise ValueError("expected real prices")
    p = p.astype(np.float64, copy=False)
    if not (0 < prior < np.inf and (p > 0).all() and np.isfinite(p).all()):
        raise ValueError("positive finite prices required")
    if not len(t):
        return Distribution(np.array([step]), np.array([0.0]))

    # Earlier fills at a tied timestamp can never be observed at a strict time cut.
    keep = np.r_[t[1:] != t[:-1], True]
    t = t[keep]
    levels = np.r_[float(prior), p[keep]]
    # Start at phase zero. Empty intervals contribute zero, so only occupied bins matter.
    bucket, phase = np.divmod(t, step)
    last = np.r_[True, bucket[1:] != bucket[:-1], True]
    marks = levels[last]
    regular = float(np.sum(_log_change(marks[1:], marks[:-1]) ** 2))

    # At an equal offset process earlier cuts first. The left mark has already moved
    # across a print at t-step, the right one has not yet crossed a print at t+step.
    # Clamp before addition to keep integer clocks in range.
    left = levels[t.searchsorted(t - step, side="right")]
    right = levels[t.searchsorted(np.minimum(t, span - step) + step, side="left")]
    old, new = levels[:-1], levels[1:]
    # New minus old sums of the two squares, factored in log units.
    delta = 2 * _log_change(new, old) * (_log_change(new, left) + _log_change(old, right))
    cuts, index = np.unique(np.r_[phase, 0], return_inverse=True)
    jumps = np.bincount(index[:-1], weights=delta, minlength=len(cuts))
    values = regular + np.cumsum(jumps)
    scale = regular + float(abs(delta).sum())
    tolerance = 1e-12 * scale
    if abs(values[-1] - regular) > tolerance or values.min() < -tolerance or not np.isfinite(values).all():
        raise ArithmeticError("phase sweep did not return to the initial variance")
    values[-1] = regular
    return Distribution(np.r_[cuts[1:], step], np.maximum(values, 0.0))
