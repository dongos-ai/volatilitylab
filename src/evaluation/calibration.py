"""QLIKE scale diagnostics. Only delayed_scales is available at forecast time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.evaluation.losses import variance_ratios


@dataclass(frozen=True)
class ConstantScale:
    multiplier: float
    gain: float


def _validate(actual: np.ndarray, raw: np.ndarray, n: int, known: int) -> None:
    if n == 0 or actual.shape != (n,) or raw.shape != (n,):
        raise ValueError("need one observation per forecast")
    if not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError("raw volatility must be finite and positive")
    if not np.isfinite(actual[:known]).all() or (actual[:known] < 0).any():
        raise ValueError("missing or invalid matured volatility")


def constant_scale(actual: ArrayLike, raw: ArrayLike) -> ConstantScale:
    """Best ex-post constant variance multiplier and its mean reduction in QLIKE.

    For r = realised/raw variance, scaling by c changes the average score
    by mean(r)*(1/c - 1) + log(c). Its derivative vanishes at mean(r).
    This calculation uses every outcome. It is never passed to a forecaster.
    """
    y, p = np.asarray(actual, dtype=float), np.asarray(raw, dtype=float)
    _validate(y, p, p.size, p.size)
    c = float(variance_ratios(y, p).mean())
    if not np.isfinite(c) or c <= 0:
        raise ValueError("non-finite variance multiplier")
    return ConstantScale(c, float(c - 1 - np.log(c)))


def delayed_scales(
    origins: pd.DatetimeIndex,
    label_dates: pd.DatetimeIndex,
    actual: ArrayLike,
    raw: ArrayLike,
    window: int,
) -> np.ndarray:
    """Estimate one variance multiplier per origin from *completed* raw forecasts.

    Arrays are volatilities in decimal units in forecast order. Label dates
    are the closes at which outcomes become available, including the close
    itself. Pending outcomes may be absent. Until the full window matures
    return NaN. Each industry and horizon needs its own chronological path.
    """
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("expected a positive calibration window")
    if len(origins) != len(label_dates) or not len(origins):
        raise ValueError("need a maturity date per origin")
    for index in (origins, label_dates):
        if (
            not isinstance(index, pd.DatetimeIndex)
            or index.hasnans
            or not index.is_monotonic_increasing
            or not index.is_unique
        ):
            raise ValueError("dates must be complete, unique and chronological")
    if origins.tz != label_dates.tz or (label_dates <= origins).any():
        raise ValueError("each outcome must mature after its forecast in the same time zone")
    known = label_dates.searchsorted(origins, side="right")
    n = int(known[-1])
    y, p = np.asarray(actual, dtype=float), np.asarray(raw, dtype=float)
    _validate(y, p, len(origins), n)
    result = np.full(len(origins), np.nan)
    if n >= window:
        ratios = variance_ratios(y[:n], p[:n])
        if not np.isfinite(ratios).all() or (ratios <= 0).any():
            raise ValueError("invalid variance ratios")
        means = pd.Series(ratios).rolling(window).mean().to_numpy()
        ready = known >= window
        result[ready] = means[known[ready] - 1]
    return result
