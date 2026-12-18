"""Turn a strict one-minute calendar into hourly observations at exclusive UTC cutoffs."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from . import ANNUAL, FLOOR, PLAN

HOUR = pd.Timedelta(hours=1)
MINUTE = pd.Timedelta(minutes=1)
COLUMNS = (
    "rv",
    "rv5",
    "bipower",
    "down",
    "signed",
    "value",
    "imbalance",
    "mass",
    "pressure",
    "undo",
    "rotated",
    "reversal",
)
HAR = ("log_1", "log_6", "log_24", "log_168", "hour_sin", "hour_cos", "day_sin", "day_cos")
JUMP = HAR + ("jump", "down", "signed")
CONTROLS = JUMP + ("activity", "imbalance", "mass", "pressure", "undo")
FEATURES = {
    "har": HAR,
    "jump": JUMP,
    "controls": CONTROLS,
    "rotated": CONTROLS + ("rotated",),
    "reversal": CONTROLS + ("reversal",),
}


def minute_inputs(bars: pd.DataFrame, *, start=None, end=None) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """One prior close and 60 rows per hour. NaNs are gap markers, never interpolated."""
    idx = bars.index
    if (
        not isinstance(idx, pd.DatetimeIndex)
        or str(idx.tz) != "UTC"
        or not idx.is_unique
        or idx.empty
        or not idx.is_monotonic_increasing
        or idx.hasnans
        or not idx.equals(idx.floor("min"))
    ):
        raise ValueError("need a nonempty ordered UTC minute index")
    start = idx[0].floor("h") if start is None else pd.Timestamp(start)
    end = (idx[-1] + MINUTE).floor("h") if end is None else pd.Timestamp(end)
    if any(str(t.tz) != "UTC" or t.floor("h") != t for t in (start, end)) or end <= start:
        raise ValueError("need complete UTC hour boundaries")
    grid = pd.date_range(start - MINUTE, end, freq="min", inclusive="left")
    values = bars[["close", "quote", "buy"]].reindex(grid).to_numpy(dtype=np.float64)
    return pd.date_range(start + HOUR, end, freq="h", name="cutoff"), np.ascontiguousarray(values)


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def shock_terms(r: np.ndarray, value: np.ndarray, buy: np.ndarray):
    """Minute shocks and realised five-minute reversal fractions. The final five minutes cannot be shocks."""
    base = r[:, :55]
    variance = (r * r).sum(axis=1, keepdims=True)
    weights = divide(base * base, variance)
    weights[base * base <= 4 * variance / 60] = 0
    cash = value[:, :55]
    aligned = np.maximum(0, np.sign(base) * (2 * divide(buy[:, :55], cash) - 1))
    aligned[cash == 0] = 0
    turnover = divide(cash, value.mean(axis=1, keepdims=True))
    pressure = aligned * divide(np.abs(base), np.abs(base) + np.sqrt(variance / 60) * turnover)
    response = sum(r[:, j : 55 + j] for j in range(1, 6))
    return weights, pressure, np.clip(divide(-response, base), 0, 1)


def _hours(block: np.ndarray) -> np.ndarray:
    price = block[:, 0]
    r = np.log(price[1:] / price[:-1]).reshape(-1, 60)
    r5 = np.log(price[5::5] / price[:-5:5]).reshape(-1, 12)
    value = block[1:, 1].reshape(-1, 60)
    buy = block[1:, 2].reshape(-1, 60)
    w, p, a = shock_terms(r, value, buy)
    variance = (r * r).sum(axis=1)
    bv = (np.pi / 2) * (60 / 59) * np.abs(r[:, 1:] * r[:, :-1]).sum(axis=1)
    volume = value.sum(axis=1)
    imbalance = divide(np.abs(2 * buy.sum(axis=1) - volume), volume)
    output = np.column_stack(
        [
            variance,
            (r5 * r5).sum(axis=1),
            bv,
            divide((np.minimum(0, r) ** 2).sum(axis=1), variance),
            divide(r.sum(axis=1), np.sqrt(variance)),
            volume,
            imbalance,
            w.sum(axis=1),
            (w * p).sum(axis=1),
            (w * a).sum(axis=1),
            (w * p * np.roll(a, 27, axis=1)).sum(axis=1),
            (w * p * a).sum(axis=1),
        ]
    )
    output[~np.isfinite(output).all(axis=1)] = np.nan
    return output


def validate_matrix(x: np.ndarray) -> int:
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 61 or (len(x) - 1) % 60:
        raise ValueError("expected one prior observation and complete hours")
    if x.dtype != np.float64 or not x.flags.c_contiguous:
        raise ValueError("expected contiguous float64 candles")
    if np.isinf(x).any() or (x[:, 0] <= 0).any() or (x[:, 1:] < 0).any() or (x[:, 2] > x[:, 1]).any():
        raise ValueError("invalid price or volume")
    return (len(x) - 1) // 60


def reduce_numpy(x: np.ndarray) -> np.ndarray:
    n = validate_matrix(x)
    out = np.empty((n, len(COLUMNS)))
    for i in range(0, n, 2048):
        out[i : i + 2048] = _hours(x[i * 60 : (i + 2048) * 60 + 1])
    return out


def clock(bars: pd.DataFrame, reducer: Callable = reduce_numpy, *, start=None, end=None) -> pd.DataFrame:
    times, x = minute_inputs(bars, start=start, end=end)
    df = pd.DataFrame(reducer(x), columns=COLUMNS, index=times)
    df["zero"] = (x[1:, 1] == 0).reshape(-1, 60).sum(axis=1)
    df["missing"] = np.isnan(x[1:, 0]).reshape(-1, 60).sum(axis=1)
    return df


def design(table: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=table.index)
    v = table.rv.clip(lower=FLOOR / ANNUAL) * ANNUAL
    for k in (1, 6, 24, 168):
        result[f"log_{k}"] = np.log(v.rolling(k).mean())
    target = table.index + PLAN["embargo_hours"] * HOUR
    for unit, angles in (("hour", 2 * np.pi * target.hour / 24), ("day", 2 * np.pi * target.dayofweek / 7)):
        result[unit + "_sin"] = np.sin(angles)
        result[unit + "_cos"] = np.cos(angles)
    result["jump"] = ((table.rv - table.bipower) / table.rv.clip(lower=FLOOR / ANNUAL)).clip(lower=0)
    result["activity"] = np.log(table.value.clip(lower=1) / table.value.rolling(24).mean().clip(lower=1))
    for key in ("down", "signed", "imbalance", "mass", "pressure", "undo", "rotated", "reversal"):
        result[key] = table[key]
    return result


def targets(table: pd.DataFrame, h: int, sampling: int = 1) -> pd.Series:
    """Index by T. Positive shift of label availability is handled separately at training time."""
    if sampling not in (1, 5) or h < 1:
        raise ValueError("invalid horizon or sampling interval")
    hourly = table.rv if sampling == 1 else table.rv5
    # Join on the actual maturity clock. Do not infer elapsed time by counting stored rows.
    by_maturity = (hourly.rolling(h).mean() * ANNUAL).clip(lower=FLOOR)
    maturity = table.index + (h + PLAN["embargo_hours"]) * HOUR
    return by_maturity.reindex(maturity).set_axis(table.index)
