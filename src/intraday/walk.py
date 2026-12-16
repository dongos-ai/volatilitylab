"""Rolling QLIKE fits and empirical predictive distributions on one fixed UTC clock."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.variance import VarianceFit

from . import HORIZONS, MODELS, PLAN
from .features import FEATURES, HOUR, design, targets

ANCHOR = pd.Timestamp(PLAN["start_test"], tz="UTC")
LAG = PLAN["embargo_hours"]
PROBS = np.asarray(PLAN["quantiles"])
QUANTILES = tuple(f"q{round(p * 100):02}" for p in PROBS)
DISTRIBUTIONS = (*MODELS, "unconditional")


def scores(realised, forecast):
    y, x = np.broadcast_arrays(np.asarray(realised, float), np.asarray(forecast, float))
    if not (np.isfinite(y).all() and np.isfinite(x).all() and (x > 0).all() and (y > 0).all()):
        raise ValueError("QLIKE requires finite positive variance")
    ratio = y / x
    return ratio - 1 - np.log(ratio)


def warmup(first_target: pd.Timestamp) -> pd.Timestamp:
    return first_target - (LAG + max(HORIZONS) + PLAN["calibration_hours"] + 1) * HOUR


def last_refit(t: pd.Timestamp) -> pd.Timestamp:
    delta = PLAN["refit_hours"] * HOUR
    return ANCHOR + ((t - ANCHOR) // delta) * delta


def predict(table: pd.DataFrame, h: int, first: pd.Timestamp) -> tuple[pd.DataFrame, list[dict]]:
    """Keep a forecast even when its future outcome is absent. A gap invalidates all competitors together."""
    times = table.index
    if (
        h not in HORIZONS
        or not len(times)
        or first not in times
        or str(times.tz) != "UTC"
        or not times.equals(pd.date_range(times[0], times[-1], freq="h"))
        or times[0].floor("h") != times[0]
    ):
        raise ValueError("invalid forecast hour, horizon or noncontiguous UTC hours")
    x = design(table)
    inputs = {k: np.ascontiguousarray(x[list(cols)]) for k, cols in FEATURES.items()}
    valid = np.isfinite(x.to_numpy()).all(axis=1)
    y = targets(table, h).to_numpy()
    observed = np.isfinite(y) & valid
    forecast = {k: np.full(len(times), np.nan) for k in MODELS}
    records = []
    fit_times = pd.Series(pd.NaT, index=times, dtype="datetime64[us, UTC]")
    first_loc = times.get_loc(first)
    unit = PLAN["refit_hours"]
    for F in pd.date_range(last_refit(first), times[-1], freq=f"{unit}h"):
        ref = (F - times[0]) // HOUR
        end = ref - LAG - h + 1
        begin = end - PLAN["training_hours"]
        if begin < 0:
            raise ValueError(f"incomplete training history for {F}")
        train = begin + np.flatnonzero(observed[begin:end])
        if len(train) < PLAN["min_train"]:
            raise ValueError(f"insufficient mature labels for {F}")
        idx = np.arange(max(first_loc, ref), min(ref + unit, len(times)))
        fit_times.iloc[idx] = F
        emit = idx[valid[idx]]
        latest = times[train[-1]]
        row = {
            "cutoff": F.isoformat(),
            "first_origin": times[train[0]].isoformat(),
            "latest_origin": latest.isoformat(),
            "latest_label": (latest + (h + LAG) * HOUR).isoformat(),
            "count": len(train),
            "horizon": h,
            "models": {},
        }
        forecast["trailing"][emit] = np.exp(x["log_24"].to_numpy()[emit])
        for name, data in inputs.items():
            fit = VarianceFit.train(data[train], y[train], PLAN["alpha"])
            forecast[name][emit] = fit.variance(data[emit])
            row["models"][name] = {
                "center": fit.center.tolist(),
                "scale": fit.scale.tolist(),
                "slopes": fit.slopes.tolist(),
                "intercept": fit.intercept,
                "iterations": fit.iterations,
                "gradient": fit.gradient_norm,
            }
        records.append(row)
    frame = pd.DataFrame(forecast, index=times)
    frame["fit"] = fit_times
    frame["y"] = y
    frame["y5"] = targets(table, h, 5)
    threshold = x.log_24.shift(1).rolling(720, min_periods=480).quantile(0.75)
    frame["state"] = np.where(
        threshold.isna() | x.log_24.isna(), "unknown", np.where(x.log_24 > threshold, "high", "ordinary")
    )
    return frame.loc[first:], records


def quantile_grid(values: np.ndarray, window: int, minimum: int) -> np.ndarray:
    """Reference streaming order statistics. Rows include the last available observation."""
    if values.ndim != 1 or not 1 <= minimum <= window or np.isinf(values).any():
        raise ValueError("invalid calibration window or ratio")
    roll = pd.Series(values).rolling(window, min_periods=minimum)
    return np.column_stack([roll.quantile(q) for q in PROBS])


def intervals(p: pd.DataFrame, h: int, grid=quantile_grid) -> dict[str, np.ndarray]:
    """Translate a trailing distribution of mature variance ratios to volatility quantiles."""
    if h not in HORIZONS or not p.index.equals(pd.date_range(p.index[0], p.index[-1], freq="h")):
        raise ValueError("invalid outcome clock")
    result = {}
    for k in DISTRIBUTIONS:
        point = np.ones(len(p)) if k == "unconditional" else p[k].to_numpy()
        ratios = (p.y / point).shift(h + LAG).to_numpy()
        q = grid(ratios, PLAN["calibration_hours"], PLAN["min_calibration"])
        result[k] = np.sqrt(q * point[:, None])
    return result


def build_table(
    table: pd.DataFrame, h: int, first: pd.Timestamp, grid=quantile_grid
) -> tuple[pd.DataFrame, list[dict]]:
    p, fits = predict(table, h, first)
    out = intervals(p, h, grid)
    q = pd.DataFrame(
        {k + "_" + q: v[:, i] for k, v in out.items() for i, q in enumerate(QUANTILES)}, index=p.index
    )
    return pd.concat([p, q], axis=1), fits
