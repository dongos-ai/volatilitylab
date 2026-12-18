"""Single-bound QLIKE fit and chronological replay. No model selection."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from src.models.variance import VarianceFit

from . import PLAN
from .features import CONTROLS, HAR, HOUR, design, targets
from .verify import require
from .walk import LAG, last_refit

HORIZON = 6
METHODS = ("controls", "har", "restricted")
WEEK = PLAN["refit_hours"] * HOUR
J = CONTROLS.index("log_168")
HAR_COLUMNS = [CONTROLS.index(k) for k in HAR]
TOLERANCE = 1e-8
# Post hoc numerical audit only. The planned KKT threshold above stays fixed.
PROFILE_TOLERANCE = 1e-6


def residual(record: dict) -> float:
    g = record["weekly_gradient"]
    active = record["restricted"] == 0
    return max(record["free_max"], abs(record["intercept_gradient"]), max(0, -g) if active else abs(g))


def check(record: dict) -> None:
    require(
        set(record)
        == {
            "n",
            "weekly_scale",
            "controls",
            "har",
            "restricted",
            "intercept_gradient",
            "free_max",
            "weekly_gradient",
            "profile_error",
        }
        and type(record["n"]) is int
        and record["n"] > 0
        and all(type(x) in (float, int) and np.isfinite(x) for x in record.values()),
        "certificate fields",
    )
    require(
        record["restricted"] == max(record["controls"], 0.0)
        and record["weekly_scale"] > 0
        and record["free_max"] >= 0
        and residual(record) <= TOLERANCE,
        "weekly constraint or KKT residual",
    )
    require(0 <= record["profile_error"] < PROFILE_TOLERANCE, "profiled log forecast agreement")


def solve(x: np.ndarray, y: np.ndarray) -> tuple[dict, dict]:
    """Use the unrestricted optimum if feasible, otherwise optimize on the boundary."""
    from scripts.audit_intraday import profile_fit

    require(x.shape == (len(y), len(CONTROLS)) and np.isfinite(x).all(), "training design")
    penalty = PLAN["alpha"]
    controls = VarianceFit.train(x, y, penalty)
    har = VarianceFit.train(x[:, HAR_COLUMNS], y, penalty)
    restricted = controls
    reduced = x
    if controls.slopes[J] < 0:
        reduced = np.delete(x, J, axis=1)
        boundary = VarianceFit.train(reduced, y, penalty)
        restricted = replace(
            boundary,
            center=controls.center,
            scale=controls.scale,
            medians=controls.medians,
            slopes=np.insert(boundary.slopes, J, 0.0),
        )
    # Recompute the FULL gradient, including the coordinate omitted by the boundary solve.
    z = (x - restricted.center) / restricted.scale
    eta = restricted.intercept + z @ restricted.slopes
    errors = 1 - y * np.exp(-eta)
    gradient = z.T @ errors / len(y) + penalty * restricted.slopes
    # A second optimizer eliminates the intercept analytically. Compare log forecasts in sample.
    intercept, b = profile_fit(reduced, y)
    record = {
        "n": len(y),
        "weekly_scale": float(controls.scale[J]),
        "controls": float(controls.slopes[J]),
        "har": float(har.slopes[HAR.index("log_168")]),
        "restricted": float(restricted.slopes[J]),
        "intercept_gradient": float(errors.mean()),
        "free_max": float(np.max(abs(np.delete(gradient, J)))),
        "weekly_gradient": float(gradient[J]),
        "profile_error": float(np.max(abs(eta - (intercept + reduced @ b)))),
    }
    check(record)
    return dict(zip(METHODS, (controls, har, restricted), strict=True)), record


def forecast(table: pd.DataFrame, first: pd.Timestamp, stop: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Emit on [first, stop) in cutoff time. No realised outcome determines a forecast."""
    t = table.index
    require(
        len(t)
        and str(t.tz) == "UTC"
        and t.equals(pd.date_range(t[0], t[-1], freq="h", tz="UTC"))
        and t[0] == t[0].floor("h")
        and first in t
        and stop - HOUR in t
        and first < stop,
        "constraint hourly clock",
    )
    x = np.ascontiguousarray(design(table)[list(CONTROLS)])
    y = targets(table, HORIZON).to_numpy()
    valid = np.isfinite(x).all(axis=1)
    maturity = t + (LAG + HORIZON) * HOUR
    pred = np.full((len(t), len(METHODS)), np.nan)
    records = {}
    for f in pd.date_range(last_refit(first), stop, freq=WEEK, inclusive="left"):
        eligible = (maturity > f - PLAN["training_hours"] * HOUR) & (maturity <= f)
        train = eligible & valid & np.isfinite(y)
        require(
            eligible.sum() == PLAN["training_hours"] and train.sum() >= PLAN["min_train"], "mature history"
        )
        fits, record = solve(x[train], y[train])
        records[str(f.date())] = record
        emit = (t >= max(f, first)) & (t < min(stop, f + WEEK)) & valid
        rows = x[emit]
        for i, key in enumerate(METHODS):
            pred[emit, i] = fits[key].variance(rows[:, HAR_COLUMNS] if key == "har" else rows)
    use = (t >= first) & (t < stop)
    require(np.isfinite(pred[use & valid]).all() and (pred[use & valid] > 0).all(), "variance forecasts")
    frame = pd.DataFrame(pred[use], index=t[use], columns=METHODS)
    frame["y"] = y[use]
    return frame, records
