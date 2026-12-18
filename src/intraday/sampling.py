"""Post hoc AVAX diagnostic. Vary one measurement without changing any scored observation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT, STUDY, digest
from . import influence as case
from .constraint_model import solve
from .features import CONTROLS, FEATURES, HAR, HOUR, MINUTE, clock, design, targets
from .phase import distribution
from .phase_check import mean_square
from .replication_sources import COHORTS, checked_pins, load
from .verify import match, require
from .walk import scores

SITE = STUDY / "sampling" / "summary.json"
HOUR_US = 3_600_000_000
STEPS = (60, 300)
MODELS = ("har", "controls", "reversal", "restricted")
LOGS = ["log_1", "log_6", "log_24", "log_168"]
EVENT = case.EVENT
END = EVENT + HOUR
DAY = EVENT.normalize()
STARTS = pd.date_range(DAY, periods=24, freq="h")
EMIT = pd.date_range(case.FIT, periods=168, freq="h")
EXPOSED = EMIT < END + case.WEEK
ARMS = {
    "ordinary": (None, None),
    "labels": ("mean", None),
    "predictors": (None, "mean"),
    "both": ("mean", "mean"),
    **{f"p{q}": (f"p{q}", f"p{q}") for q in (5, 50, 95)},
}


def sources() -> dict:
    # The original audit already binds the monthly manifest, daily ZIP and shared estimator.
    paths = (
        "research/intraday/sampling-plan.md",
        "research/intraday/influence/summary.json",
        "research/intraday/constraint/summary.json",
        "src/intraday/phase.py",
        "src/intraday/phase_check.py",
        "src/intraday/sampling.py",
        "src/intraday/sampling_check.py",
        "src/intraday/constraint_model.py",
        "scripts/sampling.py",
    )
    return {**case.sources(), **{path: digest(ROOT / path) for path in paths}}


def measure(t, p, prior, seconds: int, ordinary: float, *, curve=False) -> dict:
    unit = seconds * 1_000_000
    law = distribution(t, p, prior, step=unit, span=HOUR_US)
    check = mean_square(t, p, prior, step=unit, span=HOUR_US)
    require(
        np.isclose(law.rv[-1], ordinary, atol=1e-15, rtol=1e-11)
        and np.isclose(law.mean, check, atol=1e-15, rtol=1e-11),
        "regular marks or independent kernel mean",
    )
    q = law.percentiles()
    out = {
        "intervals": len(law.end),
        "ordinary": float(law.rv[-1]),
        "mean": law.mean,
        "kernel": check,
        "above_us": int(law.widths[law.rv > law.rv[-1] * (1 + 1e-9)].sum()),
        **{f"p{k}": float(q[k]) for k in (0, 5, 50, 95, 100)},
    }
    if curve:
        out["percentiles"] = q.tolist()
    return out


def measurements(folder: Path, bars: pd.DataFrame, hourly: pd.DataFrame) -> list[dict]:
    # Check every trade against the minute archive first, then reread only prices and times.
    checked = case.tape(folder, bars)
    trades = pd.read_csv(folder / case.TRADES, header=None, usecols=[1, 4], float_precision="round_trip")
    t, p = trades[4].to_numpy(), trades[1].to_numpy()
    require(checked["trades"] == len(t) and digest(folder / case.TRADES) == case.TRADE_SHA, "trade replay")
    hours = []
    for hour in STARTS:
        start = hour.value // 1000
        i, j = t.searchsorted([start, start + HOUR_US])
        prior = bars.at[hour - MINUTE, "close"]
        require(i < j and (i == 0 or prior == p[i - 1]), "hour boundary price")
        rows = {}
        for step, col in zip(STEPS, ("rv", "rv5"), strict=True):
            ordinary = hourly.at[hour + HOUR, col]
            rows[str(step)] = measure(t[i:j] - start, p[i:j], prior, step, ordinary, curve=hour == EVENT)
        hours.append({"utc": hour.isoformat(), "trades": int(j - i), "steps": rows})
    return hours


def components(hourly: pd.DataFrame, measurement: dict):
    """Only four log features and six training outcomes are eligible for a change.

    Computing rolling means on a modified full array can leave tiny differences after
    the changed input expires. Assign only the mathematically affected positions.
    """
    x, y = design(hourly), targets(hourly, case.H)
    train = case.training(hourly.index, case.FIT)
    hit = case.overlaps(train, EVENT)
    require(len(train) == 4320 and len(hit) == 6, "mature training sample")
    designs, labels = {None: x}, {None: y}
    for key in ("mean", "p5", "p50", "p95"):
        current = hourly.copy()
        current.at[END, "rv"] = measurement[key]
        alternative = design(current)
        features, signal = x.copy(), y.copy()
        for column in LOGS:
            width = int(column.split("_")[1])
            times = pd.date_range(END, periods=width, freq="h")
            features.loc[times, column] = alternative.loc[times, column]
        signal.loc[hit] = targets(current, case.H).loc[hit]
        designs[key], labels[key] = features, signal
    return train, designs, labels


def refit(hourly: pd.DataFrame, measurement: dict) -> dict:
    from scripts.audit_intraday import profile_fit

    train, designs, labels = components(hourly, measurement)
    actual = labels[None].loc[EMIT].to_numpy()
    require(np.isfinite(actual).all() and (actual > 0).all(), "evaluation sample")
    results = {}
    for arm, (target_key, feature_key) in ARMS.items():
        x, y = designs[feature_key], labels[target_key]
        fits, _ = solve(x.loc[train, list(CONTROLS)].to_numpy(), y.loc[train].to_numpy())
        rows = {}
        for name in MODELS:
            if name == "reversal":
                pred, cert = case.estimate(x[list(FEATURES[name])], y, train, EMIT, profile_fit)
                slope = cert["slope_168"]
            else:
                columns = HAR if name == "har" else CONTROLS
                fit = fits[name]
                j = columns.index("log_168")
                slope = float(fit.slopes[j] / fit.scale[j])
                pred = fit.variance(x.loc[EMIT, list(columns)].to_numpy())
            loss = scores(actual, pred)
            rows[name] = {
                "slope_168": slope,
                "loss": float(loss.mean()),
                "first": float(loss[EXPOSED].mean()),
                "last": float(loss[~EXPOSED].mean()),
            }
        results[arm] = rows
    return results


def replay(cache: Path, trades: Path) -> dict:
    pins = checked_pins(case.REPLICATION / "minutes.json")
    bars = load(COHORTS["assets"], case.SYMBOL, cache, pins)
    hourly = clock(bars)
    hours = measurements(trades, bars, hourly)
    one = hours[EVENT.hour]["steps"]["60"]
    match(hours[EVENT.hour]["utc"], EVENT.isoformat())
    return {
        "post_hoc": True,
        "inputs": sources(),
        "hours": hours,
        "refits": refit(hourly, one),
    }
