"""Six-hour point forecasts for one market on the fixed universe-study calendar."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.variance import VarianceFit

from . import PLAN
from .constraint_model import HORIZON, WEEK, residual, solve
from .features import COLUMNS, FEATURES, HOUR, MINUTE, clock, design, targets
from .verify import require
from .walk import ANCHOR, LAG, last_refit, scores

METHODS = ("har", "controls", "reversal", "rotated", "restricted")
START = pd.Timestamp(PLAN["first"], tz="UTC")
END = pd.Timestamp(PLAN["last_exclusive"], tz="UTC")
DATES = pd.date_range(ANCHOR, END, inclusive="left", freq="D", name="date")
HOURS = pd.date_range(START + HOUR, END, freq="h", name="cutoff")
CUTOFFS = pd.date_range(ANCHOR, END, inclusive="left", freq="h", name="cutoff") - LAG * HOUR
REFITS = pd.date_range(last_refit(CUTOFFS[0]), CUTOFFS[-1], freq=WEEK)


def _history(bars: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Reduce only the supplied span. Restore the full hourly grid before any rolling operation."""
    minutes = bars.index
    present = np.zeros((END - START) // MINUTE, dtype=bool)
    if len(minutes):
        require(
            isinstance(minutes, pd.DatetimeIndex)
            and str(minutes.tz) == "UTC"
            and START <= minutes[0] <= minutes[-1] < END,
            "universe minute bounds",
        )
        table = clock(bars, start=minutes[0].floor("h"), end=(minutes[-1] + MINUTE).ceil("h"))
        present[(minutes - START) // MINUTE] = True
        table = table.reindex(HOURS)
        zero = int(table.zero.sum())
    else:
        table = pd.DataFrame(np.nan, index=HOURS, columns=COLUMNS)
        zero = 0
    # Require 60 minutes and the preceding close. A numerical failure cannot count as a missing hour.
    by_hour = present.reshape(-1, 60)
    complete = by_hour.all(axis=1)
    complete[0] = False
    complete[1:] &= by_hour[:-1, -1]
    require(np.array_equal(complete, np.isfinite(table.rv)), "universe hourly variance")
    short = bars.attrs.get("quarantined", 0)
    require(
        type(short) is int and 0 <= short <= len(present) - len(minutes) and not bars.attrs.get("reversed"),
        "universe quarantined count",
    )
    return table, {
        "minutes": len(minutes),
        "zero_trades": zero,
        "quarantined": short,
        "first_minute": minutes[0].isoformat() if len(minutes) else None,
        "last_minute": minutes[-1].isoformat() if len(minutes) else None,
        "endpoint": bool(present[-1]),
        # Transition offsets give half-open runs including any leading and trailing gaps.
        "gaps": np.flatnonzero(np.diff(present, prepend=True, append=True)).reshape(-1, 2).tolist(),
    }


def _forecast(table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fit on mature labels and emit even when the future outcome will be missing."""
    require(table.index.equals(HOURS), "universe hourly calendar")
    x = design(table)
    y = targets(table, HORIZON).to_numpy()
    values = x.to_numpy()
    require(not np.isinf(values).any() and not np.isinf(y).any(), "universe design or target")
    inputs = {k: np.ascontiguousarray(x[list(FEATURES[k])]) for k in METHODS if k != "restricted"}
    inputs["restricted"] = inputs["controls"]
    valid = np.isfinite(values).all(axis=1)
    observed = valid & np.isfinite(y)
    maturity = HOURS + (LAG + HORIZON) * HOUR
    point = np.full((len(HOURS), len(METHODS)), np.nan)
    fitted = np.zeros(len(HOURS), dtype=bool)
    counts, certificates = [], []
    for refit in REFITS:
        # Label ends in (refit - 4320 hours, refit]. Gaps never lengthen this window.
        left, right = maturity.searchsorted([refit - PLAN["training_hours"] * HOUR, refit], side="right")
        train = left + np.flatnonzero(observed[left:right])
        counts.append(len(train))
        if len(train) < PLAN["min_train"]:
            continue
        models, cert = solve(inputs["controls"][train], y[train])
        certificates.append(cert)
        for key in ("reversal", "rotated"):
            models[key] = VarianceFit.train(inputs[key][train], y[train], PLAN["alpha"])
        block = (HOURS >= max(refit, CUTOFFS[0])) & (HOURS < refit + WEEK) & (HOURS <= CUTOFFS[-1])
        fitted[block] = True
        emit = block & valid
        for i, key in enumerate(METHODS):
            point[emit, i] = models[key].variance(inputs[key][emit])

    issued = point[fitted & valid]
    require(np.isfinite(issued).all() and (issued > 0).all(), "universe point forecasts")
    frame = pd.DataFrame(point, index=HOURS, columns=METHODS)
    frame["features"], frame["fit"], frame["y"] = valid, fitted, y
    return frame.loc[CUTOFFS], {
        "scheduled": len(REFITS),
        "fitted": len(certificates),
        "unavailable": len(REFITS) - len(certificates),
        "train_counts": counts,
        "boundary_fits": sum(c["controls"] < 0 for c in certificates),
        "max_kkt": max(map(residual, certificates), default=None),
        "max_profile_error": max((c["profile_error"] for c in certificates), default=None),
    }


def _daily(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Assign the first applicable exclusion to a date across all 24 target starts."""
    require(frame.index.equals(CUTOFFS), "universe forecast calendar")
    included = np.ones(len(DATES), dtype=bool)
    excluded = {}
    for reason, available in (
        ("boundary", CUTOFFS + (LAG + HORIZON) * HOUR <= END),
        ("features", frame.features.to_numpy()),
        ("fit", frame.fit.to_numpy()),
        ("target", np.isfinite(frame.y.to_numpy())),
    ):
        full = available.reshape(-1, 24).all(axis=1)
        excluded[reason] = int((included & ~full).sum())
        included &= full

    rows = frame.loc[np.repeat(included, 24)]
    loss = scores(rows.y.to_numpy()[:, None], rows[list(METHODS)].to_numpy())
    means = loss.reshape(-1, 24, len(METHODS)).mean(axis=1)
    require(np.isfinite(means).all() and (means >= 0).all(), "universe daily QLIKE")
    day = pd.DataFrame(np.nan, index=DATES, columns=METHODS)
    day.insert(0, "included", included.astype(int))
    day.loc[included, list(METHODS)] = means
    return day, {"included": int(included.sum()), "excluded": excluded}


def evaluate(bars: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score one validated minute history. Endpoint status never enters forecasts or date selection."""
    table, coverage = _history(bars)
    frame, training = _forecast(table)
    daily, counts = _daily(frame)
    return daily, coverage | training | counts
