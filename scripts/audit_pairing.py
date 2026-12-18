"""Independently reproduce the seven weekly loss sums from raw minute ZIPs.

Uses the separate raw reader and profiled-intercept equations. No application
imports, fit logs, saved forecasts or use of the production feature builder.
The primary audit separately reconstructs the common evaluation dates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import audit_intraday as audit

HOUR = pd.Timedelta(hours=1)
MODELS = ("controls", "reversal", "product", "split")
COLUMNS = [*MODELS, "substituted", "neutral", "inserted"]
KEY = ["period", "horizon", "asset", "refit"]


def designs(x):
    """The raw audit ends in W, P, U, rotated, R. Scale pressure by the total shock weight."""
    w, p, u, _, r = x[:, 13:].T
    marginal = np.divide(p, w, out=np.zeros_like(p), where=w > 0) * u
    covariance = r - marginal
    controls = x[:, :16]
    return (
        controls,
        np.column_stack((controls, r)),
        np.column_stack((controls, marginal)),
        np.column_stack((controls, marginal, covariance)),
    )


def scored_starts():
    frame = pd.read_csv(audit.EVIDENCE / "daily.csv.gz", float_precision="round_trip")
    panels = audit.calendars(frame)
    parts = []
    for name, (left, right) in audit.PERIODS.items():
        hours = pd.date_range(left, right, tz="UTC", freq="h", inclusive="left")
        keep = np.isfinite(panels[name][:, 0, 0]).repeat(24)
        origins = hours[keep] - HOUR
        parts.append(pd.DataFrame({"period": name, "origin": origins}))
    return pd.concat(parts, ignore_index=True)


def refit(times, rv, x, h, grid, errors):
    matrices = designs(x)
    y = audit.future(rv, h)
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
    end = times + (h + 1) * HOUR
    selected = times.get_indexer(grid.origin)
    audit.require((selected >= 0).all() and valid[selected].all(), "audit eligibility")
    result = grid.copy()
    # Weekly refits are on Sundays. Round the information cutoff down, not the target.
    result["refit"] = grid.origin.dt.normalize() - pd.to_timedelta(
        (grid.origin.dt.dayofweek + 1) % 7, unit="D"
    )
    values = np.zeros((len(grid), len(COLUMNS) + 2))
    for f, rows in result.groupby("refit").indices.items():
        train = np.flatnonzero(valid & (end > f - pd.Timedelta(days=180)) & (end <= f))
        audit.require(2880 <= len(train) <= 4320 and times[train[-1]] < f, "audit training interval")
        emit = selected[rows]
        parameters = [audit.profile_fit(matrix[train], y[train], errors) for matrix in matrices]
        eta = [a + matrix[emit] @ b for matrix, (a, b) in zip(matrices, parameters, strict=True)]
        joint = matrices[1][:, -1]
        product = matrices[2][:, -1]
        sensitivity = parameters[1][1][-1]
        effect = sensitivity * (joint[emit] - joint[train].mean())
        eta.extend([eta[1] + sensitivity * (product[emit] - joint[emit]), eta[1] - effect, eta[0] + effect])
        delta = np.log(y[emit, None]) - np.column_stack(eta)
        values[rows, : len(COLUMNS)] = np.expm1(delta) - delta
        for j, position in enumerate((1, 3)):
            scale = matrices[position][train, -1].std()
            values[rows, len(COLUMNS) + j] = parameters[position][1][-1] * (scale if scale >= 1e-12 else 1)
    result[[*COLUMNS, "slope", "split_slope"]] = values
    return result


def audit_raw(cache, expected):
    from threadpoolctl import threadpool_limits

    audit.checked_bytes(audit.STUDY / "design.json", audit.DESIGN)
    manifest = json.loads(audit.checked_bytes(audit.STUDY / "minutes.json", audit.MINUTES))
    quality = json.loads((audit.EVIDENCE / "summary.json").read_bytes())["data"]
    grid = scored_starts()
    errors = audit.Comparisons()
    pieces = []
    with threadpool_limits(limits=1):
        for symbol in audit.SYMBOLS:
            times, rv, _, x = audit.raw_hours(cache, manifest, symbol, quality[symbol], errors)
            for h in audit.HORIZONS:
                rows = refit(times, rv, x, h, grid, errors)
                pieces.append(rows.assign(asset=symbol, horizon=h))
            print(symbol, "two horizons checked", flush=True)
    grouped = pd.concat(pieces, ignore_index=True).groupby(KEY)
    reference = expected.set_index(KEY).sort_index()
    audit.require(grouped.size().equals(reference.n), "weekly membership")
    slopes = grouped[["slope", "split_slope"]].first()
    audit.require(np.array_equal(np.sign(slopes.slope), np.sign(reference.slope)), "slope direction")
    errors.check("standardised slopes", slopes, reference[slopes.columns], "refits", atol=1e-7, rtol=1e-7)
    actual = grouped[COLUMNS].mean()
    errors.check(
        "weekly mean QLIKE",
        actual,
        reference[COLUMNS].div(reference.n, axis=0),
        "losses",
        atol=1e-8,
        rtol=1e-7,
    )
    return errors.metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    packet = pd.read_csv(
        audit.STUDY / "pairing/by-fit.csv.gz", parse_dates=["refit"], float_precision="round_trip"
    )
    print(json.dumps(audit_raw(args.cache, packet), indent=2))
