"""Reconstruct the observation schedule experiment. Historical losses only. No pilot I/O."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.interval_audit import STUDY, sources
from scripts.point_loss import cutoffs

HOURS = [6, 7, 12, 13, 18, 19]
K = 12
PLAN = "abae4bcd4cbd3b5af1847db20f229ca8251e016c32dfd27b2c4555fa297e6d6f"
FILE = STUDY / "schedule.json"
DIGEST = "27be159c8cb0c3cfd481635369b9437cbf078b8c83b454028f4cbf57968aec52"


def require(ok, label):
    if not ok:
        raise ValueError("observation schedule: " + label)


def rotations():
    return (np.asarray(HOURS)[None, :] + np.arange(24)[:, None]) % 24


def difference(y, controls, reversal):
    """QLIKE of Controls minus QLIKE of Reversal. Common terms cancel within each case."""
    require(y.shape == controls.shape == reversal.shape, "unaligned forecasts")
    require(all(np.isfinite(v).all() and (v > 0).all() for v in (y, controls, reversal)), "bad variance")
    return y / controls - y / reversal + np.log(controls / reversal)


def summarise(hourly, included):
    """Compress 24 error paths into sums, sums of squares and sums of squared block totals."""
    require(included.ndim == 1 and included.dtype.kind == "b" and included.any(), "calendar mask")
    n = int(included.sum())
    require(hourly.shape == (n, 24) and np.isfinite(hourly).all(), "incomplete date")
    daily = hourly.mean(axis=1)
    error = hourly[:, rotations()].mean(axis=2) - daily[:, None]
    # Gaps consume positions in the calendar, including in a truncated final block.
    padded = np.zeros((len(included) + (-len(included)) % K, 24))
    padded[np.flatnonzero(included)] = error
    totals = padded.reshape(-1, K, 24).sum(axis=1)
    return {
        "days": n,
        "mean": float(daily.mean()),
        "sum": error.sum(axis=0).tolist(),
        "squares": (error**2).sum(axis=0).tolist(),
        "block_squares": (totals**2).sum(axis=0).tolist(),
    }


def results(row):
    """Exact randomisation errors on a fixed population. No Monte Carlo approximation."""
    days = row["days"]
    require(type(days) is int and days > 0 and np.isfinite(row["mean"]), "mean and count")
    s, q, b = (np.asarray(row[k]) for k in ("sum", "squares", "block_squares"))
    require(all(v.shape == (24,) and np.isfinite(v).all() for v in (s, q, b)), "moment shape")
    # Each parity covers each hour three times. Cauchy-Schwarz bounds both aggregations.
    require(np.allclose(s.reshape(K, 2).sum(axis=0), 0, atol=1e-11), "parity balance")
    require(np.all((q >= 0) & (b >= 0) & (s**2 <= days * q + 1e-11)), "sum of squares")
    require(np.all(b <= K * q + 1e-11), "block sum")
    # For a pair of distinct slots in one permutation the covariance is minus the
    # same-shift covariance / (K - 1). Expand the square of each block total.
    balanced = np.maximum(0, K * q - b) / (K - 1)
    return {
        "means": row["mean"] + s / days,
        "fixed": np.sqrt(np.mean(s**2)) / days,
        "independent": np.sqrt(q.mean()) / days,
        "balanced": np.sqrt(balanced.mean()) / days,
    }


def population():
    _, calendar = sources()
    full = pd.read_csv(STUDY / "evidence/daily.csv.gz", float_precision="round_trip")
    require(calendar.equals(full[calendar.columns]), "calendar")
    return full.groupby(["period", "horizon"])


def rebuild(panel):
    assets = json.loads((STUDY / "design.json").read_bytes())["assets"]
    periods = {}
    for (period, h), block in population():
        use = block.included.to_numpy()
        times = cutoffs(block.date[use])
        paths = []
        for asset in assets:
            frame = pd.read_parquet(panel / f"{asset}-{h}.parquet", columns=["y", "controls", "reversal"])
            require(frame.index.is_unique and frame.index.name == "cutoff", "cutoff index")
            rows = frame.loc[times]
            paths.append(difference(*(rows[k].to_numpy() for k in ("y", "controls", "reversal"))))
        hourly = np.mean(paths, axis=0).reshape(-1, 24)
        expected = (block.controls - block.reversal).to_numpy()[use]
        require(np.allclose(hourly.mean(axis=1), expected, atol=1e-9, rtol=1e-9), "archived daily losses")
        periods.setdefault(period, {})[str(h)] = summarise(hourly, use)
    return {"hours": HOURS, "periods": periods}


def read():
    require(hashlib.sha256((STUDY / "schedule-plan.md").read_bytes()).hexdigest() == PLAN, "design digest")
    raw = FILE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "moment digest")
    doc = json.loads(raw)
    require(doc["hours"] == HOURS and set(doc["periods"]) == {"primary", "transport"}, "sample")
    for (period, h), block in population():
        group = doc["periods"][period]
        require(set(group) == {"1", "6"}, "horizons")
        row = group[str(h)]
        actual = (block.controls - block.reversal)[block.included]
        require(len(actual) == row["days"] and abs(actual.mean() - row["mean"]) < 1e-12, "full day")
        results(row)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, help="rebuild from eight private forecast files")
    args = parser.parse_args()
    doc = read()
    rebuilt = rebuild(args.panel) if args.panel else None
    print("Full day, original six, range, positive shifts, RMS for fixed, independent and balanced shifts")
    for period, horizons in doc["periods"].items():
        for h, row in horizons.items():
            if rebuilt:
                observed = rebuilt["periods"][period][h]
                for key, v in row.items():
                    np.testing.assert_allclose(observed[key], v, atol=1e-10, rtol=1e-9)
            r = results(row)
            m = r["means"]
            print(
                f"{period} {h}h {row['mean']:+.9f} {m[0]:+.9f} [{m.min():+.9f}, {m.max():+.9f}] "
                f"{(m > 0).sum()}/24 {r['fixed']:.9f} {r['independent']:.9f} {r['balanced']:.9f}"
            )
    print("Replayed the private panel." if rebuilt else "Public moments only. Use --panel to replay.")


if __name__ == "__main__":
    main()
