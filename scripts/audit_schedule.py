"""Independently check the six-start design from monthly ZIPs and joint sampling probabilities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import audit_intraday as refit
from scripts import observation_schedule as report


def direct(days):
    """Rows are all 24 UTC starts or all NaN. A missing date keeps its slot in the permutation."""
    used = np.isfinite(days).all(axis=1)
    refit.require(used.any() and np.isnan(days[~used]).all(), "partial date")
    population = days.copy()
    population[~used] = 0
    n = used.sum()
    design = np.zeros((24, 24))
    for s in range(24):
        for hour in (6, 7, 12, 13, 18, 19):
            design[s, (hour + s) % 24] = 1 / 6
    shifts = population @ design.T
    e = shifts - population.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(e.mean(axis=1), 0, atol=1e-13)
    # The first date may get any shift. The second gets any other shift of the same parity.
    pair = np.zeros((24, 24))
    for i in range(24):
        for j in range(24):
            if i != j and (i - j) % 2 == 0:
                pair[i, j] = 1 / (24 * 11)
    daily = (e**2).mean(axis=1).sum()
    balanced = daily
    for start in range(0, len(days), 12):
        block = e[start : start + 12]
        balanced += 2 * np.triu(block @ pair @ block.T, 1).sum()
    refit.require(balanced >= -1e-12, "negative second moment")
    return {
        "means": shifts.sum(axis=0) / n,
        "fixed": np.sqrt(np.mean(e.sum(axis=0) ** 2)) / n,
        "independent": np.sqrt(daily) / n,
        "balanced": np.sqrt(max(0, balanced)) / n,
    }


def from_archives(cache):
    """Use the profiled solver and its own eligibility rules. Do not read any private forecasts."""
    study = refit.STUDY
    refit.checked_bytes(study / "design.json", refit.DESIGN)
    manifest = json.loads(refit.checked_bytes(study / "minutes.json", refit.MINUTES))
    summary = json.loads((refit.EVIDENCE / "summary.json").read_bytes())
    daily = refit.calendars(pd.read_csv(refit.EVIDENCE / "daily.csv.gz", float_precision="round_trip"))
    errors = refit.Comparisons()
    frames = {}
    for asset in refit.SYMBOLS:
        cutoff, rv, rv5, x = refit.raw_hours(cache, manifest, asset, summary["data"][asset], errors)
        for h in refit.HORIZONS:
            key = f"{asset}-{h}"
            frames[asset, h], _ = refit.reconstruct(None, key, h, cutoff, x, rv, rv5, errors)

    for period, (left, right) in refit.PERIODS.items():
        times = pd.date_range(left, right, inclusive="left", freq="h", tz="UTC")
        used = np.ones(len(times) // 24, bool)
        for (_, h), frame in frames.items():
            complete = np.isfinite(frame.loc[times].drop(columns="state")).all(axis=1).to_numpy()
            end = times + pd.Timedelta(hours=h)
            used &= (complete & (end <= pd.Timestamp(right, tz="UTC"))).reshape(-1, 24).all(axis=1)
        for i, h in enumerate(refit.HORIZONS):
            expected = daily[period][:, i]
            np.testing.assert_array_equal(used, np.isfinite(expected).all(axis=1))
            paths = [refit.loss_frame(frames[a, h].loc[times], "y") for a in refit.SYMBOLS]
            losses = np.mean(paths, axis=0).reshape(len(used), 24, len(refit.MODELS))
            losses[~used] = np.nan
            np.testing.assert_allclose(losses.mean(axis=1), expected, atol=1e-8, rtol=1e-9, equal_nan=True)
            gap = losses[:, :, refit.MODELS.index("controls")] - losses[:, :, refit.MODELS.index("reversal")]
            yield period, str(h), direct(gap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="directory with 236 original ZIPs")
    args = parser.parse_args()
    public = report.read()
    for period, h, observed in from_archives(args.cache):
        expected = report.results(public["periods"][period][h])
        for key, values in observed.items():
            np.testing.assert_allclose(values, expected[key], atol=1e-9, rtol=0)
        a = np.max(abs(observed["means"] - expected["means"]))
        b = max(abs(observed[k] - expected[k]) for k in ("fixed", "independent", "balanced"))
        print(f"{period} {h}h  Maximum absolute difference in 24 means {a:.3g}, 3 RMS errors {b:.3g}")


if __name__ == "__main__":
    main()
