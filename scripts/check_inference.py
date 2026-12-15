"""Cross-check saved scores using explicit date indices, separate from the project estimators.

Requires only NumPy and pandas. Optional --run checks both private calibration
ledgers with a streaming queue. Only --benchmark imports the production kernel.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import tracemalloc
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "research" / "industry"
FOLLOWUP = ROOT / "research" / "calibration"


def direct_means(x: np.ndarray, block: int, draws: int, seed: int) -> np.ndarray:
    """Gather every sampled observation explicitly. Limit allocation to 64 draws per batch."""
    rng = np.random.default_rng(seed)
    n, cols = x.shape
    out = np.empty((draws, cols))
    offsets = np.arange(block)
    for offset in range(0, draws, 64):
        batch = out[offset : offset + 64]
        starts = rng.integers(n, size=(len(batch), math.ceil(n / block)))
        index = ((starts[..., None] + offsets) % n).reshape(len(batch), -1)[:, :n]
        for col in range(cols):
            batch[:, col] = x[:, col][index].mean(axis=1)
    return out


def check_family(pairs: list[tuple[float, float]]) -> None:
    last = 0.0
    for i, (raw, adjusted) in enumerate(sorted(pairs)):
        last = min(1.0, max(last, raw * (len(pairs) - i)))
        np.testing.assert_allclose(adjusted, last, rtol=0, atol=1e-12)


def audit_scale_path(rows: pd.DataFrame, model: str, h: int, window: int, warmup: int) -> np.ndarray:
    """Return loss, absolute error and both variances by streaming raw observations one at a time."""
    actual = rows.actual.to_numpy()
    raw = rows[model].to_numpy()
    if not np.isfinite(raw).all() or (raw <= 0).any() or not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("invalid raw forecast or realised volatility")
    if h < 1 or window < 0 or not h + window - 1 <= warmup < len(rows):
        raise ValueError("insufficient history for a full calibration window")
    queue = deque(maxlen=window or 1)
    total = 0.0
    output = []
    for t in range(h, len(rows)):
        if len(queue) == queue.maxlen:
            total -= queue[0]
        queue.append(max(actual[t - h] ** 2, 1e-12) / max(raw[t - h] ** 2, 1e-12))
        total += queue[-1]
        if t < warmup:
            continue
        c = total / window if window else 1.0
        prediction = raw[t] * math.sqrt(c)
        ratio = max(actual[t] ** 2, 1e-12) / max(prediction**2, 1e-12)
        output.append(
            (ratio - 1 - math.log(ratio), 100 * abs(actual[t] - prediction), actual[t] ** 2, prediction**2)
        )
    return np.array(output)


def check_stream(run: Path, era: str, config: dict) -> None:
    folder = FOLLOWUP / "evidence" / era
    ledger = pd.read_parquet(run / era / "forecasts.parquet")
    daily = pd.read_csv(folder / "daily-loss.csv.gz")
    panels = json.loads((folder / "summary.json").read_bytes())["panels"]
    if set(ledger.horizon) != {panel["horizon"] for panel in panels} or ledger.industry.isna().any():
        raise ValueError("unexpected ledger keys")
    for p in panels:
        h = p["horizon"]
        saved = daily[daily.horizon == h]
        groups = ledger[ledger.horizon == h].groupby("industry")
        if set(groups.groups) != {item["name"] for item in p["industry"]}:
            raise ValueError("industry membership changed")
        paths = []
        warmup = config["warmup"]
        for _, frame in groups:
            rows = frame.sort_values("date")
            if (
                len(rows) != warmup + len(saved)
                or not rows.date.is_unique
                or rows.date.isna().any()
                or not np.array_equal(rows.label_date.iloc[:-h], rows.date.iloc[h:])
                or not np.array_equal(rows.date.dt.strftime("%Y-%m-%d").iloc[warmup:], saved.date)
                or not np.array_equal(rows.label_date.dt.strftime("%Y-%m-%d").iloc[warmup:], saved.label_date)
            ):
                raise ValueError("raw dates or maturities do not match the scored calendar")
            paths.append(rows)
        for name in config["models"]:
            for window in (0, *config["windows"]):
                key = f"{name}_{window}" if window else name
                audited = [audit_scale_path(rows, name, h, window, warmup) for rows in paths]
                by_date = np.mean(audited, axis=0)
                np.testing.assert_allclose(by_date[:, 0], saved[key], rtol=1e-5, atol=1e-6)
                loss, mae, actual, forecast = by_date.mean(axis=0)
                m = p["metrics"][key]
                np.testing.assert_allclose(
                    [loss, mae, actual / forecast],
                    [m["qlike"], m["mae_pp"], m["variance_ratio"]],
                    rtol=1e-5,
                    atol=1e-6,
                )
        print(f"Streaming check passed for {era}, {h} days, {len(saved):,} dates.")


def check_packet(folder: Path, target: str, comparators: list[str], plan: dict, family: str | None) -> int:
    daily = pd.read_csv(folder / "daily-loss.csv.gz", float_precision="round_trip")
    summary = json.loads((folder / "summary.json").read_bytes())
    expected_keys = {(w, h) for w in daily.weighting.unique() for h in plan["horizons"]}
    keys = [(p["weighting"], p["horizon"]) for p in summary["panels"]]
    if len(keys) != len(expected_keys) or set(keys) != expected_keys:
        raise ValueError("missing or duplicated study panel")
    adjusted = []
    checked = 0
    for p in summary["panels"]:
        frame = daily[(daily.horizon == p["horizon"]) & (daily.weighting == p["weighting"])]
        if len(frame) != p["dates"] or not frame.date.is_unique or not frame.date.is_monotonic_increasing:
            raise ValueError("incorrect number or order of scored dates")
        x = np.column_stack([frame[k] - frame[target] for k in comparators])
        if not np.isfinite(x).all():
            raise ValueError("non-finite loss differential")
        mean = x.mean(axis=0)
        for idx, width in enumerate([plan["primary"]["block"], *plan["sensitivity_blocks"]]):
            draws = direct_means(x, width, plan["bootstrap_draws"], plan["seed"])
            errors = draws - mean
            lo, hi = np.percentile(errors, [2.5, 97.5], axis=0)
            tail = np.sum(np.abs(errors) >= np.abs(mean), axis=0)
            for j, key in enumerate(comparators):
                cell = p["contrasts"][key]
                test = cell["tests"][idx]
                probability = (1 + tail[j]) / (len(draws) + 1)
                np.testing.assert_allclose(
                    [width, mean[j], mean[j] - hi[j], mean[j] - lo[j], probability, draws[:, j].std(ddof=1)],
                    [test[k] for k in ("block", "delta", "lo", "hi", "p", "se")],
                    rtol=1e-10,
                    atol=1e-12,
                )
                if idx == 0 and p["weighting"] == family:
                    adjusted.append((probability, cell["adjusted_p"]))
                elif idx == 0 and cell["adjusted_p"] is not None:
                    raise ValueError("an exploratory cell was included in the testing family")
                checked += 1
    expected = 0 if family is None else len(comparators) * len(plan["horizons"])
    if len(adjusted) != expected:
        raise ValueError("wrong number of planned tests")
    check_family(adjusted)
    return checked


def benchmark(plan: dict, repeats: int) -> None:
    """Alternate execution order after warm-up. Trace allocations in a separate untimed pass."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.evaluation.paired import circular_means

    data = pd.read_csv(PRIMARY / "evidence" / "daily-loss.csv.gz", float_precision="round_trip")
    rows = data[(data.horizon == 20) & (data.weighting == "value")]
    x = np.column_stack([rows.own - rows.peers, rows.gjr - rows.peers])
    args = (x, plan["primary"]["block"], plan["bootstrap_draws"], plan["seed"])
    functions = (direct_means, circular_means)
    timings = {f: [] for f in functions}
    direct, fast = (f(*args) for f in functions)
    np.testing.assert_allclose(direct, fast, atol=1e-12, rtol=1e-10)
    print(
        f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__}"
    )
    print(f"{len(x):,} dates x 2 columns, block {args[1]}, {args[2]:,} draws, {repeats} timed repetitions.")
    print(f"Maximum absolute error {np.max(np.abs(direct - fast)):.3g}.")
    for i in range(repeats):
        for f in functions[:: 1 if i % 2 == 0 else -1]:
            start = time.perf_counter_ns()
            f(*args)
            timings[f].append((time.perf_counter_ns() - start) * 1e-6)
    for f in functions:
        tracemalloc.start()
        f(*args)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        q1, med, q3 = np.quantile(timings[f], [0.25, 0.5, 0.75])
        print(
            f"{f.__name__} median {med:.2f} ms (IQR {q1:.2f}–{q3:.2f}), peak traced {peak / 2**20:.2f} MiB."
        )
    print(f"Median time ratio {np.median(timings[direct_means]) / np.median(timings[circular_means]):.2f}x.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="local delayed-scale run with both private ledgers")
    parser.add_argument("--benchmark", type=int, metavar="REPEATS", help="also time the two kernels")
    args = parser.parse_args()
    protocol = json.loads((PRIMARY / "protocol.json").read_bytes())
    plan = json.loads((FOLLOWUP / "design.json").read_bytes())
    primary = protocol["primary"]
    count = check_packet(
        PRIMARY / "evidence", primary["model"], primary["comparators"], protocol, primary["weighting"]
    )
    for era in plan["eras"]:
        name = era["name"]
        count += check_packet(
            FOLLOWUP / "evidence" / name,
            f"har_ridge_{plan['windows'][0]}",
            ["har_ridge"],
            protocol,
            plan["weighting"] if name == "earlier" else None,
        )
        if args.run:
            check_stream(args.run, name, plan)
    print(f"Explicit resampling matched {count} comparisons across all block lengths and both Holm families.")
    if args.benchmark is not None:
        if args.benchmark < 1:
            parser.error("REPEATS must be positive")
        benchmark(protocol, args.benchmark)


if __name__ == "__main__":
    main()
