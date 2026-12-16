"""Compare a freshly built C++17 engine to NumPy and pandas on the pinned intraday panel.

No live requests. The timed region starts with contiguous input arrays and
includes output allocation, four task submissions and collection of results.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.intraday import ASSETS, PLAN, ROOT, STUDY, digest
from src.intraday.features import minute_inputs, reduce_numpy
from src.intraday.native import BUILD_FLAGS, Engine, compile_engine
from src.intraday.walk import ANCHOR, LAG, quantile_grid, warmup

EVIDENCE = STUDY / "evidence" / "native.json"
DEFAULT = ROOT / "artifacts" / "native" / "measurements.json"
WORKERS = (1, 2, 4)
WINDOW = PLAN["calibration_hours"]
MINIMUM = PLAN["min_calibration"]
CHUNK = 24
CODE = (
    "native/engine.h",
    "native/engine.cpp",
    "src/intraday/native.py",
    "src/intraday/sources.py",
    "src/models/variance.py",
    "src/intraday/features.py",
    "src/intraday/walk.py",
    "research/intraday/design.json",
    "research/intraday/minutes.json",
    "scripts/benchmark_native.py",
)


def _inputs(cache):
    from src.intraday.features import clock
    from src.intraday.sources import load_bars
    from src.intraday.walk import predict

    minutes, ratios = [], []
    for asset in ASSETS:
        bars = load_bars(asset, cache)
        _, x = minute_inputs(bars)
        p, _ = predict(clock(bars), 1, warmup(ANCHOR))
        r = (p.y / p.reversal).shift(1 + LAG).to_numpy()
        minutes.append(x)
        ratios.append(np.ascontiguousarray(r))
        print(f"{asset}  {len(x) - 1:,} minute slots  {len(r):,} mature-ratio slots", flush=True)
    return minutes, ratios


def _positive(values):
    if not values or any(type(x) is not int or x <= 0 for x in values):
        raise ValueError("expected positive nanosecond measurements")


def latency(values: list[int]) -> dict:
    _positive(values)
    p50, p95, p99 = np.percentile(values, [50, 95, 99]) / 1_000
    return {
        "samples": len(values),
        "p50": round(float(p50), 3),
        "p95": round(float(p95), 3),
        "p99": round(float(p99), 3),
    }


def summary_rows(raw: dict, rows: int, repeats: int) -> list[dict]:
    timings = []
    if set(raw) != set(WORKERS):
        raise ValueError("unexpected worker counts")
    for w in WORKERS:
        data = raw[w]
        if set(data) != {"native", "reference"}:
            raise ValueError("need both implementations")
        for samples in data.values():
            _positive(samples)
            if len(samples) != repeats:
                raise ValueError("missing timing run")
        ref = statistics.median(data["reference"])
        new = statistics.median(data["native"])
        base = statistics.median(raw[1]["native"])
        timings.append(
            {
                "workers": w,
                "reference_ms": ref / 1e6,
                "native_ms": new / 1e6,
                "native_per_second": round(rows * 1e9 / new, 3),
                "speedup": round(ref / new, 5),
                "parallel_speedup": round(base / new, 5),
            }
        )
    return timings


def _schedule(repeats: int):
    # A mirrored Latin square. Within each 12-trial group all six jobs
    # occupy each position twice, once with the order reversed.
    jobs = [(w, name) for w in WORKERS for name in ("reference", "native")]
    for rep in range(repeats):
        i = rep % len(jobs)
        row = jobs[i:] + jobs[:i]
        yield row if rep // len(jobs) % 2 == 0 else row[::-1]


def _check_same(ref, new):
    np.testing.assert_allclose(ref, new, rtol=2e-12, atol=1e-13, equal_nan=True)
    good = np.isfinite(ref)
    return float(np.max(np.abs(new[good] - ref[good]) / (1 + np.abs(ref[good])), initial=0))


def _stream(engine, kind, inputs, expected):
    times = []
    memory = []
    for x, want in zip(inputs, expected, strict=True):
        with ExitStack() as stack:
            if kind == "quantiles":
                state = stack.enter_context(engine.stream(WINDOW, MINIMUM))
                _check_same(want[:WINDOW], state.update(x[:WINDOW]))
                start, step, width = WINDOW, 1, 0
                operation = state.update
            else:
                start, step, width = 0, 60, 1
                operation = engine.reduce
            for i in range(start, len(want), CHUNK):
                chunk = x[i * step : (i + CHUNK) * step + width]
                t = perf_counter_ns()
                actual = operation(chunk)
                elapsed = perf_counter_ns() - t
                if len(actual) == CHUNK:
                    times.append(elapsed)
                _check_same(want[i : i + CHUNK], actual)
            if kind == "quantiles":
                memory.append(state.memory())
    result = {"latency_us": latency(times), "chunk_ns": times}
    if memory:
        result["memory"] = max(memory, key=lambda m: m["peak_bytes"])
        result["by_stream_bytes"] = memory
    return result


def measure(kind, inputs, engine, repeats):
    if kind == "features":
        native, reference = engine.reduce, reduce_numpy
        rows = sum(len(x) - 1 for x in inputs)
    else:
        native = partial(engine.quantile_grid, window=WINDOW, minimum=MINIMUM)
        reference = partial(quantile_grid, window=WINDOW, minimum=MINIMUM)
        rows = sum(len(x) for x in inputs)
    expected = [reference(x) for x in inputs]
    largest = 0.0
    raw = {w: {"reference": [], "native": []} for w in WORKERS}
    with ExitStack() as stack:
        pools = {w: stack.enter_context(ThreadPoolExecutor(w)) for w in WORKERS}
        ops = {"reference": reference, "native": native}
        for w in WORKERS:
            for op in ops.values():
                for ref, out in zip(expected, pools[w].map(op, inputs), strict=True):
                    largest = max(largest, _check_same(ref, out))
        for order in _schedule(repeats):
            for w, name in order:
                pool, func = pools[w], ops[name]
                t = perf_counter_ns()
                outputs = list(pool.map(func, inputs))
                elapsed = perf_counter_ns() - t
                raw[w][name].append(elapsed)
                # Confirm each measured run against its own warmed output.
                if len(outputs) != len(expected):
                    raise ValueError("lost output")
                for ref, out in zip(expected, outputs, strict=True):
                    largest = max(largest, _check_same(ref, out))
                del outputs, out
    return {
        "rows": rows,
        "max_scaled_error": largest,
        "timings": summary_rows(raw, rows, repeats),
        "wall_ns": {str(w): raw[w] for w in WORKERS},
        **_stream(engine, kind, inputs, expected),
    }


def _digests():
    return {name: digest(ROOT / name) for name in CODE}


def _cpu():
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":")[-1].strip()
    return platform.machine()


def benchmark(cache: Path, repeats: int) -> dict:
    import resource

    from threadpoolctl import threadpool_limits

    if repeats < 12 or repeats % 12:
        raise ValueError("choose a positive multiple of twelve repeats")
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        lib = compile_engine(Path(tmp) / "engine.so")
        engine = Engine(lib)
        minutes, ratios = _inputs(cache)
        result = {
            "repeats": repeats,
            "code_sha256": _digests(),
            "chunk_hours": CHUNK,
            "host": {
                "os": platform.system(),
                "architecture": platform.machine(),
                "cpu": _cpu(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "compiler": subprocess.check_output(
                    [os.environ.get("CXX", "c++"), "--version"], text=True
                ).splitlines()[0],
                "flags": list(BUILD_FLAGS),
            },
        }
        for name, x in (("features", minutes), ("quantiles", ratios)):
            print("Measuring", name, flush=True)
            result[name] = measure(name, x, engine, repeats)
        result["process_peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        return result


def verify(report: dict) -> None:
    """Check the public record without a compiler or price data."""
    if report["code_sha256"] != _digests():
        raise ValueError("source files changed since benchmark")
    if report["repeats"] < 12 or report["repeats"] % 12 or report["chunk_hours"] != CHUNK:
        raise ValueError("benchmark schedule changed")
    end = pd.Timestamp(PLAN["last_exclusive"], tz="UTC")
    first = pd.Timestamp(PLAN["first"], tz="UTC")
    hours = (end - first) // pd.Timedelta(hours=1)
    forecasts = (end - warmup(ANCHOR)) // pd.Timedelta(hours=1) + 1
    for name, n, chunks in (
        ("features", hours * 60, hours // CHUNK),
        ("quantiles", forecasts, (forecasts - WINDOW) // CHUNK),
    ):
        m = report[name]
        if m["rows"] != n * len(ASSETS) or not 0 <= m["max_scaled_error"] <= 2e-12:
            raise ValueError("invalid numerical comparison")
        raw = {int(w): samples for w, samples in m["wall_ns"].items()}
        if m["timings"] != summary_rows(raw, m["rows"], report["repeats"]):
            raise ValueError("timing summaries differ from trials")
        if len(m["chunk_ns"]) != chunks * len(ASSETS) or latency(m["chunk_ns"]) != m["latency_us"]:
            raise ValueError("chunk measurements disagree")
    distributions = report["quantiles"]
    memory = distributions["by_stream_bytes"]
    if (
        len(memory) != len(ASSETS)
        or any(
            not 0 < stream["live_bytes"] <= stream["peak_bytes"] or stream["allocation_calls"] <= 0
            for stream in memory
        )
        or max(memory, key=lambda m: m["peak_bytes"]) != distributions["memory"]
    ):
        raise ValueError("invalid stream memory profile")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data_cache" / "intraday")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--verify", nargs="?", type=Path, const=EVIDENCE)
    args = parser.parse_args(argv)
    if args.verify:
        report = json.loads(args.verify.read_bytes())
        verify(report)
        print("Public kernel timings, sample sizes, allocator counts and input hashes agree.")
    else:
        if args.out.exists():
            raise FileExistsError(args.out)
        report = benchmark(args.cache, args.repeats)
        verify(report)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(report, out, sort_keys=True, allow_nan=False, separators=(",", ":"))
            out.write("\n")
    for name in ("features", "quantiles"):
        print(name, report[name]["rows"], "input slots")
        for row in report[name]["timings"]:
            print(
                "{workers} worker(s)  reference {reference_ms:.3f} ms  C++ {native_ms:.3f} ms  {speedup:.2f}x".format(
                    **row
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
