"""Time a complete checked historical study, including process startup and disk I/O.

Use fresh interpreters and separate scratch outputs. Nothing is downloaded. Each
successful run must match the same public evidence before its time is accepted.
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
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark_native import CODE, _cpu
from src.intraday import ROOT, STUDY, digest, encode
from src.intraday.native import BUILD_FLAGS, compile_engine
from src.intraday.study import private

RECORD = STUDY / "study-timing.json"
ORDER = (("numpy", "native"), ("native", "numpy")) * 4
LIMITS = dict.fromkeys(
    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1"
)


def sources():
    paths = (
        *CODE,
        "scripts/benchmark_study.py",
        "scripts/run_intraday.py",
        "src/evaluation/paired.py",
        "research/intraday/evidence/SHA256SUMS",
        *(
            f"src/intraday/{m}.py"
            for m in (
                "__init__",
                "diagnostics",
                "economics",
                "economics_audit",
                "evaluate",
                "study",
                "tape",
                "tape_feed",
                "verify",
            )
        ),
    )
    return {path: digest(ROOT / path) for path in paths}


def summarize(pairs):
    if len(pairs) != len(ORDER):
        raise ValueError("incomplete paired benchmark")
    for pair, expected in zip(pairs, ORDER, strict=True):
        if set(pair) != {"order", "numpy", "native"} or pair["order"] != list(expected):
            raise ValueError("unexpected benchmark order or fields")
        if any(type(pair[key]) is not int or pair[key] <= 0 for key in expected):
            raise ValueError("elapsed time must be positive integer nanoseconds")
    a, b = (statistics.median(pair[key] for pair in pairs) for key in ORDER[0])
    savings = [pair["numpy"] - pair["native"] for pair in pairs]
    return {
        "reference_seconds": round(a / 1e9, 4),
        "native_seconds": round(b / 1e9, 4),
        "speedup": round(a / b, 5),
        "percent_less_time": round(100 * (a - b) / a, 4),
        "median_paired_saving_seconds": round(statistics.median(savings) / 1e9, 4),
        "native_faster_pairs": sum(dt > 0 for dt in savings),
    }


def trial(backend: str, lib: Path, cache: Path) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        command = [
            sys.executable,
            "-I",
            str(ROOT / "scripts/run_intraday.py"),
            "run",
            "--check",
            "--cache",
            str(cache),
            "--out",
            tmp,
        ]
        if backend == "native":
            command.extend(("--native", str(lib)))
        env = {**os.environ, **LIMITS}
        start = perf_counter_ns()
        result = subprocess.run(command, check=True, cwd=ROOT, env=env, stdout=subprocess.PIPE)
        elapsed = perf_counter_ns() - start
        if f"Run matches the public study.\nRecorded {backend} backend\n".encode() not in result.stdout:
            raise ValueError("missing verification or unexpected backend")
        print(f"{backend:6}  {elapsed / 1e9:.3f} s", flush=True)
        return elapsed


def benchmark(cache: Path) -> dict:
    import pyarrow

    code = sources()
    host = {
        "os": platform.system(),
        "architecture": platform.machine(),
        "cpu": _cpu(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "compiler": subprocess.check_output(
            [os.environ.get("CXX", "c++"), "--version"], text=True
        ).splitlines()[0],
        "flags": list(BUILD_FLAGS),
    }
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_engine(Path(tmp) / "study.so")
        print("Warm-up")
        warmup = {key: trial(key, lib, cache) for key in ORDER[0]}
        pairs = []
        for i, order in enumerate(ORDER, 1):
            print(f"Pair {i}")
            pairs.append({"order": list(order), **{key: trial(key, lib, cache) for key in order}})
    if code != sources():
        raise ValueError("source changed during the benchmark")
    return {
        "host": host,
        "sha256": code,
        "thread_limits": LIMITS,
        "warmup_ns": warmup,
        "paired_ns": pairs,
        "summary": summarize(pairs),
    }


def verify(record):
    if record["sha256"] != sources() or record["thread_limits"] != LIMITS:
        raise ValueError("benchmark script, inputs or configuration changed")
    warmup = record["warmup_ns"]
    if set(warmup) != set(ORDER[0]) or any(type(t) is not int or t <= 0 for t in warmup.values()):
        raise ValueError("invalid warm-up")
    if record["summary"] != summarize(record["paired_ns"]):
        raise ValueError("incorrect summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--verify", type=Path, nargs="?", const=RECORD, metavar="FILE")
    choice.add_argument("--out", type=Path, help="run two warm-ups and eight pairs, write a new file")
    parser.add_argument("--cache", type=Path, default=ROOT / "data_cache/intraday")
    args = parser.parse_args()
    if args.verify:
        record = json.loads(args.verify.read_bytes())
    else:
        out = private(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            parser.error("choose a new output file")
        record = benchmark(args.cache.resolve())
    verify(record)
    if args.out:
        with out.open("xb") as f:
            f.write(encode(record))
    print(json.dumps(record["summary"], indent=2))


if __name__ == "__main__":
    main()
