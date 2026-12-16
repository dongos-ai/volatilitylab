"""The full-run benchmark must include the same evidence checks on both paths."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_study as bench


def test_published_timings_are_paired_and_ignore_the_warmup():
    record = json.loads(bench.RECORD.read_bytes())
    bench.verify(record)
    record["warmup_ns"]["native"] *= 20
    bench.verify(record)
    record["paired_ns"][1]["order"].reverse()
    with pytest.raises(ValueError, match="order"):
        bench.verify(record)


def test_timings_recompute_ratios_and_signed_savings():
    pairs = [
        {"order": list(order), "numpy": 12_000_000_000, "native": (4 + i) * 1_000_000_000}
        for i, order in enumerate(bench.ORDER)
    ]
    assert bench.summarize(pairs) == {
        "reference_seconds": 12,
        "native_seconds": 7.5,
        "speedup": 1.6,
        "percent_less_time": 37.5,
        "median_paired_saving_seconds": 4.5,
        "native_faster_pairs": 8,
    }
    # A slowdown is a valid measurement. A missing or negative duration is not.
    for pair in pairs:
        pair["native"] *= 4
    assert bench.summarize(pairs)["percent_less_time"] == -150
    with pytest.raises(ValueError, match="incomplete"):
        bench.summarize(pairs[:-1])
    pairs[0]["numpy"] = -1
    with pytest.raises(ValueError, match="positive"):
        bench.summarize(pairs)


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_timing_requires_successful_checked_run_with_the_expected_backend(monkeypatch, tmp_path, backend):
    expected = f"Run matches the public study.\nRecorded {backend} backend\n".encode()
    receipts = iter([expected, b"Run matches the public study.\n", b""])
    outputs = []

    def run(argv, *, check, env, **kwargs):
        assert check and "-I" in argv and "run" in argv and "--check" in argv
        assert env["OPENBLAS_NUM_THREADS"] == "1"
        assert ("--native" in argv) == (backend == "native")
        outputs.append(Path(argv[argv.index("--out") + 1]))
        assert outputs[-1].is_dir()
        return SimpleNamespace(stdout=next(receipts))

    monkeypatch.setattr(bench.subprocess, "run", run)
    assert bench.trial(backend, tmp_path / "engine.so", tmp_path) > 0
    for _ in range(2):
        with pytest.raises(ValueError, match="verification"):
            bench.trial(backend, tmp_path / "engine.so", tmp_path)
    assert len(set(outputs)) == 3 and not any(p.exists() for p in outputs)
