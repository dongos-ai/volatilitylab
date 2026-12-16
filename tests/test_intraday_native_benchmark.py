"""Recompute speed and latency summaries. Throughput itself is not a pass criterion."""

import copy
import json

import pytest

from scripts.benchmark_native import EVIDENCE, latency, summary_rows, verify


def test_fixed_sample_timing_formulas():
    raw = {
        1: {"reference": [10_000_000, 15_000_000, 12_000_000], "native": [8_000_000, 5_000_000, 6_000_000]},
        2: {"reference": [10_000_000] * 3, "native": [4_000_000] * 3},
        4: {"reference": [15_000_000] * 3, "native": [2_000_000] * 3},
    }
    data = summary_rows(raw, 120, 3)
    assert [v["workers"] for v in data] == [1, 2, 4]
    assert data[0]["speedup"] == 2
    assert data[0]["native_per_second"] == 20_000
    assert data[2]["parallel_speedup"] == 3
    with pytest.raises(ValueError):
        summary_rows(raw, 120, 4)
    raw[2]["native"][1] = 0
    with pytest.raises(ValueError):
        summary_rows(raw, 120, 3)
    assert latency(list(range(1000, 102000, 1000))) == {
        "p50": 51.0,
        "p95": 96.0,
        "p99": 100.0,
        "samples": 101,
    }


def test_checked_in_benchmark_is_recomputable_and_detects_damage():
    report = json.loads(EVIDENCE.read_bytes())
    verify(report)
    for metric in ("speedup", "parallel_speedup", "native_ms", "native_per_second"):
        corrupted = copy.deepcopy(report)
        corrupted["features"]["timings"][2][metric] *= 1.1
        with pytest.raises(ValueError):
            verify(corrupted)
    corrupted = copy.deepcopy(report)
    corrupted["quantiles"]["latency_us"]["p99"] += 0.1
    with pytest.raises(ValueError):
        verify(corrupted)
    for changes in ({"rows": 3}, {"max_scaled_error": 1.0}, {"memory": {"live_bytes": -10}}):
        corrupted = copy.deepcopy(report)
        corrupted["quantiles"].update(changes)
        with pytest.raises(ValueError):
            verify(corrupted)
