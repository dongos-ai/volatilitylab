"""Tests for src.evaluation.coverage.interval_diagnostics on constructed data with known hit rates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.coverage import IntervalDiagnostics, interval_diagnostics


def frame_with_hits(pattern: list[str], start: str = "2020-01-01", segment: str = "holdout",
                    fold: str = "H") -> pd.DataFrame:
    """One row per pattern entry, y_true = 1.0.

    "hit"   -> [0.5, 1.5]  (width 1.0)
    "above" -> [0.5, 0.9]  y above the interval (width 0.4)
    "below" -> [1.1, 1.5]  y below the interval (width 0.4)
    "lo"    -> [1.0, 1.2]  y exactly on the lower bound: a hit (closed interval, width 0.2)
    "hi"    -> [0.8, 1.0]  y exactly on the upper bound: a hit (width 0.2)
    """
    bounds = {"hit": (0.5, 1.5), "above": (0.5, 0.9), "below": (1.1, 1.5), "lo": (1.0, 1.2), "hi": (0.8, 1.0)}
    idx = pd.bdate_range(start, periods=len(pattern), name="date")
    lower = [bounds[p][0] for p in pattern]
    upper = [bounds[p][1] for p in pattern]
    return pd.DataFrame({"y_true": 1.0, "pred_ml": 1.0, "lower": lower, "upper": upper,
                         "segment": segment, "fold": fold}, index=idx)


def test_known_hit_rate_and_width() -> None:
    # 80 hits, 10 misses above, 10 misses below -> coverage 80/100 = 0.80
    # width: (80 * 1.0 + 20 * 0.4) / 100 = 88 / 100 = 0.88
    pattern = ["hit"] * 40 + ["above"] * 10 + ["hit"] * 40 + ["below"] * 10
    df = frame_with_hits(pattern)
    diag = interval_diagnostics(df, nominal=0.8)
    assert isinstance(diag, IntervalDiagnostics)
    assert diag.n == 100
    assert diag.realized_coverage == pytest.approx(0.80, abs=1e-15)
    assert diag.avg_width == pytest.approx(0.88, rel=1e-12)
    assert diag.start == df.index[0].strftime("%Y-%m-%d")
    assert diag.end == df.index[-1].strftime("%Y-%m-%d")
    assert diag.warnings == []  # n >= 60 and |0.80 - 0.80| <= 0.10


def test_bounds_are_inclusive() -> None:
    # 30 rows on the lower bound, 30 on the upper bound -> all 60 are hits
    diag = interval_diagnostics(frame_with_hits(["lo"] * 30 + ["hi"] * 30), nominal=0.8)
    assert diag.realized_coverage == 1.0
    assert diag.avg_width == pytest.approx(0.2)


def test_unlabelled_rows_and_missing_intervals_are_excluded() -> None:
    df = frame_with_hits(["hit"] * 70 + ["above"] * 10)
    df.iloc[:5, df.columns.get_loc("y_true")] = np.nan       # unlabeled: ignored silently
    df.iloc[5:8, df.columns.get_loc("lower")] = np.nan       # labelled but no interval
    diag = interval_diagnostics(df, nominal=0.8)
    # evaluated: 80 - 5 - 3 = 72 rows: 62 hits + 10 misses -> 62/72
    assert diag.n == 72
    assert diag.realized_coverage == pytest.approx(62 / 72)
    assert any("no prediction interval" in w for w in diag.warnings)


def test_too_few_observations_warning() -> None:
    diag = interval_diagnostics(frame_with_hits(["hit"] * 47 + ["above"] * 12), nominal=0.8)
    # 59 rows < 60; coverage 47/59 = 0.797 (close to nominal -> only the n warning)
    assert diag.n == 59
    assert len(diag.warnings) == 1
    assert "too few observations" in diag.warnings[0].lower()
    diag60 = interval_diagnostics(frame_with_hits(["hit"] * 48 + ["above"] * 12), nominal=0.8)
    assert diag60.warnings == []


def test_miscalibration_warning_threshold() -> None:
    # 70/100 hits vs nominal 0.80: deviation exactly 10 pp -> no warning (rule is "> 0.10")
    ok = interval_diagnostics(frame_with_hits(["hit"] * 70 + ["below"] * 30), nominal=0.8)
    assert ok.realized_coverage == pytest.approx(0.70)
    assert ok.warnings == []
    # 69/100 hits: deviation 11 pp -> warning that explains why coverage can differ from nominal
    bad = interval_diagnostics(frame_with_hits(["hit"] * 69 + ["below"] * 31), nominal=0.8)
    assert len(bad.warnings) == 1
    text = bad.warnings[0].lower()
    assert "time dependence" in text and "regime" in text and "below" in text
    # over-coverage also warns: 100% vs 80%
    over = interval_diagnostics(frame_with_hits(["hit"] * 100), nominal=0.8)
    assert any("above" in w for w in over.warnings)


def test_segment_filter_and_by_fold() -> None:
    dev1 = frame_with_hits(["hit"] * 45 + ["above"] * 5, start="2020-01-01", segment="dev", fold="D1")   # 0.90
    dev2 = frame_with_hits(["hit"] * 30 + ["below"] * 20, start="2020-03-11", segment="dev", fold="D2")  # 0.60
    gap = frame_with_hits(["above"] * 5, start="2020-05-20", segment="gap", fold="")
    hold = frame_with_hits(["hit"] * 56 + ["above"] * 14, start="2020-05-27", segment="holdout", fold="H")  # 0.80
    df = pd.concat([dev1, dev2, gap, hold])
    assert df.index.is_unique and df.index.is_monotonic_increasing

    d = interval_diagnostics(df, nominal=0.8, segment="dev")
    assert d.n == 100
    assert d.realized_coverage == pytest.approx(75 / 100)  # (45 + 30) / 100
    assert list(d.by_fold.index) == ["D1", "D2"]
    assert d.by_fold.loc["D1", "realized_coverage"] == pytest.approx(0.90)
    assert d.by_fold.loc["D2", "realized_coverage"] == pytest.approx(0.60)
    assert d.by_fold.loc["D2", "coverage_minus_nominal"] == pytest.approx(-0.20)
    assert d.by_fold.loc["D1", "n"] == 50
    assert d.by_fold.loc["D2", "start"] == dev2.index[0].strftime("%Y-%m-%d")
    # avg width D2: (30 * 1.0 + 20 * 0.4) / 50 = 38 / 50 = 0.76
    assert d.by_fold.loc["D2", "avg_width"] == pytest.approx(0.76)

    h = interval_diagnostics(df, nominal=0.8, segment="holdout")
    assert h.n == 70 and h.realized_coverage == pytest.approx(0.80)
    assert list(h.by_fold.index) == ["H"]

    everything = interval_diagnostics(df, nominal=0.8)
    # all labelled rows incl. the gap: (45 + 30 + 0 + 56) / 175
    assert everything.n == 175
    assert everything.realized_coverage == pytest.approx(131 / 175)
    assert list(everything.by_fold.index) == ["D1", "D2", "H"]  # gap rows belong to no fold


def test_rolling_coverage_window() -> None:
    rng = np.random.default_rng(0)
    pattern = list(rng.choice(["hit", "above"], size=150, p=[0.8, 0.2]))
    df = frame_with_hits(pattern)
    hits = np.array([p == "hit" for p in pattern], dtype=float)
    diag = interval_diagnostics(df, nominal=0.8)
    roll = diag.rolling_coverage
    assert roll.index.equals(df.index)
    assert roll.iloc[:62].isna().all()
    assert roll.iloc[62] == pytest.approx(hits[:63].mean())
    assert roll.iloc[-1] == pytest.approx(hits[-63:].mean())
    small = interval_diagnostics(df, nominal=0.8, window=10)
    assert small.rolling_coverage.iloc[9] == pytest.approx(hits[:10].mean())
    assert small.rolling_coverage.iloc[100] == pytest.approx(hits[91:101].mean())


def test_unsorted_input_is_evaluated_chronologically() -> None:
    # 30 hits then 30 misses: the 10-row rolling hit rate must be 1.0 early and 0.0 late,
    # which only holds if rows are processed in date order.
    df = frame_with_hits(["hit"] * 30 + ["below"] * 30)
    shuffled = df.sample(frac=1.0, random_state=1)
    diag = interval_diagnostics(shuffled, nominal=0.8, window=10)
    assert diag.rolling_coverage.index.equals(df.index)
    assert diag.rolling_coverage.iloc[9] == 1.0 and diag.rolling_coverage.iloc[-1] == 0.0
    # rolling window 10 ending at row 34: rows 25..34 = 5 hits + 5 misses
    assert diag.rolling_coverage.iloc[34] == pytest.approx(0.5)
    assert diag.realized_coverage == pytest.approx(0.5)
    assert diag.start == df.index[0].strftime("%Y-%m-%d") and diag.end == df.index[-1].strftime("%Y-%m-%d")


def test_unbounded_upper_counts_as_hit_but_not_in_width() -> None:
    df = frame_with_hits(["hit"] * 60 + ["below"] * 10)
    df.iloc[:5, df.columns.get_loc("upper")] = np.inf
    diag = interval_diagnostics(df, nominal=0.8)
    assert diag.realized_coverage == pytest.approx(60 / 70)
    # finite widths: 55 * 1.0 + 10 * 0.4 = 59 over 65 rows
    assert diag.avg_width == pytest.approx(59 / 65)
    assert diag.n_unbounded == 5
    assert any("unbounded" in w for w in diag.warnings)


def test_empty_and_invalid_inputs() -> None:
    df = frame_with_hits(["hit"] * 10)
    none = interval_diagnostics(df, nominal=0.8, segment="dev")
    assert none.n == 0 and none.realized_coverage is None and none.avg_width is None
    assert none.start is None and none.rolling_coverage.empty and none.by_fold.empty
    assert any("cannot be assessed" in w for w in none.warnings)
    with pytest.raises(ValueError):
        interval_diagnostics(df, nominal=1.2)
    with pytest.raises(ValueError):
        interval_diagnostics(df.drop(columns="upper"), nominal=0.8)
    with pytest.raises(ValueError):
        interval_diagnostics(df.drop(columns="segment"), nominal=0.8, segment="holdout")
