"""Tests for src.data.quality.clean_and_validate and check_calendar_alignment.

Most tests use small hand-built frames (``_frame``) whose closes are chosen so each check's
expected outcome can be derived by hand: consecutive closes differ by exactly
``exp(0.001)`` unless a test says otherwise, so no return is suspicious, no two
consecutive closes are equal (no stale runs) and open=close lies inside [low, high].
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.data.errors import DataQualityError, InsufficientHistoryError
from src.data.quality import (
    STANDARD_COLUMNS,
    QualityReport,
    check_calendar_alignment,
    clean_and_validate,
)
from tests.conftest import make_price_frame


def _frame(n: int = 30, start: str = "2024-01-01", closes: np.ndarray | None = None) -> pd.DataFrame:
    """Hand-checkable standard frame on a weekday calendar starting ``start`` (a Monday)."""
    idx = pd.bdate_range(start, periods=n, name="date")
    close = closes if closes is not None else 100.0 * np.exp(0.001 * np.arange(n))
    close = np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "open": close.copy(),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n, 1_000_000.0),
            "raw_close": close.copy(),
            "adj_factor": 1.0,
            "dividends": 0.0,
            "splits": 0.0,
        },
        index=idx,
    )


def _codes(report: QualityReport) -> dict[str, int]:
    return {issue.code: issue.count for issue in report.issues}


def _issue(report: QualityReport, code: str):
    matches = [i for i in report.issues if i.code == code]
    assert len(matches) == 1, f"expected exactly one {code!r} issue, got {report.issues}"
    return matches[0]


# ----------------------------------------------------------------------------- clean data


def test_clean_frame_passes_unchanged(price_frame: pd.DataFrame) -> None:
    clean, report = clean_and_validate(price_frame, "TEST", min_sessions=100)
    pd.testing.assert_frame_equal(clean, price_frame, check_freq=False)
    assert report.issues == []
    assert (report.n_raw, report.n_clean) == (600, 600)
    assert report.first_date == price_frame.index[0].strftime("%Y-%m-%d")
    assert report.last_date == price_frame.index[-1].strftime("%Y-%m-%d")
    assert not report.has_errors()


def test_output_schema(price_frame: pd.DataFrame) -> None:
    extra = price_frame.assign(extra_col=1.0)
    extra.index = extra.index.as_unit("s")
    clean, _ = clean_and_validate(extra, "TEST", min_sessions=10)
    assert list(clean.columns) == list(STANDARD_COLUMNS)
    assert all(dtype == np.float64 for dtype in clean.dtypes)
    assert clean.index.name == "date"
    assert clean.index.unit == "us"
    assert clean.index.is_monotonic_increasing and clean.index.is_unique


# ----------------------------------------------------------------------------- sorting / duplicates


def test_unsorted_input_is_sorted_and_reported() -> None:
    df = _frame(10)
    clean, report = clean_and_validate(df.iloc[::-1], "TEST", min_sessions=5)
    pd.testing.assert_frame_equal(clean, df, check_freq=False)
    assert _issue(report, "unsorted_input").severity == "info"


def test_duplicate_date_keeps_first_occurrence_in_provider_order() -> None:
    df = _frame(10)
    dup = df.iloc[[3]].copy()
    dup[["open", "high", "low", "close", "raw_close"]] = [200.0, 202.0, 198.0, 200.0, 200.0]
    # duplicate appended AFTER the original -> original (close ~100.3) is kept
    clean, report = clean_and_validate(pd.concat([df, dup]), "TEST", min_sessions=5)
    assert len(clean) == 10
    assert clean.loc["2024-01-04", "close"] == pytest.approx(100.0 * math.exp(0.003))
    issue = _issue(report, "duplicates_removed")
    assert (issue.count, issue.dates, issue.severity) == (1, ["2024-01-04"], "warning")
    assert "first occurrence" in issue.message
    # duplicate placed BEFORE the original -> the duplicate is the first occurrence
    clean2, _ = clean_and_validate(pd.concat([dup, df]), "TEST", min_sessions=5)
    assert clean2.loc["2024-01-04", "close"] == 200.0
    assert report.n_raw == 11 and report.n_clean == 10


def test_first_occurrence_survives_sorting_of_large_unsorted_input() -> None:
    # 400 sessions in reverse order, then a second copy (marked close*2) of every 3rd date.
    # Sorting must be stable so the copy that appeared FIRST in the input (the original) is
    # kept for all 134 duplicated dates; an unstable sort would keep some marked copies.
    df = _frame(400)
    originals = df.iloc[::-1]
    dups = df.iloc[::3].iloc[::-1].copy()
    dups[["open", "high", "low", "close", "raw_close"]] *= 2.0
    clean, report = clean_and_validate(pd.concat([originals, dups]), "TEST", min_sessions=10)
    pd.testing.assert_frame_equal(clean, df, check_freq=False)
    assert _issue(report, "duplicates_removed").count == 134


# ----------------------------------------------------------------------------- invalid prices


def test_invalid_price_rows_removed_never_filled() -> None:
    df = _frame(20)
    df.iloc[2, df.columns.get_loc("close")] = np.nan    # 2024-01-03
    df.iloc[5, df.columns.get_loc("open")] = 0.0        # 2024-01-08
    df.iloc[7, df.columns.get_loc("high")] = -1.0       # 2024-01-10
    df.iloc[9, df.columns.get_loc("low")] = np.inf      # 2024-01-12
    clean, report = clean_and_validate(df, "TEST", min_sessions=10)
    removed = ["2024-01-03", "2024-01-08", "2024-01-10", "2024-01-12"]
    issue = _issue(report, "invalid_price_rows_removed")
    assert issue.count == 4 and issue.dates == removed
    assert len(clean) == 16
    assert not clean.index.isin(pd.to_datetime(removed)).any()   # removed, not filled
    # neighbours are untouched (no interpolation)
    kept = df.drop(pd.to_datetime(removed))
    pd.testing.assert_frame_equal(clean, kept, check_freq=False)
    # each removed row is a lone weekday (Fri 01-12 -> gap Thu..Mon has 1 weekday): no gap flag
    assert "missing_sessions" not in _codes(report)


def test_nan_volume_is_flagged_not_filled() -> None:
    df = _frame(10)
    df.iloc[4, df.columns.get_loc("volume")] = np.nan
    clean, report = clean_and_validate(df, "TEST", min_sessions=5)
    assert len(clean) == 10 and np.isnan(clean["volume"].iloc[4])
    assert _issue(report, "invalid_volume").count == 1


def test_everything_invalid_raises_data_quality_error() -> None:
    df = _frame(10)
    df["close"] = np.nan
    with pytest.raises(DataQualityError, match="No usable price observations") as info:
        clean_and_validate(df, "TEST", min_sessions=1)
    assert info.value.report.has_errors()  # type: ignore[attr-defined]


def test_missing_columns_raise_data_quality_error() -> None:
    with pytest.raises(DataQualityError, match="raw_close"):
        clean_and_validate(_frame(10).drop(columns=["raw_close"]), "TEST", min_sessions=1)


# ----------------------------------------------------------------------------- missing sessions


def test_single_missing_weekday_is_not_flagged() -> None:
    df = _frame(20).drop(pd.Timestamp("2024-01-12"))      # a lone Friday (holiday-like)
    _, report = clean_and_validate(df, "TEST", min_sessions=5)
    assert "missing_sessions" not in _codes(report)


def test_two_consecutive_missing_weekdays_flagged() -> None:
    # Drop Tue 2024-01-09 and Wed 2024-01-10: weekdays strictly between Mon 01-08 and Thu 01-11 = 2
    df = _frame(20).drop(pd.to_datetime(["2024-01-09", "2024-01-10"]))
    _, report = clean_and_validate(df, "TEST", min_sessions=5)
    issue = _issue(report, "missing_sessions")
    assert (issue.count, issue.dates) == (1, ["2024-01-09"])
    assert "2 weekdays in total" in issue.message


def test_gap_across_weekend_counts_weekdays_only() -> None:
    # Drop Fri 2024-01-12 and Mon 2024-01-15: Thu 01-11 -> Tue 01-16 has 2 missing weekdays.
    df = _frame(20).drop(pd.to_datetime(["2024-01-12", "2024-01-15"]))
    _, report = clean_and_validate(df, "TEST", min_sessions=5)
    issue = _issue(report, "missing_sessions")
    assert (issue.count, issue.dates) == (1, ["2024-01-12"])
    # ...whereas a normal weekend (Fri -> Mon) is never a gap: covered by the clean-frame test.


def test_multiple_gaps_total_count() -> None:
    # gap A: 3 weekdays (Tue-Thu 01-02..01-04); gap B: 2 weekdays (01-16, 01-17)
    drop = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-16", "2024-01-17"])
    _, report = clean_and_validate(_frame(25).drop(drop), "TEST", min_sessions=5)
    issue = _issue(report, "missing_sessions")
    assert issue.count == 2
    assert issue.dates == ["2024-01-02", "2024-01-16"]
    assert "5 weekdays in total" in issue.message


# ----------------------------------------------------------------------------- suspicious returns


def test_suspicious_return_threshold() -> None:
    base = 100.0 * np.exp(0.001 * np.arange(12))
    # level shift of +0.41 log points from row 6 onward -> exactly one return of 0.41 + 0.001
    shifted = base * np.where(np.arange(12) >= 6, math.exp(0.41), 1.0)
    clean, report = clean_and_validate(_frame(12, closes=shifted), "TEST", min_sessions=5)
    issue = _issue(report, "suspicious_return")
    assert (issue.count, issue.dates) == (1, ["2024-01-09"])  # row 6 = Tue 2024-01-09
    assert len(clean) == 12  # flagged, not removed
    # 0.398 + 0.001 = 0.399 < 0.40 -> not flagged
    below = base * np.where(np.arange(12) >= 6, math.exp(0.398), 1.0)
    _, report2 = clean_and_validate(_frame(12, closes=below), "TEST", min_sessions=5)
    assert "suspicious_return" not in _codes(report2)


def test_negative_suspicious_return_like_unadjusted_split() -> None:
    # An unadjusted 2-for-1 split halves the price: ln(0.5) = -0.693 -> |r| > 0.40
    closes = np.array([100.0, 101.0, 102.0, 51.5, 52.0, 52.5])
    _, report = clean_and_validate(_frame(6, closes=closes), "TEST", min_sessions=3)
    issue = _issue(report, "suspicious_return")
    assert (issue.count, issue.dates) == (1, ["2024-01-04"])


# ----------------------------------------------------------------------------- OHLC consistency


def test_ohlc_consistency_tolerance() -> None:
    df = _frame(10)
    c = df["close"].to_numpy()
    # row 1: close 0.4% above high -> within the 0.5% tolerance (not flagged)
    df.iloc[1, df.columns.get_loc("high")] = c[1] / 1.004
    # row 3: close 0.6% above high -> flagged
    df.iloc[3, df.columns.get_loc("high")] = c[3] / 1.006
    # row 5: open 0.6% below low -> flagged (low*0.995 > open)
    df.iloc[5, df.columns.get_loc("open")] = df["low"].iloc[5] * 0.994
    # row 7: high < low -> flagged
    df.iloc[7, df.columns.get_loc("high")] = df["low"].iloc[7] * 0.999
    clean, report = clean_and_validate(df, "TEST", min_sessions=5)
    issue = _issue(report, "ohlc_inconsistent")
    assert issue.count == 3
    assert issue.dates == ["2024-01-04", "2024-01-08", "2024-01-10"]
    assert len(clean) == 10  # flagged only


# ----------------------------------------------------------------------------- volume / stale


def test_zero_volume_flagged() -> None:
    df = _frame(10)
    df.iloc[[2, 6], df.columns.get_loc("volume")] = 0.0
    clean, report = clean_and_validate(df, "TEST", min_sessions=5)
    issue = _issue(report, "zero_volume")
    assert (issue.count, issue.dates) == (2, ["2024-01-03", "2024-01-09"])
    assert "missing volume as 0" in issue.message
    assert len(clean) == 10


def test_stale_prices_run_length_boundary() -> None:
    closes = 100.0 * np.exp(0.001 * np.arange(20))
    four = closes.copy()
    four[5:9] = four[5]            # 4 identical closes (rows 5..8) -> not stale
    _, report = clean_and_validate(_frame(20, closes=four), "TEST", min_sessions=5)
    assert "stale_prices" not in _codes(report)

    five = closes.copy()
    five[5:10] = five[5]           # 5 identical closes (rows 5..9) -> one stale run
    seven = five.copy()
    seven[12:19] = seven[12]       # plus a run of 7 (rows 12..18)
    clean, report = clean_and_validate(_frame(20, closes=seven), "TEST", min_sessions=5)
    issue = _issue(report, "stale_prices")
    assert issue.count == 2
    # rows from Mon 2024-01-01: row 5 = Mon 01-08, row 12 = Wed 01-17 (weekends skipped)
    assert issue.dates == ["2024-01-08", "2024-01-17"]
    assert "12 rows in total, longest 7 sessions" in issue.message
    assert len(clean) == 20


# ----------------------------------------------------------------------------- history length


def test_insufficient_history_message_and_attributes() -> None:
    df = _frame(100, start="2024-01-01")
    with pytest.raises(InsufficientHistoryError) as info:
        clean_and_validate(df, "NEWCO", min_sessions=150)
    err = info.value
    msg = str(err)
    last = df.index[-1].strftime("%Y-%m-%d")
    for fragment in ("NEWCO", "100 usable daily sessions", "from 2024-01-01", last,
                     "at least 150 sessions", "earlier start date", "newly listed"):
        assert fragment in msg, fragment
    assert (err.n_available, err.n_required) == (100, 150)  # type: ignore[attr-defined]
    assert err.first_date == "2024-01-01"  # type: ignore[attr-defined]
    assert err.report.has_errors()  # type: ignore[attr-defined]


def test_min_sessions_boundary_counts_clean_rows() -> None:
    df = _frame(100)
    clean, _ = clean_and_validate(df, "TEST", min_sessions=100)   # exactly enough
    assert len(clean) == 100
    df.iloc[10, df.columns.get_loc("close")] = np.nan              # 99 usable rows remain
    with pytest.raises(InsufficientHistoryError, match="99 usable"):
        clean_and_validate(df, "TEST", min_sessions=100)


# ----------------------------------------------------------------------------- report


def test_report_serialisation() -> None:
    df = _frame(10)
    df.iloc[2, df.columns.get_loc("volume")] = 0.0
    # appending a copy of 01-05 after 01-12 makes the input unsorted AND duplicated
    _, report = clean_and_validate(pd.concat([df, df.iloc[[4]]]), "TEST", min_sessions=5)
    as_dict = report.to_dict()
    json.dumps(as_dict)  # JSON-serialisable
    assert as_dict["n_raw"] == 11 and as_dict["n_clean"] == 10
    assert [i["code"] for i in as_dict["issues"]] == ["unsorted_input", "duplicates_removed", "zero_volume"]
    frame = report.summary_frame()
    assert list(frame.columns) == ["severity", "code", "message", "count", "dates"]
    assert list(frame["severity"]) == ["info", "warning", "warning"]
    assert report.has_warnings() and not report.has_errors()
    empty = QualityReport("X", 1, 1, [], "2024-01-01", "2024-01-01").summary_frame()
    assert list(empty.columns) == ["severity", "code", "message", "count", "dates"] and empty.empty


def test_dates_list_capped_at_ten() -> None:
    df = _frame(30)
    df.iloc[:15, df.columns.get_loc("volume")] = 0.0
    _, report = clean_and_validate(df, "TEST", min_sessions=5)
    issue = _issue(report, "zero_volume")
    assert issue.count == 15 and len(issue.dates) == 10


# ----------------------------------------------------------------------------- calendar alignment


def test_calendar_alignment_counts_only_after_stock_start() -> None:
    bench = pd.bdate_range("2024-01-01", periods=20, name="date")
    stock = bench[5:].delete([3, 7])     # stock starts 2024-01-08; misses 01-11 and 01-17
    issue = check_calendar_alignment(stock, bench, "NEWCO", "SPY")
    assert issue is not None
    assert issue.code == "calendar_mismatch"
    assert issue.count == 2               # the 5 benchmark sessions before 01-08 do not count
    assert issue.dates == ["2024-01-11", "2024-01-17"]
    assert "without filling" in issue.message


def test_calendar_alignment_none_when_aligned_or_stock_has_extra_days() -> None:
    bench = pd.bdate_range("2024-01-01", periods=20, name="date")
    assert check_calendar_alignment(bench, bench, "A", "SPY") is None
    assert check_calendar_alignment(bench, bench.delete(4), "A", "SPY") is None


def test_quality_on_realistic_fixture_has_no_false_alarms() -> None:
    df = make_price_frame(n=1500, seed=3)
    _, report = clean_and_validate(df, "FIXTURE", min_sessions=1300)
    assert report.issues == []


# ----------------------------------------------------------------------------- review additions


def test_calendar_alignment_ignores_benchmark_sessions_after_stock_end() -> None:
    # Benchmark SPY has a final bar for Fri 2024-01-26 while the stock's bar for that day was
    # excluded (unfinished) - or the stock stopped trading. There is no later stock return
    # that could span that session, so it must not be reported; a gap INSIDE the stock's
    # span (Wed 2024-01-10) still is.
    bench = pd.bdate_range("2024-01-01", "2024-01-26", name="date")      # 20 weekdays
    stock = bench[:-1].delete(7)                                          # drop 01-10 and 01-26
    issue = check_calendar_alignment(stock, bench, "AAPL", "SPY")
    assert issue is not None
    assert (issue.count, issue.dates) == (1, ["2024-01-10"])
    assert "2024-01-01 to 2024-01-25" in issue.message
    # only trailing benchmark sessions missing -> no issue at all
    assert check_calendar_alignment(bench[:-3], bench, "AAPL", "SPY") is None


def test_nat_row_is_removed_without_claiming_unsorted_input() -> None:
    df = _frame(10)
    nat_row = df.iloc[[0]].copy()
    nat_row.index = pd.DatetimeIndex([pd.NaT], name="date")
    clean, report = clean_and_validate(pd.concat([df, nat_row]), "TEST", min_sessions=5)
    pd.testing.assert_frame_equal(clean, df, check_freq=False)
    codes = _codes(report)
    assert codes == {"invalid_dates_removed": 1}        # in particular no "unsorted_input"
    assert report.n_raw == 11 and report.n_clean == 10


def test_clean_frame_has_no_hidden_attrs() -> None:
    # Provider notes travel in DataMeta; the cleaned frame must be identical whether it came
    # from a fresh download (attrs set by the provider) or from the cache (no attrs).
    df = _frame(10)
    df.attrs["notes"] = ["provider note"]
    clean, _ = clean_and_validate(df, "TEST", min_sessions=5)
    assert clean.attrs == {}
    assert df.attrs == {"notes": ["provider note"]}     # the input is not modified


def test_frame_without_date_index_is_rejected_not_read_as_1970() -> None:
    # A provider that forgets to set the date index returns a RangeIndex; pd.to_datetime
    # would read 0, 1, 2, ... as nanoseconds after 1970-01-01 and every row would collapse
    # onto one "1970-01-01" session.
    df = _frame(10).reset_index(drop=True)
    with pytest.raises(DataQualityError, match="invalid date index"):
        clean_and_validate(df, "TEST", min_sessions=1)
