"""Offline tests of the Yahoo Finance adapter with a monkeypatched ``yfinance.Ticker``.

The fake history reproduces yfinance 1.7.0's ``history(auto_adjust=False, actions=True)``
format: columns Open/High/Low/Close/Adj Close/Volume/Dividends/Stock Splits/Capital Gains,
a tz-aware ``datetime64[s, America/New_York]`` index named "Date", split-adjusted ``Close``
and split+dividend-adjusted ``Adj Close``.

Hand-built corporate-action example (5 sessions, 2024-01-02 .. 2024-01-08):

* 2-for-1 split with ex-date Thu 2024-01-04. Yahoo already divides pre-split prices by 2,
  so ``Close`` is continuous (50, 51, 52, 50, 49) and ``Stock Splits`` is 2.0 on 01-04.
* Dividend of 0.50 with ex-date Mon 2024-01-08. Yahoo's factor for every earlier row is
  ``1 - D / Close_prev = 1 - 0.50 / 50.00 = 0.99`` so ``Adj Close`` =
  (49.50, 50.49, 51.48, 49.50, 49.00) and ``adj_factor`` = (0.99, 0.99, 0.99, 0.99, 1.00).
"""

from __future__ import annotations

import math
from datetime import date, time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yfinance
from curl_cffi.requests.exceptions import ConnectionError as CurlConnectionError
from curl_cffi.requests.exceptions import HTTPError as CurlHTTPError
from yfinance import exceptions as yfe

from src.data.errors import DataProviderError, TickerNotFoundError
from src.data.loader import load_market_data
from src.data.providers import (
    NO_DIVIDEND_ADJUSTMENT_NOTE,
    YFINANCE_ADJUSTMENT,
    YFinanceProvider,
    drop_incomplete_session,
    standardize_yfinance_history,
)
from src.data.quality import clean_and_validate

NY = "America/New_York"
DATES = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]


def yahoo_frame(dates: list[str] = DATES, adj_close: bool = True) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(dates)).as_unit("s").tz_localize(NY)
    idx.name = "Date"
    data = {
        "Open": [49.00, 50.00, 51.00, 51.50, 49.60],
        "High": [50.50, 51.50, 52.40, 51.80, 49.90],
        "Low": [48.50, 49.80, 50.60, 49.60, 48.70],
        "Close": [50.00, 51.00, 52.00, 50.00, 49.00],
        "Adj Close": [49.50, 50.49, 51.48, 49.50, 49.00],
        "Volume": [1_000_000, 1_200_000, 2_400_000, 2_000_000, 1_800_000],
        "Dividends": [0.0, 0.0, 0.0, 0.0, 0.50],
        "Stock Splits": [0.0, 0.0, 2.0, 0.0, 0.0],
        "Capital Gains": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    df = pd.DataFrame({k: v[: len(dates)] for k, v in data.items()}, index=idx)
    df["Volume"] = df["Volume"].astype("int64")
    if not adj_close:
        df = df.drop(columns=["Adj Close"])
    return df


class FakeTicker:
    """Stand-in for ``yfinance.Ticker`` recording every call."""

    result: pd.DataFrame | None = None
    error: BaseException | None = None
    instances: list["FakeTicker"] = []

    def __init__(self, symbol: str, *args, **kwargs) -> None:
        self.symbol = symbol
        self.history_kwargs: dict | None = None
        self.hide_exceptions_during_call: bool | None = None
        FakeTicker.instances.append(self)

    def history(self, *args, **kwargs) -> pd.DataFrame:
        self.history_kwargs = kwargs
        self.hide_exceptions_during_call = yfinance.config.debug.hide_exceptions
        if FakeTicker.error is not None:
            raise FakeTicker.error
        return FakeTicker.result.copy() if FakeTicker.result is not None else pd.DataFrame()


@pytest.fixture
def fake_yf(monkeypatch):
    FakeTicker.result = yahoo_frame()
    FakeTicker.error = None
    FakeTicker.instances = []
    monkeypatch.setattr(yfinance, "Ticker", FakeTicker)
    return FakeTicker


def _provider(now: str = "2024-02-01 12:00") -> YFinanceProvider:
    return YFinanceProvider(now=lambda tz: pd.Timestamp(now, tz=tz))


# ----------------------------------------------------------------------------- adjustment math


def test_adjustment_math_with_split_and_dividend(fake_yf) -> None:
    df = _provider().fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    idx = pd.DatetimeIndex(pd.to_datetime(DATES), name="date")
    assert df.index.equals(idx)
    assert df.index.tz is None and df.index.unit == "us"
    assert list(df.columns) == ["open", "high", "low", "close", "volume", "raw_close",
                                "adj_factor", "dividends", "splits"]
    # adj_factor = Adj Close / Close = 0.99 before the ex-dividend date, 1 on it
    np.testing.assert_allclose(df["adj_factor"], [0.99, 0.99, 0.99, 0.99, 1.0], rtol=1e-12)
    # every price scaled by the SAME factor (hand-multiplied):
    np.testing.assert_allclose(df["open"], [48.51, 49.50, 50.49, 50.985, 49.60], rtol=1e-12)
    np.testing.assert_allclose(df["high"], [49.995, 50.985, 51.876, 51.282, 49.90], rtol=1e-12)
    np.testing.assert_allclose(df["low"], [48.015, 49.302, 50.094, 49.104, 48.70], rtol=1e-12)
    np.testing.assert_allclose(df["close"], [49.50, 50.49, 51.48, 49.50, 49.00], rtol=1e-12)
    np.testing.assert_allclose(df["raw_close"], [50.0, 51.0, 52.0, 50.0, 49.0])
    np.testing.assert_allclose(df["volume"], [1e6, 1.2e6, 2.4e6, 2e6, 1.8e6])   # unchanged
    np.testing.assert_allclose(df["dividends"], [0, 0, 0, 0, 0.5])
    np.testing.assert_allclose(df["splits"], [0, 0, 2.0, 0, 0])
    assert all(dtype == np.float64 for dtype in df.dtypes)


def test_adjusted_returns_are_continuous_across_actions(fake_yf) -> None:
    df = _provider().fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    r = np.log(df["close"]).diff()
    # split day: the adjusted return is ln(52/51) (no -69% artefact from the 2:1 split)
    assert r.loc["2024-01-04"] == pytest.approx(math.log(52 / 51), rel=1e-12)
    # ex-dividend day: ln(P_ex / (P_prev - D)) = ln(49 / (50 - 0.5)) = ln(49 / 49.5)
    assert r.loc["2024-01-08"] == pytest.approx(math.log(49 / 49.5), rel=1e-12)
    # adj_factor ties adjusted and raw closes together
    np.testing.assert_allclose(df["close"] / df["raw_close"], df["adj_factor"], rtol=1e-12)
    _, report = clean_and_validate(df, "TEST", min_sessions=5)
    assert report.issues == []


def test_history_call_arguments(fake_yf) -> None:
    _provider().fetch("brk.b", date(2024, 1, 2), date(2024, 1, 8))
    call = fake_yf.instances[-1]
    assert call.symbol == "BRK.B"            # upper-cased only - never rewritten to BRK-B
    kw = call.history_kwargs
    assert kw["start"] == "2024-01-02"
    assert kw["end"] == "2024-01-09"         # inclusive end + 1 day (yfinance end is exclusive)
    assert kw["auto_adjust"] is False and kw["actions"] is True and kw["repair"] is False
    assert kw["interval"] == "1d"


def test_hide_exceptions_disabled_during_call_and_restored(fake_yf) -> None:
    before = yfinance.config.debug.hide_exceptions
    _provider().fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert fake_yf.instances[-1].hide_exceptions_during_call is False
    assert yfinance.config.debug.hide_exceptions == before
    fake_yf.error = CurlConnectionError("boom")
    with pytest.raises(DataProviderError):
        _provider().fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert yfinance.config.debug.hide_exceptions == before


def test_missing_adj_close_means_no_dividend_adjustment(fake_yf) -> None:
    fake_yf.result = yahoo_frame(adj_close=False)
    df = _provider().fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert (df["adj_factor"] == 1.0).all()
    np.testing.assert_allclose(df["close"], [50.0, 51.0, 52.0, 50.0, 49.0])
    np.testing.assert_allclose(df["open"], [49.0, 50.0, 51.0, 51.5, 49.6])
    assert NO_DIVIDEND_ADJUSTMENT_NOTE in df.attrs["notes"]
    assert "Dividend adjustment unavailable" in NO_DIVIDEND_ADJUSTMENT_NOTE


def test_rows_outside_requested_range_are_dropped(fake_yf) -> None:
    # Yahoo sometimes appends the latest bar after 'end'; ask only for 01-03..01-05
    df = _provider().fetch("TEST", date(2024, 1, 3), date(2024, 1, 5))
    assert list(df.index.strftime("%Y-%m-%d")) == ["2024-01-03", "2024-01-04", "2024-01-05"]


def test_nan_adj_close_row_is_left_invalid_not_repaired(fake_yf) -> None:
    raw = yahoo_frame()
    raw.iloc[1, raw.columns.get_loc("Adj Close")] = np.nan
    fake_yf.result = raw
    df = _provider().fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert np.isnan(df["close"].iloc[1]) and np.isnan(df["adj_factor"].iloc[1])
    clean, report = clean_and_validate(df, "TEST", min_sessions=3)
    assert len(clean) == 4
    assert any(i.code == "invalid_price_rows_removed" for i in report.issues)


def test_standardize_rejects_unexpected_format() -> None:
    with pytest.raises(DataProviderError, match="unexpected response format"):
        standardize_yfinance_history(yahoo_frame().drop(columns=["Open"]))


# ----------------------------------------------------------------------------- incomplete session


def test_todays_unfinished_bar_is_dropped(fake_yf) -> None:
    df = _provider(now="2024-01-08 11:00").fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert df.index[-1] == pd.Timestamp("2024-01-05")
    assert any("had not closed" in n for n in df.attrs["notes"])
    df2 = _provider(now="2024-01-08 17:00").fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert df2.index[-1] == pd.Timestamp("2024-01-08")


def test_drop_incomplete_session_cutoff_boundary() -> None:
    frame = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2024-01-05", "2024-01-08"]))
    before = pd.Timestamp("2024-01-08 16:29", tz=NY)
    at = pd.Timestamp("2024-01-08 16:30", tz=NY)
    assert len(drop_incomplete_session(frame, before, time(16, 30))[0]) == 1
    assert len(drop_incomplete_session(frame, at, time(16, 30))[0]) == 2
    next_day = pd.Timestamp("2024-01-09 09:00", tz=NY)
    assert len(drop_incomplete_session(frame, next_day)[0]) == 2


def test_todays_bar_without_final_close_is_excluded_after_cutoff(fake_yf) -> None:
    # Observed on real data: at 20:00 New York time Yahoo still returned today's bar with
    # Open/High/Low but Close = Adj Close = NaN.
    raw = yahoo_frame()
    raw.iloc[-1, raw.columns.get_loc("Close")] = np.nan
    raw.iloc[-1, raw.columns.get_loc("Adj Close")] = np.nan
    fake_yf.result = raw
    df = _provider(now="2024-01-08 20:00").fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert df.index[-1] == pd.Timestamp("2024-01-05")
    assert any("not yet published its final close" in n for n in df.attrs["notes"])
    # the same NaN close on a PAST date is not the provider's call: it stays for quality.py
    df_next_day = _provider(now="2024-01-09 20:00").fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert len(df_next_day) == 5 and np.isnan(df_next_day["close"].iloc[-1])
    _, report = clean_and_validate(df_next_day, "TEST", min_sessions=3)
    assert any(i.code == "invalid_price_rows_removed" for i in report.issues)


# ----------------------------------------------------------------------------- failures


def test_empty_result_raises_ticker_not_found(fake_yf) -> None:
    fake_yf.result = pd.DataFrame()
    with pytest.raises(TickerNotFoundError, match="no daily price data for 'ZZZZ'"):
        _provider().fetch("zzzz", date(2024, 1, 2), date(2024, 1, 8))


def test_not_found_message_hints_but_never_substitutes(fake_yf) -> None:
    fake_yf.result = pd.DataFrame()
    with pytest.raises(TickerNotFoundError) as info:
        _provider().fetch("BRK.B", date(2024, 1, 2), date(2024, 1, 8))
    assert "BRK-B" in str(info.value)
    assert [t.symbol for t in fake_yf.instances] == ["BRK.B"]   # only the requested symbol


def test_range_without_rows_raises_ticker_not_found(fake_yf) -> None:
    with pytest.raises(TickerNotFoundError):
        _provider().fetch("TEST", date(2023, 6, 1), date(2023, 6, 30))


@pytest.mark.parametrize(
    ("error", "expected", "fragment"),
    [
        (yfe.YFRateLimitError(), DataProviderError, "rate-limiting"),
        (CurlHTTPError("HTTP Error 429", 0, response=SimpleNamespace(status_code=429)),
         DataProviderError, "rate-limiting"),
        (CurlConnectionError("Failed to connect to query2.finance.yahoo.com"), DataProviderError,
         "Could not reach Yahoo Finance"),
        (TimeoutError("timed out"), DataProviderError, "Could not reach Yahoo Finance"),
        (yfe.YFDataException("*** YAHOO! FINANCE IS CURRENTLY DOWN! ***"), DataProviderError,
         "unexpected error"),
        (ValueError("weird payload"), DataProviderError, "unexpected error"),
        (CurlHTTPError("HTTP Error 404", 0, response=SimpleNamespace(status_code=404)),
         TickerNotFoundError, "no daily price data"),
        (yfe.YFPricesMissingError("TEST", " (1d 2024-01-02 -> 2024-01-09)"), TickerNotFoundError,
         "no daily price data"),
        (yfe.YFTzMissingError("TEST"), TickerNotFoundError, "no daily price data"),
    ],
)
def test_exceptions_are_mapped(fake_yf, error, expected, fragment) -> None:
    fake_yf.error = error
    with pytest.raises(expected, match=fragment) as info:
        _provider().fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert info.value.__cause__ is error
    if expected is DataProviderError:
        assert "synthetic demo mode" in str(info.value)
        assert "never switches automatically" in str(info.value)


def test_loader_with_failing_yfinance_does_not_fall_back(fake_yf, monkeypatch, tmp_path) -> None:
    import src.data.providers as providers_mod

    def _boom(*a, **k):
        raise AssertionError("synthetic fallback used")

    monkeypatch.setattr(providers_mod, "generate_synthetic_ohlcv", _boom)
    fake_yf.error = yfe.YFRateLimitError()
    with pytest.raises(DataProviderError, match="rate-limiting"):
        load_market_data("TEST", "2023-01-01", "2024-01-08", _provider(), min_sessions=3,
                         today=date(2024, 2, 1))


def test_loader_end_to_end_with_fake_yfinance(fake_yf, tmp_path) -> None:
    from src.data.cache import ParquetCache

    cache = ParquetCache(tmp_path)
    clean, meta, report = load_market_data("test", "2023-01-01", "2024-01-08", _provider(),
                                           cache=cache, min_sessions=5, today=date(2024, 2, 1))
    assert meta.provider == "yfinance" and meta.provider_version.startswith("yfinance ")
    assert meta.adjustment == YFINANCE_ADJUSTMENT
    assert (meta.first_date, meta.last_date, meta.n_rows) == ("2024-01-02", "2024-01-08", 5)
    assert report.issues == []
    _, meta2, _ = load_market_data("TEST", "2023-01-01", "2024-01-08", _provider(),
                                   cache=cache, min_sessions=5, today=date(2024, 2, 1))
    assert meta2.from_cache and len(fake_yf.instances) == 1


def test_adjustment_text_explains_convention() -> None:
    text = YFINANCE_ADJUSTMENT
    for fragment in ("back-adjusted", "most recent session", "Adj Close / Close", "revised",
                     "not point-in-time certified", "not literal historical execution prices"):
        assert fragment in text, fragment


# ----------------------------------------------------------------------------- review additions


def test_yfinance_in_memory_response_cache_is_cleared_before_every_download(fake_yf, monkeypatch) -> None:
    # yfinance 1.7 serves past date ranges through YfData.cache_get, an lru_cache living for
    # the whole process. Without clearing it, 'Refresh data' (or a retry after a Yahoo error
    # page) in a long-running app would silently get the OLD response while DataMeta claimed
    # a new download time.
    from yfinance.data import YfData

    assert hasattr(YfData.cache_get, "cache_clear")            # the real API exists in 1.7.0
    events: list[str] = []
    monkeypatch.setattr(YfData.cache_get, "cache_clear", lambda: events.append("clear"))
    original_history = FakeTicker.history

    def recording_history(self, *args, **kwargs):
        events.append("download")
        return original_history(self, *args, **kwargs)

    monkeypatch.setattr(FakeTicker, "history", recording_history)
    provider = _provider()
    provider.fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    provider.fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert events == ["clear", "download", "clear", "download"]


def test_all_rows_of_an_unfinished_day_are_dropped() -> None:
    # Yahoo occasionally returns the live bar twice; both copies must go, not just the last.
    idx = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-08"], name="date")
    frame = pd.DataFrame({"raw_close": [1.0, 2.0, 2.1]}, index=idx)
    out, note = drop_incomplete_session(frame, pd.Timestamp("2024-01-08 11:00", tz=NY))
    assert list(out.index.strftime("%Y-%m-%d")) == ["2024-01-05"] and "2024-01-08" in note
    # after the cutoff, a missing close in EITHER copy means the day is not final
    frame.iloc[1, 0] = np.nan
    out, note = drop_incomplete_session(frame, pd.Timestamp("2024-01-08 20:00", tz=NY))
    assert len(out) == 1 and "final close" in note
    # after the cutoff with finite closes the rows stay (duplicates are quality.py's job)
    frame.iloc[1, 0] = 2.0
    out, note = drop_incomplete_session(frame, pd.Timestamp("2024-01-08 20:00", tz=NY))
    assert len(out) == 3 and note is None


def test_http_server_error_is_not_blamed_on_the_connection(fake_yf) -> None:
    fake_yf.error = CurlHTTPError("HTTP Error 503", 0, response=SimpleNamespace(status_code=503))
    with pytest.raises(DataProviderError) as info:
        _provider().fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    msg = str(info.value)
    assert "HTTP status 503" in msg and "Check the internet connection" not in msg
    assert "never switches automatically" in msg


def test_unexpected_payload_is_wrapped_in_provider_error(fake_yf) -> None:
    raw = yahoo_frame()
    raw.index = pd.Index(["a", "b", "c", "d", "e"], name="Date")   # not dates at all
    fake_yf.result = raw
    with pytest.raises(DataProviderError, match="unexpected format") as info:
        _provider().fetch("TEST", date(2024, 1, 2), date(2024, 1, 8))
    assert info.value.__cause__ is not None


def test_non_us_exchange_keeps_local_session_dates(fake_yf) -> None:
    # Midnight in Tokyo is 15:00 UTC of the PREVIOUS day: a UTC conversion (instead of
    # dropping the time zone) would shift every session back by one date. New York midnight
    # cannot catch that bug because UTC is later than New York, hence this case.
    raw = yahoo_frame()
    raw.index = pd.DatetimeIndex(pd.to_datetime(DATES)).as_unit("s").tz_localize("Asia/Tokyo").rename("Date")
    fake_yf.result = raw
    provider = YFinanceProvider(now=lambda tz: pd.Timestamp("2024-02-01 12:00", tz=tz))
    df = provider.fetch("7203.T", date(2024, 1, 2), date(2024, 1, 8))
    assert list(df.index.strftime("%Y-%m-%d")) == DATES
