"""Provider metadata (currency, exchange, instrument type, time zone, trading period).

* parsing of yfinance's ``Ticker.history_metadata`` (raw Unix-second and formatted timestamp
  forms, fall-backs, malformed values, and never touching the lazily loaded ``tradingPeriods``);
* the Yahoo adapter attaches it to the frame and uses the reported regular trading period for
  the unfinished-bar rule (checked in Tokyo, where the New York-style 16:30 rule is wrong), with
  the 16:30 rule as the fall-back when metadata are missing;
* the loader records it in ``DataMeta`` and the cache metadata JSON; a cache entry without a
  ``currency`` key is a miss (downloaded again once), and the old copy is still used, with a
  note, if that download fails.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator, Mapping
from datetime import date

import numpy as np
import pandas as pd
import pytest
import yfinance
from yfinance.utils import format_history_metadata

from src.data.cache import ParquetCache
from src.data.errors import DataProviderError
from src.data.loader import DataMeta, load_market_data
from src.data.providers import (
    FINAL_CLOSE_GRACE,
    PROVIDER_METADATA_KEYS,
    ROLLOVER_MAX_GAP_DAYS,
    MarketDataProvider,
    SyntheticProvider,
    YFinanceProvider,
    drop_incomplete_session,
    drop_unfinished_bar,
    parse_history_metadata,
    trading_period,
)
from tests.conftest import make_price_frame

TOKYO = "Asia/Tokyo"
LONDON = "Europe/London"
DATES = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]


def _unix(text: str, tz: str) -> int:
    return int(pd.Timestamp(text, tz=tz).timestamp())


def raw_metadata(tz: str = LONDON, currency: str | None = "GBp", day: str = "2024-01-08",
                 start: str = "08:00", end: str = "16:30") -> dict:
    """yfinance's history metadata as the chart API returns it (before formatting)."""
    md = {
        "currency": currency, "symbol": "VOD.L", "exchangeName": "LSE", "fullExchangeName": "LSE",
        "instrumentType": "EQUITY", "firstTradeDate": 504939600, "regularMarketTime": 1704729600,
        "gmtoffset": 0, "timezone": "GMT", "exchangeTimezoneName": tz,
        "currentTradingPeriod": {
            "pre": {"timezone": "GMT", "start": _unix(f"{day} 05:05", tz), "end": _unix(f"{day} {start}", tz),
                    "gmtoffset": 0},
            "regular": {"timezone": "GMT", "start": _unix(f"{day} {start}", tz), "end": _unix(f"{day} {end}", tz),
                        "gmtoffset": 0},
            "post": {"timezone": "GMT", "start": _unix(f"{day} {end}", tz), "end": _unix(f"{day} 17:15", tz),
                     "gmtoffset": 0},
        },
        "dataGranularity": "1d", "range": "",
    }
    if currency is None:
        del md["currency"]
    return md


class LazyMetadata(Mapping):
    """Mimics yfinance's HistoryMetadata: reading 'tradingPeriods' (or iterating) would hit the network."""

    def __init__(self, data: dict) -> None:
        self._data = data

    def __getitem__(self, key: str):
        if key == "tradingPeriods":
            raise AssertionError("tradingPeriods must not be read (it triggers an extra download)")
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        raise AssertionError("the metadata mapping must not be iterated")

    def __len__(self) -> int:
        return len(self._data) + 1


# ----------------------------------------------------------------------------- parsing


def test_parse_raw_history_metadata() -> None:
    md = parse_history_metadata(raw_metadata())
    assert set(md) == set(PROVIDER_METADATA_KEYS)
    assert md["currency"] == "GBp"                      # exactly as reported (pence), never "GBP"
    assert md["exchange"] == "LSE" and md["instrument_type"] == "EQUITY"
    assert md["exchange_timezone"] == LONDON
    assert md["trading_period_start"] == "2024-01-08T08:00:00+00:00"
    assert md["trading_period_end"] == "2024-01-08T16:30:00+00:00"


def test_parse_formatted_history_metadata_matches_raw() -> None:
    # yfinance formats the metadata in place (Unix seconds -> tz-aware Timestamps)
    formatted = format_history_metadata(copy.deepcopy(raw_metadata(tz=TOKYO, day="2024-01-08",
                                                                     start="09:00", end="15:30")))
    assert isinstance(formatted["currentTradingPeriod"]["regular"]["start"], pd.Timestamp)
    md = parse_history_metadata(formatted)
    assert md == parse_history_metadata(raw_metadata(tz=TOKYO, start="09:00", end="15:30"))
    assert md["trading_period_start"] == "2024-01-08T09:00:00+09:00"
    assert md["trading_period_end"] == "2024-01-08T15:30:00+09:00"
    start, end = trading_period(md)
    assert (start.hour, end.hour, end.minute, str(end.tz)) == (9, 15, 30, TOKYO)


def test_parse_never_reads_lazy_trading_periods() -> None:
    md = parse_history_metadata(LazyMetadata(raw_metadata()))
    assert md["currency"] == "GBp" and md["trading_period_end"] is not None


@pytest.mark.parametrize("md", [None, {}, "not a mapping", 42])
def test_parse_missing_metadata_gives_none(md) -> None:
    assert parse_history_metadata(md) == {k: None for k in PROVIDER_METADATA_KEYS}


def test_parse_fallbacks_and_malformed_values() -> None:
    md = raw_metadata()
    del md["fullExchangeName"]                            # falls back to exchangeName
    md["instrumentType"] = "  "                           # blank -> None
    md["exchangeTimezoneName"] = "Mars/Olympus_Mons"      # unknown zone -> None
    md["currentTradingPeriod"]["regular"]["end"] = md["currentTradingPeriod"]["regular"]["start"]  # empty
    out = parse_history_metadata(md)
    assert out["exchange"] == "LSE" and out["instrument_type"] is None
    assert out["exchange_timezone"] is None
    assert out["trading_period_start"] is None and out["trading_period_end"] is None
    assert parse_history_metadata(raw_metadata(currency=None))["currency"] is None
    assert parse_history_metadata({"currency": "USD", "currentTradingPeriod": "garbage"})["currency"] == "USD"
    assert trading_period({"trading_period_start": None, "trading_period_end": "2024-01-08T16:30:00+00:00"}) is None


# ----------------------------------------------------------------------------- unfinished bar


def _bars(tz: str = TOKYO, closes: list[float] | None = None) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(DATES)).as_unit("s").tz_localize(tz).rename("Date")
    c = closes or [100.0, 101.0, 102.0, 101.0, 100.5]
    return pd.DataFrame({
        "Open": c, "High": [x * 1.01 for x in c], "Low": [x * 0.99 for x in c], "Close": c, "Adj Close": c,
        "Volume": [1_000_000] * 5, "Dividends": [0.0] * 5, "Stock Splits": [0.0] * 5,
    }, index=idx)


class MetaTicker:
    """Stand-in for ``yfinance.Ticker`` with ``history_metadata`` (formatted, like yfinance 1.7)."""

    result: pd.DataFrame | None = None
    metadata: object = None
    metadata_error: BaseException | None = None
    instances: list["MetaTicker"] = []

    def __init__(self, symbol: str, *args, **kwargs) -> None:
        self.symbol = symbol
        MetaTicker.instances.append(self)

    def history(self, *args, **kwargs) -> pd.DataFrame:
        return MetaTicker.result.copy()

    @property
    def history_metadata(self):
        if MetaTicker.metadata_error is not None:
            raise MetaTicker.metadata_error
        return MetaTicker.metadata


@pytest.fixture
def meta_yf(monkeypatch):
    MetaTicker.result = _bars()
    MetaTicker.metadata = format_history_metadata(raw_metadata(tz=TOKYO, currency="JPY", start="09:00",
                                                               end="15:30"))
    MetaTicker.metadata_error = None
    MetaTicker.instances = []
    monkeypatch.setattr(yfinance, "Ticker", MetaTicker)
    return MetaTicker


def _provider(now: str) -> YFinanceProvider:
    return YFinanceProvider(now=lambda tz: pd.Timestamp(now, tz=tz))


def test_provider_attaches_metadata(meta_yf) -> None:
    df = _provider("2024-01-09 10:00").fetch("7203.T", date(2024, 1, 2), date(2024, 1, 8))
    md = df.attrs["provider_metadata"]
    assert md["currency"] == "JPY" and md["exchange_timezone"] == TOKYO
    assert md["trading_period_end"] == "2024-01-08T15:30:00+09:00"
    assert [t.symbol for t in meta_yf.instances] == ["7203.T"]          # one Ticker, never rewritten


def test_unfinished_tokyo_session_is_dropped_before_its_close(meta_yf) -> None:
    df = _provider("2024-01-08 14:00").fetch("7203.T", date(2024, 1, 2), date(2024, 1, 8))
    assert df.index[-1] == pd.Timestamp("2024-01-05")
    note = " ".join(df.attrs["notes"])
    assert "Excluded the bar for 2024-01-08" in note and "had not closed" in note and "15:30" in note


def test_finished_tokyo_session_is_kept_where_the_new_york_rule_would_drop_it(meta_yf) -> None:
    # 16:00 in Tokyo: the exchange closed at 15:30, so the bar is final. The fallback rule (16:30
    # local cutoff) would wrongly exclude it -- the metadata rule decides.
    df = _provider("2024-01-08 16:00").fetch("7203.T", date(2024, 1, 2), date(2024, 1, 8))
    assert df.index[-1] == pd.Timestamp("2024-01-08") and len(df) == 5
    assert not any("Excluded" in n for n in df.attrs["notes"])
    fallback, note = drop_incomplete_session(df, pd.Timestamp("2024-01-08 16:00", tz=TOKYO))
    assert len(fallback) == 4 and note is not None


def test_finished_session_without_final_close_is_dropped(meta_yf) -> None:
    bars = _bars()
    bars.iloc[-1, bars.columns.get_loc("Close")] = np.nan
    bars.iloc[-1, bars.columns.get_loc("Adj Close")] = np.nan
    meta_yf.result = bars
    df = _provider("2024-01-08 18:00").fetch("7203.T", date(2024, 1, 2), date(2024, 1, 8))
    assert df.index[-1] == pd.Timestamp("2024-01-05")
    assert any("final close" in n for n in df.attrs["notes"])


def test_period_of_another_day_leaves_the_last_bar_alone(meta_yf) -> None:
    # e.g. over a weekend Yahoo may already report the next session's period
    meta_yf.metadata = raw_metadata(tz=TOKYO, currency="JPY", day="2024-01-09", start="09:00", end="15:30")
    df = _provider("2024-01-09 08:00").fetch("7203.T", date(2024, 1, 2), date(2024, 1, 8))
    assert df.index[-1] == pd.Timestamp("2024-01-08") and len(df) == 5


def test_missing_metadata_falls_back_to_the_1630_rule(meta_yf) -> None:
    meta_yf.metadata_error = RuntimeError("metadata unavailable")
    df = _provider("2024-01-08 16:00").fetch("7203.T", date(2024, 1, 2), date(2024, 1, 8))
    assert df.index[-1] == pd.Timestamp("2024-01-05")                   # 16:00 < 16:30 local
    assert df.attrs["provider_metadata"] == {k: None for k in PROVIDER_METADATA_KEYS}
    meta_yf.metadata_error = None
    meta_yf.metadata = None
    df2 = _provider("2024-01-08 17:00").fetch("7203.T", date(2024, 1, 2), date(2024, 1, 8))
    assert df2.index[-1] == pd.Timestamp("2024-01-08")


def test_drop_unfinished_bar_unit() -> None:
    frame = pd.DataFrame({"raw_close": [1.0, 2.0, 2.1]},
                         index=pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-08"], name="date"))
    start = pd.Timestamp("2024-01-08 08:00", tz=LONDON)
    end = pd.Timestamp("2024-01-08 16:30", tz=LONDON)
    # 'now' may be in any zone: 11:00 in New York is 16:00 in London (before the close)
    out, note = drop_unfinished_bar(frame, pd.Timestamp("2024-01-08 11:00", tz="America/New_York"), start, end)
    assert list(out.index.strftime("%Y-%m-%d")) == ["2024-01-05"] and "2024-01-08" in note
    # the session has ended, but final closes are only taken FINAL_CLOSE_GRACE (30 min) after it
    out, note = drop_unfinished_bar(frame, pd.Timestamp("2024-01-08 16:30", tz=LONDON), start, end)
    assert len(out) == 1 and "final closes are taken 30 minutes after it" in note
    out, note = drop_unfinished_bar(frame, pd.Timestamp("2024-01-08 17:00", tz=LONDON), start, end)
    assert len(out) == 3 and note is None
    with pytest.raises(ValueError):
        drop_unfinished_bar(frame, pd.Timestamp("2024-01-08 12:00"), start, end)


@pytest.mark.parametrize(("minutes_after_end", "kept"), [(1, False), (5, False), (29, False), (30, True), (31, True)])
def test_final_close_grace_after_the_regular_session(minutes_after_end: int, kept: bool) -> None:
    """A US bar is not final at 16:01-16:29 ET (closing prints may still change it); from 16:30 it is,
    the same 30-minute margin as the fallback rule (16:30 against the 16:00 close)."""
    assert FINAL_CLOSE_GRACE == pd.Timedelta(minutes=30)
    ny = "America/New_York"
    frame = pd.DataFrame({"raw_close": [100.0, 101.0]},
                         index=pd.DatetimeIndex(["2026-09-29", "2026-09-30"], name="date"))
    start, end = pd.Timestamp("2026-09-30 09:30", tz=ny), pd.Timestamp("2026-09-30 16:00", tz=ny)
    out, note = drop_unfinished_bar(frame, end + pd.Timedelta(minutes=minutes_after_end), start, end)
    assert (len(out) == 2) is kept
    assert (note is None) is kept
    if not kept:
        assert "Excluded the bar for 2026-09-30" in note and "16:00" in note


def test_unfinished_previous_bar_is_dropped_after_the_period_rolls_over() -> None:
    """At 01:10 London time the provider's current period is already the next day's, while the
    previous session's bar still has no prices: it is excluded with the provider note (not left for
    quality cleaning, which would wrongly speak of a 'next available session')."""
    frame = pd.DataFrame({"raw_close": [100.0, 101.0, np.nan], "volume": [1e6, 1e6, 5e5]},
                         index=pd.DatetimeIndex(["2026-09-28", "2026-09-29", "2026-09-30"], name="date"))
    start = pd.Timestamp("2026-10-01 08:00", tz=LONDON)
    end = pd.Timestamp("2026-10-01 16:30", tz=LONDON)
    now = pd.Timestamp("2026-10-01 01:10", tz=LONDON)
    out, note = drop_unfinished_bar(frame, now, start, end)
    assert list(out.index.strftime("%Y-%m-%d")) == ["2026-09-28", "2026-09-29"]
    assert "Excluded the bar for 2026-09-30" in note and "had not yet published its final close" in note
    # a finite last bar is final and stays
    fin = frame.fillna(102.0)
    out, note = drop_unfinished_bar(fin, now, start, end)
    assert len(out) == 3 and note is None
    # a missing close long before the current period is a data gap for quality cleaning, not an unfinished bar
    old = frame.set_axis(pd.DatetimeIndex(["2026-09-18", "2026-09-21", "2026-09-22"], name="date"))
    out, note = drop_unfinished_bar(old, now, start, end)
    assert len(out) == 3 and note is None
    assert ROLLOVER_MAX_GAP_DAYS == 5


# ----------------------------------------------------------------------------- loader + cache


def _london(meta_yf) -> None:
    meta_yf.result = _bars(tz=LONDON)
    meta_yf.metadata = format_history_metadata(raw_metadata())


def _load(cache, provider=None, ticker="VOD.L", refresh=False):
    return load_market_data(ticker, "2023-01-01", "2024-01-08", provider or _provider("2024-02-01 12:00"),
                            cache=cache, refresh=refresh, min_sessions=5, today=date(2024, 2, 1))


def test_metadata_in_data_meta_and_cache_round_trip(meta_yf, tmp_path) -> None:
    _london(meta_yf)
    cache = ParquetCache(tmp_path)
    _, meta, _ = _load(cache)
    assert not meta.from_cache
    assert (meta.currency, meta.exchange, meta.instrument_type, meta.exchange_timezone) == \
        ("GBp", "LSE", "EQUITY", LONDON)
    assert meta.trading_period_start == "2024-01-08T08:00:00+00:00"
    assert meta.trading_period_end == "2024-01-08T16:30:00+00:00"
    d = meta.to_dict()
    assert d["currency"] == "GBp" and d["exchange"] == "LSE"
    stored = json.loads(cache.paths("yfinance", "VOD.L", date(2023, 1, 1), date(2024, 1, 8))[1].read_text())
    assert {k: stored[k] for k in PROVIDER_METADATA_KEYS} == {k: getattr(meta, k) for k in PROVIDER_METADATA_KEYS}
    # the cache hit returns the same metadata without another download
    _, meta2, _ = _load(cache)
    assert meta2.from_cache and len(meta_yf.instances) == 1
    assert {k: getattr(meta2, k) for k in PROVIDER_METADATA_KEYS} == {k: getattr(meta, k) for k in PROVIDER_METADATA_KEYS}


def test_cache_entry_without_currency_is_downloaded_again_once(meta_yf, tmp_path) -> None:
    _london(meta_yf)
    cache = ParquetCache(tmp_path)
    _load(cache)
    json_path = cache.paths("yfinance", "VOD.L", date(2023, 1, 1), date(2024, 1, 8))[1]
    legacy = json.loads(json_path.read_text())
    for key in PROVIDER_METADATA_KEYS:          # an entry written before metadata were recorded
        del legacy[key]
    json_path.write_text(json.dumps(legacy))
    assert cache.load("yfinance", "VOD.L", date(2023, 1, 1), date(2024, 1, 8)) is not None   # still valid

    _, meta, _ = _load(cache)
    assert not meta.from_cache and meta.currency == "GBp" and len(meta_yf.instances) == 2
    assert json.loads(json_path.read_text())["currency"] == "GBp"      # the entry now carries it
    _, meta3, _ = _load(cache)
    assert meta3.from_cache and len(meta_yf.instances) == 2             # once only


def test_legacy_entry_is_used_with_a_note_when_the_new_download_fails(meta_yf, tmp_path) -> None:
    _london(meta_yf)
    cache = ParquetCache(tmp_path)
    _load(cache)
    json_path = cache.paths("yfinance", "VOD.L", date(2023, 1, 1), date(2024, 1, 8))[1]
    legacy = {k: v for k, v in json.loads(json_path.read_text()).items() if k not in PROVIDER_METADATA_KEYS}
    json_path.write_text(json.dumps(legacy))

    class Offline(YFinanceProvider):
        def fetch(self, ticker, start, end):
            raise DataProviderError("Could not reach Yahoo Finance (offline).")

    clean, meta, _ = _load(cache, provider=Offline())
    assert meta.from_cache and meta.currency is None and len(clean) == 5
    assert any("listing currency is unknown" in n for n in meta.notes)
    assert "currency" not in json.loads(json_path.read_text())         # left for the next attempt
    # without a cached copy the failure is raised as before (no substitute data)
    with pytest.raises(DataProviderError):
        _load(ParquetCache(tmp_path / "empty"), provider=Offline())


def test_provider_without_metadata_stores_null_currency_and_hits(tmp_path) -> None:
    class Plain(MarketDataProvider):
        name = "plainprov"
        calls = 0

        def fetch(self, ticker, start, end):
            Plain.calls += 1
            f = make_price_frame(n=300, start="2020-01-01", seed=3)
            f.attrs["notes"] = []
            return f

    cache = ParquetCache(tmp_path)
    kwargs = dict(cache=cache, min_sessions=63, today=date(2026, 9, 29))
    _, meta, _ = load_market_data("TICK", "2020-01-01", "2026-09-29", Plain(), **kwargs)
    assert meta.currency is None and not any("currency" in n for n in meta.notes)
    stored = json.loads(cache.paths("plainprov", "TICK", date(2020, 1, 1), date(2026, 9, 29))[1].read_text())
    assert "currency" in stored and stored["currency"] is None
    _, meta2, _ = load_market_data("TICK", "2020-01-01", "2026-09-29", Plain(), **kwargs)
    assert meta2.from_cache and Plain.calls == 1                       # null currency is not a miss


def test_missing_currency_from_yahoo_is_noted(meta_yf, tmp_path) -> None:
    meta_yf.result = _bars(tz=LONDON)
    meta_yf.metadata = raw_metadata(currency=None)
    _, meta, _ = _load(ParquetCache(tmp_path))
    assert meta.currency is None
    assert any("did not report the listing currency" in n for n in meta.notes)


def test_synthetic_data_have_no_currency() -> None:
    _, meta, _ = load_market_data("SPY", "2024-01-01", "2025-06-30", SyntheticProvider(7), min_sessions=63,
                                  today=date(2026, 9, 29))
    assert meta.is_synthetic and all(getattr(meta, k) is None for k in PROVIDER_METADATA_KEYS)


def test_ampersand_ticker_round_trips_through_the_cache(meta_yf, tmp_path) -> None:
    _london(meta_yf)
    meta_yf.metadata = format_history_metadata(raw_metadata(tz="Asia/Kolkata", currency="INR", start="09:15",
                                                            end="15:30"))
    cache = ParquetCache(tmp_path)
    _, meta, _ = _load(cache, ticker="m&m.ns")
    assert meta.ticker == "M&M.NS" and meta.currency == "INR"
    assert [t.symbol for t in meta_yf.instances] == ["M&M.NS"]           # never rewritten
    stored = json.loads(cache.paths("yfinance", "M&M.NS", date(2023, 1, 1), date(2024, 1, 8))[1].read_text())
    assert stored["ticker"] == "M&M.NS"
    _, meta2, _ = _load(cache, ticker="M&M.NS")
    assert meta2.from_cache and meta2.currency == "INR"


def test_data_meta_defaults_keep_old_constructor_calls_working() -> None:
    meta = DataMeta("SPY", "p", "v", False, "t", "a", "b", "c", "d", 1, "adj", "h", False)
    assert all(getattr(meta, k) is None for k in PROVIDER_METADATA_KEYS)


# ----------------------------------------------------------------------------- network


@pytest.mark.network
def test_real_london_listing_reports_pence(tmp_path) -> None:
    clean, meta, _ = load_market_data("VOD.L", "2025-01-01", "2026-09-29", YFinanceProvider(),
                                      cache=ParquetCache(tmp_path), min_sessions=63, today=date(2026, 9, 29))
    assert meta.currency == "GBp"
    assert meta.exchange_timezone == LONDON
    assert meta.instrument_type == "EQUITY"
    assert meta.exchange is not None and ("LSE" in meta.exchange.upper() or "LONDON" in meta.exchange.upper())
    assert meta.trading_period_start is not None and meta.trading_period_end is not None
    assert len(clean) > 300
