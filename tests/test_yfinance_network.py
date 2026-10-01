"""Real Yahoo Finance downloads (skipped unless ``pytest --run-network``).

These tests talk to Yahoo Finance and can fail for reasons outside this code base (rate
limiting, outages, revised data). They check structure and invariants, not exact prices.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.data.cache import ParquetCache
from src.data.errors import DataProviderError, TickerNotFoundError
from src.data.loader import load_market_data
from src.data.providers import YFinanceProvider
from src.data.quality import clean_and_validate

pytestmark = pytest.mark.network

STANDARD = ["open", "high", "low", "close", "volume", "raw_close", "adj_factor", "dividends", "splits"]


def test_download_spy_january_2024() -> None:
    df = YFinanceProvider().fetch("SPY", date(2024, 1, 1), date(2024, 1, 31))
    # January 2024 has 23 weekdays; NYSE was closed on Jan 1 (New Year) and Jan 15 (MLK Day).
    assert len(df) == 21
    assert df.index[0].strftime("%Y-%m-%d") == "2024-01-02"
    assert df.index[-1].strftime("%Y-%m-%d") == "2024-01-31"   # inclusive end
    assert "2024-01-15" not in set(df.index.strftime("%Y-%m-%d"))
    assert list(df.columns) == STANDARD
    assert df.index.tz is None and df.index.name == "date" and df.index.unit == "us"
    assert (df.index == df.index.normalize()).all()
    assert all(dtype == np.float64 for dtype in df.dtypes)
    # SPY traded roughly between $460 and $500 in January 2024 (unadjusted close)
    assert df["raw_close"].between(400, 550).all()
    # No SPY ex-dividend date falls in January 2024, so all January rows share one
    # back-adjustment factor below 1 (later dividends lower earlier prices). Yahoo rounds
    # 'Adj Close', so the ratio is constant only up to ~1e-7 relative rounding noise.
    assert df["adj_factor"].between(0.80, 1.0).all()
    assert df["adj_factor"].max() / df["adj_factor"].min() - 1.0 < 1e-5
    np.testing.assert_allclose(df["close"] / df["raw_close"], df["adj_factor"], rtol=1e-9)
    assert (df["dividends"] == 0).all() and (df["splits"] == 0).all()
    assert (df["volume"] > 0).all()
    clean, report = clean_and_validate(df, "SPY", min_sessions=15)
    assert len(clean) == 21
    assert not report.has_errors()


def test_loader_caches_real_download(tmp_path) -> None:
    cache = ParquetCache(tmp_path)
    provider = YFinanceProvider()
    kwargs = dict(provider=provider, cache=cache, min_sessions=15, today=date(2026, 9, 29))
    # A ~13-month range (load_market_data requires at least MIN_RANGE_DAYS = 92 calendar days).
    clean1, meta1, _ = load_market_data("spy", "2023-01-01", "2024-01-31", **kwargs)
    clean2, meta2, _ = load_market_data("SPY", "2023-01-01", "2024-01-31", **kwargs)
    assert meta1.from_cache is False and meta2.from_cache is True
    assert meta2.retrieved_at == meta1.retrieved_at
    assert meta1.snapshot_hash == meta2.snapshot_hash
    assert meta1.provider_version.startswith("yfinance ")
    # 2023 had 250 NYSE sessions and January 2024 had 21
    assert len(clean1) == len(clean2) == 271
    assert (meta1.first_date, meta1.last_date) == ("2023-01-03", "2024-01-31")


def test_unknown_ticker_raises_ticker_not_found() -> None:
    with pytest.raises(TickerNotFoundError):
        YFinanceProvider().fetch("ZZQXQ9", date(2024, 1, 1), date(2024, 1, 31))


def test_unreachable_network_raises_provider_error() -> None:
    import copy

    import yfinance
    from yfinance.data import YfData

    # Route yfinance through a proxy on a closed local port: the connection is refused.
    # With yfinance's default settings this failure would be swallowed and look like an
    # unknown ticker; the provider must report it as a provider/network error instead.
    # yfinance copies the proxy onto its process-wide session and does NOT clear it when the
    # config goes back to None, so the session's proxies must be restored explicitly -
    # otherwise every later download in this process goes through the dead proxy.
    session = YfData()._session
    previous = yfinance.config.network.proxy
    previous_session_proxies = copy.deepcopy(session.proxies)
    yfinance.config.network.proxy = "http://127.0.0.1:9"
    try:
        with pytest.raises(DataProviderError, match="synthetic demo mode"):
            YFinanceProvider(timeout=10).fetch("MSFT", date(2023, 3, 1), date(2023, 3, 31))
    finally:
        yfinance.config.network.proxy = previous
        session.proxies = previous_session_proxies


def test_second_fetch_of_a_past_range_is_a_real_download() -> None:
    # yfinance serves past ranges through an in-process lru_cache (YfData.cache_get). The
    # provider clears it before each download, so a 'Refresh data' really re-downloads and
    # DataMeta.retrieved_at is truthful. Without the clearing, the second fetch is a cache hit.
    from yfinance.data import YfData

    provider = YFinanceProvider()
    first = provider.fetch("SPY", date(2024, 1, 1), date(2024, 1, 31))
    second = provider.fetch("SPY", date(2024, 1, 1), date(2024, 1, 31))
    assert YfData.cache_get.cache_info().hits == 0
    assert YfData.cache_get.cache_info().misses >= 1           # the request did go out
    np.testing.assert_allclose(second["raw_close"], first["raw_close"])
