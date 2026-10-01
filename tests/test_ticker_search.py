"""``GET /api/tickers/search`` and :mod:`src.api.search` (no network: ``yfinance.Search`` is faked).

Checks: built-in matches first (exact symbol, symbol prefix, then name), Yahoo results filtered
to stocks and ETFs (indices, crypto, mutual funds, currencies, futures and options dropped),
de-duplication by symbol, symbols kept exactly as listed, the call's parameters, the TTL/LRU
cache, the offline fallback with its note (errors, rate limits, the provider lock held by a
download, the cool-down after a failure), the switch that turns the online part off, and
parameter validation (400).
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api import models as M
from src.api import search
from src.api.app import create_app
from src.api.search import OFFLINE_NOTE, TickerSearch
from src.data.universe import TICKER_UNIVERSE
from src.reporting.glance import find_trading_instructions
from src.settings import Settings

QUOTES: list[dict] = [
    {"symbol": "AAPL", "shortname": "Apple Inc.", "longname": "Apple Inc.", "quoteType": "EQUITY",
     "exchange": "NMS", "exchDisp": "NASDAQ"},
    {"symbol": "^NDX", "shortname": "NASDAQ 100", "quoteType": "INDEX", "exchange": "NIM", "exchDisp": "Nasdaq GIDS"},
    {"symbol": "APLE", "shortname": "Apple Hospitality REIT, Inc.", "quoteType": "EQUITY", "exchange": "NYQ",
     "exchDisp": "NYSE"},
    {"symbol": "APPLE-USD", "shortname": "Apple coin", "quoteType": "CRYPTOCURRENCY", "exchange": "CCC",
     "exchDisp": "CCC"},
    {"symbol": "APLFX", "shortname": "Apple Growth Fund", "quoteType": "MUTUALFUND", "exchange": "NAS"},
    {"symbol": "AAPL.MX", "longname": "Apple Inc.", "quoteType": "EQUITY", "exchange": "MEX", "exchDisp": "Mexico",
     "currency": "MXN"},
    {"symbol": "AAPY", "shortname": "Kurv Yield Premium Strategy Apple ETF", "quoteType": "ETF", "exchange": "PCX",
     "exchDisp": "NYSEArca"},
    {"symbol": "APLE", "shortname": "Apple Hospitality REIT (duplicate)", "quoteType": "EQUITY", "exchange": "NYQ"},
    {"symbol": "AAPL250117C00100000", "shortname": "AAPL option", "quoteType": "OPTION", "exchange": "OPR"},
    {"symbol": "EURUSD=X", "shortname": "EUR/USD", "quoteType": "CURRENCY", "exchange": "CCY"},
    {"symbol": "GC=F", "shortname": "Gold", "quoteType": "FUTURE", "exchange": "CMX"},
    {"symbol": "aapl.ba", "shortname": "lower-case symbol", "quoteType": "EQUITY", "exchange": "BUE"},
    {"shortname": "no symbol at all", "quoteType": "EQUITY"},
]
DROPPED = {"^NDX", "APPLE-USD", "APLFX", "AAPL250117C00100000", "EURUSD=X", "GC=F", "aapl.ba", "AAPL.BA"}


class FakeSearch:
    """Stands in for ``yfinance.Search``: records every call and returns ``quotes``."""

    calls: list[dict] = []
    quotes: list[dict] = QUOTES
    error: BaseException | None = None
    delay: float = 0.0
    response: dict | None = None   # when set: Search.response as yfinance 1.7 stores it

    def __init__(self, query, **kwargs) -> None:
        FakeSearch.calls.append({"query": query, **kwargs})
        if FakeSearch.delay:
            time.sleep(FakeSearch.delay)
        if FakeSearch.error is not None:
            raise FakeSearch.error
        if FakeSearch.response is not None:          # a raw answer yfinance parsed without raising
            self.response = FakeSearch.response
            self.quotes = [q for q in FakeSearch.response.get("quotes", []) if "symbol" in q]
            return
        self.quotes = list(FakeSearch.quotes) if FakeSearch.quotes is not None else None
        self.response = {"quotes": self.quotes} if self.quotes is not None else {}


@pytest.fixture
def fake_yahoo(monkeypatch: pytest.MonkeyPatch) -> type[FakeSearch]:
    import yfinance

    FakeSearch.calls = []
    FakeSearch.quotes = QUOTES
    FakeSearch.error = None
    FakeSearch.delay = 0.0
    FakeSearch.response = None
    monkeypatch.setattr(yfinance, "Search", FakeSearch)
    monkeypatch.delenv(search.ONLINE_SEARCH_ENV, raising=False)
    return FakeSearch


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_client(tmp_path, **kwargs) -> tuple[TestClient, TickerSearch]:
    searcher = TickerSearch(**kwargs)
    settings = Settings(cache_dir=tmp_path / "cache", artifact_dir=tmp_path / "artifacts", default_mode="synthetic")
    app = create_app(settings, dist_dir=tmp_path / "no_dist", ticker_search=searcher)
    return TestClient(app), searcher


def get(client: TestClient, **params) -> M.TickerSearchResponse:
    resp = client.get("/api/tickers/search", params=params)
    assert resp.status_code == 200, resp.text
    return M.TickerSearchResponse.model_validate(resp.json())


# ---------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------
def test_builtin_matches_exact_symbol_then_prefix_then_name() -> None:
    names = dict(TICKER_UNIVERSE)
    assert [r.symbol for r in search.builtin_matches("aapl")] == ["AAPL"]
    t = [r.symbol for r in search.builtin_matches("t")]
    assert t[0] == "T"                                    # exact symbol first
    prefix = [s for s in t if s.startswith("T")]
    assert t[:len(prefix)] == prefix and {"TSLA", "TLT", "TXN"} <= set(prefix)
    assert all(s.startswith("T") or "t" in names[s].lower() for s in t)
    assert [r.symbol for r in search.builtin_matches("apple")] == ["AAPL"]  # by company name
    assert [r.symbol for r in search.builtin_matches("brk.b")] == ["BRK-B"]  # a result to pick, never a rewrite
    assert search.builtin_matches("zzzz-nothing") == []
    spy = search.builtin_matches("SPY")[0]
    assert (spy.type, spy.currency, spy.in_builtin_list, spy.exchange) == ("etf", "USD", True, None)
    assert search.builtin_matches("MSFT")[0].type == "stock"


def test_builtin_etfs_are_the_etf_section_of_the_list() -> None:
    etf_like = {s for s, n in TICKER_UNIVERSE if any(w in n for w in ("ETF", "Trust", "Fund", "Shares"))}
    assert etf_like == set(search.BUILTIN_ETFS)
    assert search.BUILTIN_ETFS <= {s for s, _ in TICKER_UNIVERSE}


def test_quotes_are_filtered_to_stocks_and_etfs_and_never_rewritten() -> None:
    kept = [search.quote_result(q) for q in QUOTES]
    symbols = [r.symbol for r in kept if r is not None]
    assert symbols == ["AAPL", "APLE", "AAPL.MX", "AAPY", "APLE"]
    assert not DROPPED & set(symbols)
    by_symbol = {r.symbol: r for r in kept if r is not None}
    assert (by_symbol["AAPY"].type, by_symbol["AAPL"].type) == ("etf", "stock")
    assert by_symbol["AAPL"].exchange == "NASDAQ" and by_symbol["AAPL"].in_builtin_list
    assert by_symbol["AAPL.MX"].name == "Apple Inc." and by_symbol["AAPL.MX"].currency == "MXN"  # longname fallback
    assert not by_symbol["AAPL.MX"].in_builtin_list
    for symbol in ("M&M.NS", "RELIANCE.NS", "TATAMOTORS.NS", "VOD.L", "7203.T", "BRK-B"):
        r = search.quote_result({"symbol": symbol, "quoteType": "EQUITY", "exchange": "X"})
        assert r is not None and r.symbol == symbol and r.exchange == "X"
    assert search.quote_result({"symbol": "ABCDEFGHIJKLMNOP", "quoteType": "EQUITY"}) is None  # 16 characters
    assert search.quote_result({"symbol": "SPY", "quoteType": "etf"}).type == "etf"


def test_clean_query_and_limits() -> None:
    assert search.clean_query("  apple   inc ") == "apple inc"
    for bad in ("", "   ", None, "x" * 41):
        with pytest.raises(search.SearchQueryError):
            search.clean_query(bad)
    assert search.clean_query("x" * 40) == "x" * 40
    assert search.query_key("Apple") == search.query_key("APPLE")


def test_merge_keeps_builtin_first_and_one_entry_per_symbol() -> None:
    builtin = search.builtin_matches("apple")
    online = [r for r in (search.quote_result(q) for q in QUOTES) if r is not None]
    merged = search.merge_results(builtin, online, 10)
    assert [r.symbol for r in merged] == ["AAPL", "APLE", "AAPL.MX", "AAPY"]
    assert merged[0].in_builtin_list and merged[0].exchange == "NASDAQ" and merged[0].currency == "USD"
    assert merged[1].name == "Apple Hospitality REIT, Inc."  # first occurrence kept
    assert [r.symbol for r in search.merge_results(builtin, online, 2)] == ["AAPL", "APLE"]


def test_online_switch_from_the_environment() -> None:
    assert search.online_search_enabled({}) is True
    for off in ("0", "false", "OFF", " no "):
        assert search.online_search_enabled({search.ONLINE_SEARCH_ENV: off}) is False
    assert search.online_search_enabled({search.ONLINE_SEARCH_ENV: "1"}) is True


# ---------------------------------------------------------------------------------------
# The endpoint
# ---------------------------------------------------------------------------------------
def test_search_builtin_first_then_yahoo_filtered_and_deduplicated(tmp_path, fake_yahoo) -> None:
    client, searcher = make_client(tmp_path)
    body = get(client, q=" Apple ")
    assert body.query == "Apple"
    assert [r.symbol for r in body.results] == ["AAPL", "APLE", "AAPL.MX", "AAPY"]
    assert body.source == "mixed" and body.note is None
    assert [r.in_builtin_list for r in body.results] == [True, False, False, False]
    assert [r.type for r in body.results] == ["stock", "stock", "stock", "etf"]
    call = fake_yahoo.calls[-1]
    assert call["query"] == "Apple"
    assert (call["max_results"], call["news_count"], call["lists_count"], call["recommended"]) == (10, 0, 0, 0)
    assert call["include_cb"] is False and call["raise_errors"] is False
    assert 0 < call["timeout"] <= 10
    only_yahoo = get(client, q="vodafone", limit=5)
    assert only_yahoo.source == "yahoo" and fake_yahoo.calls[-1]["max_results"] == 5
    assert len(only_yahoo.results) <= 5
    for r in body.results:
        assert not find_trading_instructions(r.name)


def test_results_are_cached_per_normalised_query(tmp_path, fake_yahoo) -> None:
    clock = Clock()
    client, searcher = make_client(tmp_path, clock=clock)
    first = get(client, q="apple")
    again = get(client, q="  APPLE ")
    assert len(fake_yahoo.calls) == 1 and again.results == first.results and searcher.cache_len() == 1
    get(client, q="apple", limit=4)                  # a different limit is a different request
    assert len(fake_yahoo.calls) == 2
    clock.now += search.CACHE_TTL_S + 1              # expired
    get(client, q="apple")
    assert len(fake_yahoo.calls) == 3


def test_cache_is_a_bounded_lru(fake_yahoo) -> None:
    searcher = TickerSearch(cache_size=2, enabled=True)
    for q in ("vodafone", "toyota", "reliance"):
        searcher.search(q)
    assert searcher.cache_len() == 2
    searcher.search("vodafone")                      # evicted first, so asked again
    assert len(fake_yahoo.calls) == 4


def test_builtin_matches_that_fill_the_limit_skip_yahoo(tmp_path, fake_yahoo) -> None:
    client, _ = make_client(tmp_path)
    body = get(client, q="a", limit=3)
    assert len(body.results) == 3 and all(r.in_builtin_list for r in body.results)
    assert body.source == "builtin" and body.note is None and fake_yahoo.calls == []


@pytest.mark.parametrize("error", [ConnectionError("network down"), TimeoutError("read timed out"),
                                   type("YFRateLimitError", (Exception,), {})("Too Many Requests")])
def test_failures_fall_back_to_the_builtin_list_with_a_note(tmp_path, fake_yahoo, error) -> None:
    clock = Clock()
    client, _ = make_client(tmp_path, clock=clock)
    fake_yahoo.error = error
    body = get(client, q="apple")
    assert body.source == "builtin" and body.note == OFFLINE_NOTE
    assert [r.symbol for r in body.results] == ["AAPL"]
    assert "You can still type any symbol" in body.note
    # Cool-down: the provider is not asked again for a while, even though it would work now.
    fake_yahoo.error = None
    assert get(client, q="vodafone").note == OFFLINE_NOTE and len(fake_yahoo.calls) == 1
    clock.now += search.FAILURE_COOLDOWN_S + 1
    assert get(client, q="vodafone").source == "yahoo" and len(fake_yahoo.calls) == 2


def test_failures_are_not_cached(fake_yahoo) -> None:
    searcher = TickerSearch(cooldown_s=0.0, enabled=True)
    fake_yahoo.error = ConnectionError("down")
    assert searcher.search("apple").note == OFFLINE_NOTE
    fake_yahoo.error = None
    assert searcher.search("apple").source == "mixed" and len(fake_yahoo.calls) == 2


def test_a_malformed_answer_counts_as_unavailable(fake_yahoo) -> None:
    fake_yahoo.quotes = None  # type: ignore[assignment]
    body = TickerSearch(enabled=True).search("apple")
    assert body.source == "builtin" and body.note == OFFLINE_NOTE


@pytest.mark.parametrize("response", [
    {},                                                               # body was not JSON: yfinance stores {}
    {"finance": {"result": None, "error": {"code": "Too Many Requests", "description": "Rate limited"}}},
    {"quotes": None},
])
def test_a_swallowed_yahoo_failure_is_not_an_empty_answer(fake_yahoo, response) -> None:
    """yfinance 1.7 hides some failures and reports quotes == []: they take the offline path (built-in list,
    the note, the cool-down) and nothing is cached, instead of a silent 'no matches'."""
    fake_yahoo.response = response
    clock = Clock()
    searcher = TickerSearch(enabled=True, clock=clock, cooldown_s=30.0)
    body = searcher.search("zzqx")                                    # no built-in match
    assert body.source == "builtin" and body.note == OFFLINE_NOTE and body.results == []
    assert searcher.cache_len() == 0
    searcher.search("zzqy")
    assert len(fake_yahoo.calls) == 1                                 # resting after the failure


def test_a_genuine_answer_without_matches_is_cached(fake_yahoo) -> None:
    fake_yahoo.response = {"quotes": [], "news": []}
    searcher = TickerSearch(enabled=True)
    body = searcher.search("zzqx")
    assert body.source == "yahoo" and body.note is None and body.results == []
    assert searcher.cache_len() == 1


@pytest.mark.parametrize(("short", "long", "expected"), [
    ("Circle Internet Group Inc.    R", "Circle Internet Group, Inc.", "Circle Internet Group, Inc."),
    ("Vanguard Total International St", "Vanguard Total International Stock Index Fund ETF Shares",
     "Vanguard Total International Stock Index Fund ETF Shares"),
    ("Apple Inc.", "Apple Inc.", "Apple Inc."),
    ("  Toyota  Motor   Corp ", None, "Toyota Motor Corp"),
    (None, "Kurv Yield Premium Strategy Apple ETF", "Kurv Yield Premium Strategy Apple ETF"),
])
def test_result_names_are_unpadded_and_not_cut(short, long, expected) -> None:
    quote = {"symbol": "ET9.DE", "quoteType": "EQUITY", "shortname": short, "longname": long}
    assert search.quote_result(quote).name == expected
    assert search.display_name(short, long) == expected


def test_a_busy_provider_lock_never_blocks_the_search(tmp_path, fake_yahoo) -> None:
    """A download holds the provider lock: the search waits at most lock_timeout_s, then answers offline."""
    from src.data import providers

    client, searcher = make_client(tmp_path, lock_timeout_s=0.2)
    assert search.provider_lock() is providers._YF_LOCK
    assert providers._YF_LOCK.acquire(timeout=5)
    try:
        t0 = time.monotonic()
        body = get(client, q="apple")
        elapsed = time.monotonic() - t0
    finally:
        providers._YF_LOCK.release()
    assert body.source == "builtin" and body.note == OFFLINE_NOTE and fake_yahoo.calls == []
    assert 0.15 <= elapsed < 3.0
    assert get(client, q="apple").source == "mixed"  # the lock is free again (no cool-down after a busy lock)


def test_the_search_holds_the_provider_lock_while_asking_yahoo(fake_yahoo) -> None:
    lock = threading.Lock()
    seen: list[bool] = []

    def fetch(query, limit, timeout):
        seen.append(lock.locked())
        return QUOTES

    TickerSearch(fetch=fetch, lock=lock, enabled=True).search("apple")
    assert seen == [True] and not lock.locked()


def test_online_search_can_be_turned_off(tmp_path, fake_yahoo, monkeypatch) -> None:
    monkeypatch.setenv(search.ONLINE_SEARCH_ENV, "0")
    client, searcher = make_client(tmp_path)
    assert searcher.enabled is False
    body = get(client, q="apple")
    assert body.source == "builtin" and body.note == search.DISABLED_NOTE and fake_yahoo.calls == []


@pytest.mark.parametrize("params", [{}, {"q": ""}, {"q": "   "}, {"q": "x" * 41}, {"q": "x" * 201},
                                    {"q": "apple", "limit": 0}, {"q": "apple", "limit": 21},
                                    {"q": "apple", "limit": "ten"}])
def test_bad_parameters_are_400(tmp_path, fake_yahoo, params) -> None:
    client, _ = make_client(tmp_path)
    resp = client.get("/api/tickers/search", params=params)
    assert resp.status_code == 400, resp.text
    body = M.ApiError.model_validate(resp.json())
    assert body.status == 400 and body.error.kind == "error" and body.error.text
    assert fake_yahoo.calls == []


def test_search_is_documented_in_openapi(tmp_path) -> None:
    client, _ = make_client(tmp_path)
    spec = client.get("/openapi.json").json()
    op = spec["paths"]["/api/tickers/search"]["get"]
    assert {p["name"] for p in op["parameters"]} == {"q", "limit"}
    assert "TickerSearchResponse" in str(op["responses"]["200"])


def test_default_fetch_passes_the_documented_arguments(fake_yahoo) -> None:
    quotes = search.yahoo_quotes("toyota", 7, timeout=4.0)
    assert quotes == [q for q in QUOTES]
    call = fake_yahoo.calls[-1]
    assert call == {"query": "toyota", "max_results": 7, "news_count": 0, "lists_count": 0, "recommended": 0,
                    "include_cb": False, "raise_errors": False, "timeout": 4.0}


def test_concurrent_searches_are_safe(fake_yahoo) -> None:
    fake_yahoo.delay = 0.01
    searcher = TickerSearch(enabled=True)
    out: list = []
    threads = [threading.Thread(target=lambda q=q: out.append(searcher.search(q)))
               for q in ("apple", "toyota", "vodafone", "apple")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(out) == 4 and all(isinstance(b, M.TickerSearchResponse) for b in out)
    assert all(b.note is None for b in out)


def test_response_models_mirror_the_contract() -> None:
    assert list(M.TickerSearchResult.model_fields) == ["symbol", "name", "type", "exchange", "currency",
                                                        "in_builtin_list"]
    assert list(M.TickerSearchResponse.model_fields) == ["query", "results", "source", "note"]
    with pytest.raises(Exception):
        M.TickerSearchResult(symbol="X", name="X", type="index", exchange=None, currency=None, in_builtin_list=False)
    ns = SimpleNamespace(symbol="X")
    assert search.analysable_symbol(ns.symbol) == "X" and search.analysable_symbol(None) is None
