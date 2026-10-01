"""Symbol search for ``GET /api/tickers/search?q=&limit=``: any stock or ETF by name or symbol.

Order and sources
-----------------
1. **Built-in list** (:data:`src.data.universe.TICKER_UNIVERSE`, offline, instant): exact symbol,
   then symbol prefix, then company-name substring (case-insensitive; ``.`` and ``-`` are treated
   alike in symbols, so ``brk.b`` finds ``BRK-B`` as a result the user may pick, never as an
   automatic substitution).
2. **Yahoo Finance search** (``yfinance.Search``, online, optional) for everything else, filtered
   to ``quoteType`` ``EQUITY`` (-> ``"stock"``) and ``ETF`` (-> ``"etf"``): indices, mutual funds,
   crypto, currencies, futures and options are dropped. Symbols are kept exactly as Yahoo lists
   them; a symbol the terminal cannot analyse (see :func:`src.data.validation.normalize_ticker`)
   is dropped rather than rewritten.

Results are de-duplicated by symbol (the built-in entry wins and takes the exchange Yahoo reports)
and cut to ``limit``. When the built-in matches already fill ``limit``, Yahoo is not asked.

Never blocking downloads
------------------------
The online search shares yfinance with the price downloads, so it runs under the provider's
lock (:data:`src.data.providers._YF_LOCK`), waiting at most :data:`LOCK_TIMEOUT_S` for it. If a
download holds the lock longer, or the search fails, times out (:data:`SEARCH_TIMEOUT_S`) or is
rate-limited, the answer is the built-in matches with ``source = "builtin"`` and
:data:`OFFLINE_NOTE`. After a failure the online search rests for :data:`FAILURE_COOLDOWN_S`, so a
user typing during an outage does not hammer the provider. Successful online answers are cached
per normalised query and limit (LRU of :data:`CACHE_SIZE`, :data:`CACHE_TTL_S` seconds).

``AQRT_ONLINE_SEARCH=0`` (or ``false``/``off``/``no``) turns the online part off: every answer is
then the built-in list with :data:`DISABLED_NOTE`.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from src.api.models import TickerSearchResponse, TickerSearchResult
from src.data.errors import InvalidTickerError
from src.data.universe import TICKER_UNIVERSE
from src.data.validation import normalize_ticker

logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 40
DEFAULT_LIMIT = 10
MAX_LIMIT = 20
CACHE_SIZE = 256
CACHE_TTL_S = 600.0
LOCK_TIMEOUT_S = 2.0
SEARCH_TIMEOUT_S = 5.0
FAILURE_COOLDOWN_S = 30.0
ONLINE_SEARCH_ENV = "AQRT_ONLINE_SEARCH"
OFFLINE_NOTE = ("Online search is unavailable right now; showing the built-in list. You can still type any "
                "symbol.")
DISABLED_NOTE = ("Online search is turned off on this server; showing the built-in list. You can still type any "
                 "symbol.")
#: Yahoo Finance ``quoteType`` values that can be analysed, and their result ``type``.
QUOTE_TYPES: dict[str, str] = {"EQUITY": "stock", "ETF": "etf"}
#: The exchange-traded funds of the built-in list (its first section); every other entry is a stock.
BUILTIN_ETFS: frozenset[str] = frozenset({"SPY", "QQQ", "IWM", "DIA", "EFA", "EEM", "TLT", "GLD", "XLK", "XLF",
                                          "XLE", "XLV"})
#: Every symbol of the built-in list is a US listing quoted in US dollars.
BUILTIN_CURRENCY = "USD"
_BUILTIN_NAMES: dict[str, str] = dict(TICKER_UNIVERSE)
_SPACES = re.compile(r"\s+")
#: Yahoo cuts ``shortname`` at about 30 characters; a short name this long may be truncated.
SHORT_NAME_CUT = 30


class SearchQueryError(ValueError):
    """The query cannot be searched (empty after trimming, or too long); the text is user-facing."""


class _Lock(Protocol):
    def acquire(self, blocking: bool = ..., timeout: float = ...) -> bool: ...

    def release(self) -> None: ...


# ---------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------
def clean_query(raw: str | None) -> str:
    """The query trimmed with inner whitespace collapsed; :class:`SearchQueryError` if it is empty or
    longer than :data:`MAX_QUERY_LENGTH` characters."""
    text = _SPACES.sub(" ", str(raw or "")).strip()
    if not text:
        raise SearchQueryError("Type at least one character to search, for example a company name or a symbol.")
    if len(text) > MAX_QUERY_LENGTH:
        raise SearchQueryError(f"The search text is too long ({len(text)} characters); use at most "
                               f"{MAX_QUERY_LENGTH}.")
    return text


def query_key(query: str) -> str:
    """Case-insensitive cache key of a cleaned query."""
    return query.casefold()


def _fold_symbol(text: str) -> str:
    return text.strip().upper().replace(".", "-")


def builtin_type(symbol: str) -> str:
    return "etf" if symbol in BUILTIN_ETFS else "stock"


def builtin_matches(query: str) -> list[TickerSearchResult]:
    """Built-in list matches: exact symbol, then symbol prefix, then name substring (list order kept
    within each group)."""
    q_sym = _fold_symbol(query)
    q_name = query.casefold()
    ranked: list[tuple[int, int, str, str]] = []
    for pos, (symbol, name) in enumerate(TICKER_UNIVERSE):
        sym = _fold_symbol(symbol)
        if sym == q_sym:
            rank = 0
        elif sym.startswith(q_sym):
            rank = 1
        elif q_name in name.casefold():
            rank = 2
        else:
            continue
        ranked.append((rank, pos, symbol, name))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [TickerSearchResult(symbol=symbol, name=name, type=builtin_type(symbol), exchange=None,
                               currency=BUILTIN_CURRENCY, in_builtin_list=True)
            for _, _, symbol, name in ranked]


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def analysable_symbol(symbol: Any) -> str | None:
    """``symbol`` unchanged if the terminal can analyse it exactly as written, else ``None``."""
    if not isinstance(symbol, str):
        return None
    try:
        return symbol if normalize_ticker(symbol) == symbol else None
    except InvalidTickerError:
        return None


def _collapsed(value: Any) -> str:
    text = _text(value)
    return _SPACES.sub(" ", text).strip() if text else ""


def display_name(shortname: Any, longname: Any) -> str | None:
    """The result's name from Yahoo's ``shortname`` / ``longname``, with inner padding collapsed.

    Yahoo pads short names and cuts them at about 30 characters ("Circle Internet Group Inc.    R",
    "Vanguard Total International St"), so the long name is used when the short name is missing
    or long enough (>= :data:`SHORT_NAME_CUT` characters) to have been cut.
    """
    short, long = _collapsed(shortname), _collapsed(longname)
    raw_short = _text(shortname) or ""   # the length as Yahoo sent it (padding included)
    if long and (not short or len(raw_short) >= SHORT_NAME_CUT):
        return long
    return short or long or None


def quote_result(quote: Mapping[str, Any]) -> TickerSearchResult | None:
    """A Yahoo Finance search quote as a result, or ``None`` if it is not an analysable stock or ETF."""
    kind = QUOTE_TYPES.get(str(quote.get("quoteType") or "").strip().upper())
    symbol = analysable_symbol(quote.get("symbol"))
    if kind is None or symbol is None:
        return None
    name = display_name(quote.get("shortname"), quote.get("longname")) or _BUILTIN_NAMES.get(symbol) or symbol
    exchange = _text(quote.get("exchDisp")) or _text(quote.get("exchange"))
    return TickerSearchResult(symbol=symbol, name=name, type=kind, exchange=exchange,
                              currency=_text(quote.get("currency")), in_builtin_list=symbol in _BUILTIN_NAMES)


def merge_results(builtin: list[TickerSearchResult], online: list[TickerSearchResult],
                  limit: int) -> list[TickerSearchResult]:
    """Built-in matches first, then online results; one entry per symbol, at most ``limit``.

    A built-in entry also found online takes the exchange (and currency, if reported) Yahoo gives.
    """
    online_by_symbol = {r.symbol: r for r in online}
    out: list[TickerSearchResult] = []
    seen: set[str] = set()
    for r in builtin:
        if r.symbol in seen:
            continue
        match = online_by_symbol.get(r.symbol)
        if match is not None:
            r = r.model_copy(update={"exchange": r.exchange or match.exchange,
                                     "currency": match.currency or r.currency})
        seen.add(r.symbol)
        out.append(r)
    for r in online:
        if r.symbol not in seen:
            seen.add(r.symbol)
            out.append(r)
    return out[:limit]


def online_search_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """False when ``AQRT_ONLINE_SEARCH`` is ``0``, ``false``, ``off`` or ``no`` (default: enabled)."""
    env = os.environ if environ is None else environ
    return str(env.get(ONLINE_SEARCH_ENV, "")).strip().lower() not in ("0", "false", "off", "no")


def yahoo_quotes(query: str, limit: int, timeout: float = SEARCH_TIMEOUT_S) -> list[dict[str, Any]]:
    """Raw quotes of ``yfinance.Search`` (looked up at call time; no news, lists or recommendations).

    Raises ``ValueError`` when Yahoo's answer has no ``quotes`` list. yfinance swallows some
    failures (a body that is not JSON becomes ``{}``; an error body such as
    ``{"finance": {"error": ...}}`` has no ``quotes``) and then reports an empty quote list, which
    would look like "no matches". The raw answer (``Search.response``) is therefore checked, so
    such failures take the offline path (built-in list, :data:`OFFLINE_NOTE`, cool-down, nothing
    cached). A genuine answer without matches still has ``"quotes": []``.
    """
    import yfinance as yf

    search = yf.Search(query, max_results=int(limit), news_count=0, lists_count=0, recommended=0,
                       include_cb=False, raise_errors=False, timeout=timeout)
    response = getattr(search, "response", None)
    if not isinstance(response, Mapping) or not isinstance(response.get("quotes"), list):
        raise ValueError("Yahoo Finance search returned no quote list")
    quotes = getattr(search, "quotes", None)
    if not isinstance(quotes, list):
        raise ValueError("Yahoo Finance search returned no quote list")
    return [q for q in quotes if isinstance(q, Mapping)]


def provider_lock() -> _Lock:
    """The lock every yfinance call of the data layer holds (see :mod:`src.data.providers`)."""
    from src.data import providers

    return providers._YF_LOCK  # noqa: SLF001 - shared on purpose: search must not overlap a download


# ---------------------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------------------
@dataclass
class _Entry:
    expires: float
    results: list[TickerSearchResult]


class TickerSearch:
    """Symbol search with a TTL/LRU cache of online answers (one instance per application)."""

    def __init__(self, *, fetch: Callable[[str, int, float], list[dict[str, Any]]] | None = None,
                 lock: _Lock | Callable[[], _Lock] | None = None, clock: Callable[[], float] = time.monotonic,
                 enabled: bool | None = None, cache_size: int = CACHE_SIZE, ttl_s: float = CACHE_TTL_S,
                 lock_timeout_s: float = LOCK_TIMEOUT_S, timeout_s: float = SEARCH_TIMEOUT_S,
                 cooldown_s: float = FAILURE_COOLDOWN_S) -> None:
        self._fetch = fetch or yahoo_quotes
        self._lock_source = lock
        self._clock = clock
        self.enabled = online_search_enabled() if enabled is None else bool(enabled)
        self.cache_size = int(cache_size)
        self.ttl_s = float(ttl_s)
        self.lock_timeout_s = float(lock_timeout_s)
        self.timeout_s = float(timeout_s)
        self.cooldown_s = float(cooldown_s)
        self._cache: OrderedDict[tuple[str, int], _Entry] = OrderedDict()
        self._state = threading.Lock()
        self._resting_until = 0.0
        self.online_calls = 0

    # -- cache ----------------------------------------------------------------------------
    def _cached(self, key: tuple[str, int]) -> list[TickerSearchResult] | None:
        now = self._clock()
        with self._state:
            entry = self._cache.get(key)
            if entry is None:
                return None
            if entry.expires <= now:
                del self._cache[key]
                return None
            self._cache.move_to_end(key)
            return list(entry.results)

    def _remember(self, key: tuple[str, int], results: list[TickerSearchResult]) -> None:
        with self._state:
            self._cache[key] = _Entry(expires=self._clock() + self.ttl_s, results=list(results))
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    def cache_len(self) -> int:
        with self._state:
            return len(self._cache)

    # -- online ---------------------------------------------------------------------------
    def _lock(self) -> _Lock:
        source = self._lock_source
        if source is None:
            return provider_lock()
        if callable(source) and not hasattr(source, "acquire"):
            return source()
        return source  # type: ignore[return-value]

    def _online(self, query: str, limit: int) -> list[TickerSearchResult] | None:
        """Filtered online results, or ``None`` when the online search is unavailable."""
        key = (query_key(query), int(limit))
        cached = self._cached(key)
        if cached is not None:
            return cached
        with self._state:
            if self._clock() < self._resting_until:
                return None
        lock = self._lock()
        if not lock.acquire(timeout=self.lock_timeout_s):
            logger.info("ticker search: the market-data provider is busy; answering from the built-in list")
            return None
        try:
            with self._state:
                self.online_calls += 1
            quotes = self._fetch(query, int(limit), self.timeout_s)
        except Exception as exc:  # noqa: BLE001 - any provider failure means "offline" for this answer
            logger.warning("ticker search for %r failed: %s: %s", query, type(exc).__name__, exc)
            with self._state:
                self._resting_until = self._clock() + self.cooldown_s
            return None
        finally:
            lock.release()
        results: list[TickerSearchResult] = []
        for quote in quotes:
            result = quote_result(quote)
            if result is not None:
                results.append(result)
        self._remember(key, results)
        return results

    # -- public ---------------------------------------------------------------------------
    def search(self, raw_query: str | None, limit: int = DEFAULT_LIMIT) -> TickerSearchResponse:
        """``TickerSearchResponse`` for ``raw_query`` (raises :class:`SearchQueryError` for a bad query)."""
        query = clean_query(raw_query)
        limit = int(limit)
        if not 1 <= limit <= MAX_LIMIT:
            raise SearchQueryError(f"limit must be between 1 and {MAX_LIMIT}, got {limit}.")
        builtin = builtin_matches(query)
        if len(builtin) >= limit:
            return TickerSearchResponse(query=query, results=builtin[:limit], source="builtin", note=None)
        if not self.enabled:
            return TickerSearchResponse(query=query, results=builtin[:limit], source="builtin", note=DISABLED_NOTE)
        online = self._online(query, limit)
        if online is None:
            return TickerSearchResponse(query=query, results=builtin[:limit], source="builtin", note=OFFLINE_NOTE)
        return TickerSearchResponse(query=query, results=merge_results(builtin, online, limit),
                                    source="mixed" if builtin else "yahoo", note=None)


__all__ = [
    "BUILTIN_CURRENCY",
    "BUILTIN_ETFS",
    "CACHE_SIZE",
    "CACHE_TTL_S",
    "DEFAULT_LIMIT",
    "DISABLED_NOTE",
    "FAILURE_COOLDOWN_S",
    "LOCK_TIMEOUT_S",
    "MAX_LIMIT",
    "MAX_QUERY_LENGTH",
    "OFFLINE_NOTE",
    "ONLINE_SEARCH_ENV",
    "QUOTE_TYPES",
    "SEARCH_TIMEOUT_S",
    "SHORT_NAME_CUT",
    "SearchQueryError",
    "TickerSearch",
    "analysable_symbol",
    "builtin_matches",
    "builtin_type",
    "clean_query",
    "display_name",
    "merge_results",
    "online_search_enabled",
    "provider_lock",
    "query_key",
    "quote_result",
    "yahoo_quotes",
]
