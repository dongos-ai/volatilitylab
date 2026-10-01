"""Replaceable market-data providers.

Every provider returns the *standard price frame* (docs/architecture.md section 2): float64
columns ``open, high, low, close, volume, raw_close, adj_factor, dividends, splits`` on a
tz-naive, midnight-normalised ``datetime64[us]`` index named ``"date"``, for the inclusive
calendar range ``[start, end]``. Frames may still contain quality problems (duplicates,
NaNs); cleaning is done by :mod:`src.data.quality`.

Invariants shared by all providers
----------------------------------
* A provider **never substitutes another ticker** and **never fabricates rows**.
* Failures raise :class:`TickerNotFoundError` (the provider has no data for the symbol and
  range) or :class:`DataProviderError` (network / rate limit / unexpected response).
  Nothing here, and nothing in :mod:`src.data.loader`, falls back to synthetic data.
* Informational notes (for example "dividend adjustment unavailable") are attached to the
  returned frame as ``frame.attrs["notes"]`` (a list of strings).
* Only completed end-of-day sessions are returned: the current day's bar is excluded while
  the session is open or while its close is still missing, with a note saying so. When the
  provider reports the exchange's current regular trading period (Yahoo's history metadata)
  that period decides, for every exchange (:func:`drop_unfinished_bar`); otherwise the
  16:30 local-time rule applies (:func:`drop_incomplete_session`, New York time when the
  provider's index carries no time zone).
* Provider metadata (listing currency, exchange, instrument type, exchange time zone and the
  current regular trading period) travels as ``frame.attrs["provider_metadata"]`` (a dict with
  the keys :data:`PROVIDER_METADATA_KEYS`, values ``str | None``). It is descriptive only and
  never changes a price.
* Every ``fetch`` is a real download: caching is done only by :mod:`src.data.cache`, so
  yfinance's own in-process response cache is cleared first
  (:func:`_clear_yfinance_response_cache`) and ``DataMeta.retrieved_at`` is truthful.

Yahoo Finance adjustment convention (``YFinanceProvider``)
----------------------------------------------------------
``yfinance.Ticker(t).history(start, end + 1 day, interval="1d", auto_adjust=False,
actions=True, repair=False)``; ``end`` is exclusive in yfinance, hence ``+ 1 day``.
With ``auto_adjust=False`` Yahoo's ``Close`` is split-adjusted but not dividend-adjusted and
``Adj Close`` is split- and dividend-adjusted. We compute one factor per row,
``adj_factor = Adj Close / Close``, and set ``open/high/low/close = raw * adj_factor`` so all
four prices share the same (back-)adjustment; ``raw_close = Close``. Volume is Yahoo's
split-adjusted volume, unchanged. If ``Adj Close`` is absent, ``adj_factor = 1`` and a note
says dividend adjustment is unavailable. Yahoo rounds ``Adj Close``, so between corporate
actions ``adj_factor`` is constant only up to ~1e-7 relative rounding noise (observed for SPY);
this is negligible next to daily returns and is not smoothed away.

Prices are in the listing currency Yahoo reports (``history_metadata["currency"]``), which can be
a minor unit: London listings are usually quoted in ``GBp`` (pence), Johannesburg in ``ZAc`` and
Tel Aviv in ``ILA``. The code is passed on unchanged; converting it is a presentation concern.
"""

from __future__ import annotations

import importlib.metadata
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import date, datetime, time
from typing import Any

import numpy as np
import pandas as pd

from src.data.errors import (
    DataProviderError,
    InvalidDateRangeError,
    ResearchError,
    TickerNotFoundError,
)
from src.data.synthetic import GENERATOR_VERSION, SYNTHETIC_LABEL, generate_synthetic_ohlcv
from src.data.validation import (
    STANDARD_COLUMNS,
    next_day,
    normalize_ticker,
    provider_symbol_hint,
    to_date,
    to_session_index,
)

logger = logging.getLogger(__name__)


YFINANCE_ADJUSTMENT = (
    "Yahoo Finance daily bars via yfinance (auto_adjust=False, repair=False). open, high, low and "
    "close are back-adjusted for splits and dividends to the most recent session: every row is "
    "multiplied by one factor, adj_factor = Adj Close / Close, so all four prices share the same "
    "adjustment and the latest session is (up to rounding) unadjusted. raw_close is Yahoo's close, "
    "which is split-adjusted but not dividend-adjusted. Volume is Yahoo's split-adjusted volume. "
    "Because the adjustment is anchored to the latest session, the whole history is revised "
    "whenever a new dividend or split occurs, and adjusted open/close prices are not literal "
    "historical execution prices. Free Yahoo Finance data is not point-in-time certified and may be "
    "corrected or revised by the provider without notice."
)
SYNTHETIC_ADJUSTMENT = f"Synthetic prices with no corporate actions ({SYNTHETIC_LABEL})"
NO_DIVIDEND_ADJUSTMENT_NOTE = (
    "Dividend adjustment unavailable: the provider returned no 'Adj Close', so adj_factor = 1 and "
    "prices are split-adjusted only. Returns exclude dividends."
)

#: Local exchange time after which the current day's bar is treated as a completed session
#: (fallback rule, used only when the provider reports no current trading period).
DEFAULT_SESSION_CLOSE_CUTOFF = time(16, 30)
DEFAULT_EXCHANGE_TZ = "America/New_York"
#: Settling time after the end of the provider's regular trading period before the day's bar is
#: treated as final (official closes and closing-auction prices arrive minutes after the period
#: ends, e.g. the LSE uncrossing at about 16:35). The same 30-minute margin as the fallback rule
#: (16:30 against New York's 16:00 close).
FINAL_CLOSE_GRACE = pd.Timedelta(minutes=30)
#: After local midnight the provider's current period is the next day's; a last bar without a
#: close at most this many calendar days earlier is the previous session, still unfinished.
ROLLOVER_MAX_GAP_DAYS = 5

#: Keys of ``frame.attrs["provider_metadata"]`` (and of the cache metadata JSON). Every value is
#: a string or ``None``; the trading-period bounds are ISO-8601 timestamps with a UTC offset.
PROVIDER_METADATA_KEYS: tuple[str, ...] = (
    "currency", "exchange", "instrument_type", "exchange_timezone",
    "trading_period_start", "trading_period_end",
)

_RETRY_HINT = (
    "No data was loaded. Try again later, or explicitly switch to the synthetic demo mode "
    f"(clearly labelled {SYNTHETIC_LABEL}); VolatilityLab never switches automatically."
)


class MarketDataProvider(ABC):
    """Interface for daily OHLCV providers (see module docstring for the invariants)."""

    name: str = "provider"
    is_synthetic: bool = False
    #: Human-readable adjustment convention recorded in :class:`src.data.loader.DataMeta`.
    adjustment: str = "Adjustment convention not documented by this provider."
    #: True if ``fetch`` attaches ``frame.attrs["provider_metadata"]`` (currency, exchange, ...).
    reports_metadata: bool = False

    def version(self) -> str:
        """Library/provider version string recorded in the experiment manifest."""
        return "unknown"

    @abstractmethod
    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Return the standard price frame for ``ticker`` over the inclusive ``[start, end]``.

        Raises :class:`TickerNotFoundError` or :class:`DataProviderError`. Must never
        substitute another ticker or fabricate rows.
        """


# ---------------------------------------------------------------------------------------
# Yahoo Finance
# ---------------------------------------------------------------------------------------

_YF_LOCK = threading.Lock()


def _clear_yfinance_response_cache() -> None:
    """Drop yfinance's in-process HTTP response cache (best effort).

    yfinance 1.7 serves requests whose date range ended more than 30 minutes ago through
    ``YfData.cache_get``, an ``lru_cache`` that lives for the whole process. Without clearing
    it, a later "Refresh data" (or a retry after a Yahoo error page) inside the same
    long-running API server process would silently receive the *old* response while
    ``DataMeta.retrieved_at`` claimed a new download. Caching is this project's job
    (:mod:`src.data.cache`), so every provider fetch is a real download.
    """
    try:
        from yfinance.data import YfData

        YfData.cache_get.cache_clear()
    except (ImportError, AttributeError):  # other yfinance versions: nothing to clear
        logger.debug("yfinance response cache not found; nothing to clear")


@contextmanager
def _yfinance_exceptions_enabled(yf_module: Any) -> Iterator[None]:
    """Make yfinance raise instead of logging-and-returning-empty for the duration of a call.

    With yfinance's default ``config.debug.hide_exceptions = True`` a network failure is
    swallowed and returned as an *empty* frame, indistinguishable from an unknown ticker.
    The setting is process-global, so it is changed under a module lock and restored
    afterwards; every yfinance call in this project goes through this provider. The
    in-process response cache is cleared under the same lock (see
    :func:`_clear_yfinance_response_cache`).
    """
    with _YF_LOCK:
        debug = None
        previous = None
        try:
            debug = yf_module.config.debug
            previous = debug.hide_exceptions
            debug.hide_exceptions = False
        except AttributeError:  # other yfinance versions: keep their default behaviour
            debug = None
        _clear_yfinance_response_cache()
        try:
            yield
        finally:
            if debug is not None:
                debug.hide_exceptions = previous


def _http_status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def not_found_message(ticker: str, start: date, end: date) -> str:
    """User-facing message for a symbol/range with no provider data."""
    msg = (
        f"Yahoo Finance returned no daily price data for '{ticker}' between {start.isoformat()} and "
        f"{end.isoformat()}. The symbol may be misspelled, delisted or not covered by Yahoo Finance, "
        "or it may not have traded in this date range. If you are sure the symbol is correct, the "
        "provider may be temporarily unavailable; try again later."
    )
    hint = provider_symbol_hint(ticker)
    return f"{msg} {hint}" if hint else msg


def map_yfinance_exception(exc: BaseException, ticker: str, start: date, end: date) -> ResearchError:
    """Translate an exception raised inside yfinance into a user-readable domain error.

    * rate limiting (``YFRateLimitError`` or HTTP 429) -> :class:`DataProviderError`
    * unknown symbol (``YFTickerMissingError`` family or HTTP 404) -> :class:`TickerNotFoundError`
    * any other HTTP error status (e.g. 5xx) -> :class:`DataProviderError` naming the status
      (the server *was* reached, so the message does not blame the internet connection)
    * network failures (``OSError`` family, which includes curl_cffi / requests errors and
      timeouts) and anything else -> :class:`DataProviderError`
    """
    if isinstance(exc, ResearchError):
        return exc
    try:
        from yfinance import exceptions as yfe
    except ImportError:  # pragma: no cover - yfinance is a hard dependency of this provider
        yfe = None
    status = _http_status(exc)
    detail = f"{type(exc).__name__}: {str(exc).strip()[:300]}"

    if (yfe is not None and isinstance(exc, yfe.YFRateLimitError)) or status == 429:
        return DataProviderError(
            f"Yahoo Finance is rate-limiting requests from this machine (too many requests) while "
            f"downloading {ticker}. {_RETRY_HINT}"
        )
    if (yfe is not None and isinstance(exc, yfe.YFTickerMissingError)) or status == 404:
        return TickerNotFoundError(not_found_message(ticker, start, end))
    if status is not None:
        return DataProviderError(
            f"Yahoo Finance responded with HTTP status {status} while downloading {ticker} "
            f"({detail}); the service may be temporarily unavailable. {_RETRY_HINT}"
        )
    if isinstance(exc, OSError):
        return DataProviderError(
            f"Could not reach Yahoo Finance to download {ticker} ({detail}). Check the internet "
            f"connection. {_RETRY_HINT}"
        )
    return DataProviderError(
        f"Yahoo Finance returned an unexpected error while downloading {ticker} ({detail}). {_RETRY_HINT}"
    )


def standardize_yfinance_history(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convert a ``yfinance`` ``history(auto_adjust=False, actions=True)`` frame to the standard frame.

    ``adj_factor = Adj Close / Close`` (non-finite ratios become NaN, so the affected rows are
    later removed as invalid prices rather than silently repaired);
    ``open/high/low/close = Open/High/Low/Close * adj_factor``; ``raw_close = Close``;
    ``volume = Volume``; ``dividends = Dividends``; ``splits = Stock Splits``.
    The index becomes exchange-local tz-naive dates (``tz_localize(None)`` then
    ``normalize()``). Returns ``(frame, notes)``.
    """
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise DataProviderError(
            f"Yahoo Finance returned an unexpected response format (missing columns: {', '.join(missing)}). "
            f"{_RETRY_HINT}"
        )
    notes: list[str] = []
    num = raw.apply(pd.to_numeric, errors="coerce").astype("float64")
    close = num["Close"]

    adj_close = num["Adj Close"] if "Adj Close" in num.columns else None
    if adj_close is None or adj_close.isna().all():
        adj_factor = pd.Series(1.0, index=num.index)
        notes.append(NO_DIVIDEND_ADJUSTMENT_NOTE)
    else:
        adj_factor = (adj_close / close).replace([np.inf, -np.inf], np.nan)

    def _events(column: str) -> pd.Series:
        if column in num.columns:
            return num[column].fillna(0.0)  # event columns: absent event == 0 by definition
        return pd.Series(0.0, index=num.index)

    missing_events = [c for c in ("Dividends", "Stock Splits") if c not in num.columns]
    if missing_events:
        notes.append(
            f"The provider did not return {' / '.join(missing_events)} columns; they are reported as 0."
        )

    frame = pd.DataFrame(
        {
            "open": num["Open"] * adj_factor,
            "high": num["High"] * adj_factor,
            "low": num["Low"] * adj_factor,
            "close": close * adj_factor,
            "volume": num["Volume"],
            "raw_close": close,
            "adj_factor": adj_factor,
            "dividends": _events("Dividends"),
            "splits": _events("Stock Splits"),
        }
    ).loc[:, list(STANDARD_COLUMNS)].astype("float64")
    frame.index = to_session_index(raw.index)
    return frame, notes


def drop_incomplete_session(
    frame: pd.DataFrame,
    now_local: pd.Timestamp,
    cutoff: time = DEFAULT_SESSION_CLOSE_CUTOFF,
) -> tuple[pd.DataFrame, str | None]:
    """Remove the current day's bar if it is not a final end-of-day observation.

    During trading hours Yahoo returns a partial bar for the current day whose "close" is
    merely the latest trade, and for some time after the close it returns the bar with a
    missing (NaN) close. If any row is dated ``now_local``'s (exchange-local) date and either
    the local time is before ``cutoff`` or a close on that date is missing, **every** row with
    that date is dropped (Yahoo occasionally returns the live bar twice) and a note is
    returned. Missing closes on earlier dates are left for :mod:`src.data.quality` to report.
    """
    if frame.empty:
        return frame, None
    today = pd.Timestamp(now_local.date())
    is_today = np.asarray(pd.DatetimeIndex(frame.index).normalize() == today)
    if not is_today.any():
        return frame, None
    close_col = "raw_close" if "raw_close" in frame.columns else "close"
    retrieved = now_local.strftime("%H:%M %Z")
    if now_local.time() < cutoff:
        reason = f"that session had not closed when the data were retrieved ({retrieved})"
    elif not np.isfinite(frame[close_col].to_numpy()[is_today]).all():
        reason = f"Yahoo Finance had not yet published its final close when the data were retrieved ({retrieved})"
    else:
        return frame, None
    note = (
        f"Excluded the bar for {today.strftime('%Y-%m-%d')}: {reason}, so its prices were not final. "
        "Only completed end-of-day sessions are used."
    )
    return frame.loc[~is_today], note


def empty_provider_metadata() -> dict[str, str | None]:
    """A provider-metadata dict with every key of :data:`PROVIDER_METADATA_KEYS` set to ``None``."""
    return {key: None for key in PROVIDER_METADATA_KEYS}


def _text(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    text = str(value).strip()
    return text or None


def _valid_timezone(name: str | None) -> str | None:
    if not name:
        return None
    try:
        pd.Timestamp("2000-01-01", tz=name)
    except Exception:  # noqa: BLE001 - unknown zone names are simply not used
        return None
    return name


def _period_bound(value: Any, tz: str | None) -> pd.Timestamp | None:
    """A trading-period bound as a tz-aware timestamp (Unix seconds, datetime or ISO text)."""
    try:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float, np.integer, np.floating)):
            if not np.isfinite(value):
                return None
            ts = pd.Timestamp(int(value), unit="s", tz="UTC")
        elif isinstance(value, (pd.Timestamp, datetime, str)):
            ts = pd.Timestamp(value)
            if ts is pd.NaT:
                return None
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
        else:
            return None
        return ts.tz_convert(tz) if tz else ts
    except (TypeError, ValueError, OverflowError):
        return None


def _md_get(md: Any, key: str) -> Any:
    """``md[key]`` or ``None``. Only named keys are read: yfinance's HistoryMetadata mapping loads
    its ``tradingPeriods`` key lazily over the network, so the mapping is never iterated."""
    try:
        return md.get(key)
    except Exception:  # noqa: BLE001 - a malformed mapping yields no metadata
        return None


def parse_history_metadata(md: Mapping[str, Any] | None) -> dict[str, str | None]:
    """Provider metadata from yfinance's ``Ticker.history_metadata`` (read after ``history()``).

    * ``currency``: ``currency`` exactly as reported (``"USD"``, ``"GBp"``, ``"JPY"``, ...);
    * ``exchange``: ``fullExchangeName``, else ``exchangeName`` (e.g. ``"NasdaqGS"``, ``"LSE"``);
    * ``instrument_type``: ``instrumentType`` (e.g. ``"EQUITY"``, ``"ETF"``);
    * ``exchange_timezone``: ``exchangeTimezoneName`` if it is a valid IANA zone;
    * ``trading_period_start`` / ``trading_period_end``: ``currentTradingPeriod["regular"]``
      (Unix seconds or timestamps) as ISO-8601 in the exchange time zone, when both exist and
      the end is after the start.

    Missing or malformed entries become ``None``; this function never raises.
    """
    out = empty_provider_metadata()
    if md is None or not hasattr(md, "get"):
        return out
    out["currency"] = _text(_md_get(md, "currency"))
    out["exchange"] = _text(_md_get(md, "fullExchangeName")) or _text(_md_get(md, "exchangeName"))
    out["instrument_type"] = _text(_md_get(md, "instrumentType"))
    tz = _valid_timezone(_text(_md_get(md, "exchangeTimezoneName")))
    out["exchange_timezone"] = tz
    period = _md_get(md, "currentTradingPeriod")
    regular = _md_get(period, "regular") if period is not None and hasattr(period, "get") else None
    if regular is not None and hasattr(regular, "get"):
        start = _period_bound(_md_get(regular, "start"), tz)
        end = _period_bound(_md_get(regular, "end"), tz)
        if start is not None and end is not None and end > start:
            out["trading_period_start"] = start.isoformat()
            out["trading_period_end"] = end.isoformat()
    return out


def trading_period(metadata: Mapping[str, Any] | None) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """``(start, end)`` of the reported current regular trading period, or ``None``."""
    if not metadata:
        return None
    tz = _valid_timezone(_text(metadata.get("exchange_timezone")))
    start = _period_bound(metadata.get("trading_period_start"), tz)
    end = _period_bound(metadata.get("trading_period_end"), tz)
    if start is None or end is None or end <= start:
        return None
    return start, end


def drop_unfinished_bar(
    frame: pd.DataFrame,
    now: pd.Timestamp,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    grace: pd.Timedelta = FINAL_CLOSE_GRACE,
) -> tuple[pd.DataFrame, str | None]:
    """Remove the bar of the exchange's current regular session if it is not final yet.

    ``period_start`` / ``period_end`` are the provider's current regular trading period
    (tz-aware, normally in the exchange time zone); the session's date is the local date of
    ``period_start``. If rows carry that date (the last bar belongs to the period) and either
    ``now < period_end + grace`` (the session has not ended, or ended less than ``grace`` ago, so
    the official close or closing-auction price may not be in yet) or a close on that date is
    missing (the provider has not published the final close yet), **every** row with that date is
    dropped and a note is returned. This works for every exchange because the provider states
    when its session ends.

    After local midnight the provider's current period is already the next day's. If no row
    carries the period's date, the frame's last date is at most :data:`ROLLOVER_MAX_GAP_DAYS`
    calendar days before it and a close on that last date is missing, that bar is the previous
    session's, still without its final close: its rows are dropped with the same note. Rows of
    other dates are never touched.
    """
    if frame.empty:
        return frame, None
    start = pd.Timestamp(period_start)
    end = pd.Timestamp(period_end)
    now_ts = pd.Timestamp(now)
    if start.tzinfo is None or end.tzinfo is None or now_ts.tzinfo is None:
        raise ValueError("trading-period bounds and 'now' must be timezone-aware")
    session = pd.Timestamp(start.date())
    dates = pd.DatetimeIndex(frame.index).normalize()
    close_col = "raw_close" if "raw_close" in frame.columns else "close"
    now_local = now_ts.tz_convert(end.tz)
    retrieved = now_local.strftime("%Y-%m-%d %H:%M %Z")
    unpublished = f"Yahoo Finance had not yet published its final close when the data were retrieved ({retrieved})"
    in_session = np.asarray(dates == session)
    if not in_session.any():
        last = dates.max()
        is_last = np.asarray(dates == last)
        gap = (session - last).days
        if 0 < gap <= ROLLOVER_MAX_GAP_DAYS and not np.isfinite(frame[close_col].to_numpy()[is_last]).all():
            return frame.loc[~is_last], _unfinished_note(last, unpublished)
        return frame, None
    if now_local < end + grace:
        minutes = int(round(grace / pd.Timedelta(minutes=1)))
        settle = f"; final closes are taken {minutes} minutes after it" if minutes > 0 else ""
        reason = (f"that session had not closed, or had closed only moments before, when the data were retrieved "
                  f"({retrieved}; the exchange's regular session ends at {end.strftime('%H:%M %Z')}{settle})")
    elif not np.isfinite(frame[close_col].to_numpy()[in_session]).all():
        reason = unpublished
    else:
        return frame, None
    return frame.loc[~in_session], _unfinished_note(session, reason)


def _unfinished_note(session: pd.Timestamp, reason: str) -> str:
    return (f"Excluded the bar for {session.strftime('%Y-%m-%d')}: {reason}, so its prices were not final. "
            "Only completed end-of-day sessions are used.")


def _read_history_metadata(ticker_obj: Any, symbol: str) -> dict[str, str | None]:
    """Parsed ``ticker_obj.history_metadata`` (best effort: failures give all-``None`` metadata)."""
    try:
        md = getattr(ticker_obj, "history_metadata", None)
    except Exception as exc:  # noqa: BLE001 - metadata is descriptive; never fail the download
        logger.warning("Could not read Yahoo Finance metadata for %s: %s: %s", symbol, type(exc).__name__, exc)
        return empty_provider_metadata()
    return parse_history_metadata(md)


class YFinanceProvider(MarketDataProvider):
    """Yahoo Finance daily bars via the ``yfinance`` package (prototype adapter)."""

    name = "yfinance"
    is_synthetic = False
    adjustment = YFINANCE_ADJUSTMENT
    reports_metadata = True

    def __init__(
        self,
        timeout: float = 30.0,
        now: Callable[[str], pd.Timestamp] | None = None,
        session_close_cutoff: time = DEFAULT_SESSION_CLOSE_CUTOFF,
    ) -> None:
        """``now(tz_name)`` returns the current tz-aware time (injectable for tests)."""
        self.timeout = float(timeout)
        self._now = now or (lambda tz: pd.Timestamp.now(tz=tz))
        self.session_close_cutoff = session_close_cutoff

    def version(self) -> str:
        try:
            return f"yfinance {importlib.metadata.version('yfinance')}"
        except importlib.metadata.PackageNotFoundError:  # pragma: no cover
            return "yfinance (version unknown)"

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        symbol = normalize_ticker(ticker)
        start_d, end_d = to_date(start, "start date"), to_date(end, "end date")
        if start_d > end_d:
            raise InvalidDateRangeError(f"Start date {start_d} is after end date {end_d}.")
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover
            raise DataProviderError(
                f"The 'yfinance' package is not installed, so market data cannot be downloaded. {_RETRY_HINT}"
            ) from exc

        logger.info("Downloading %s daily bars %s..%s from Yahoo Finance", symbol, start_d, end_d)
        with _yfinance_exceptions_enabled(yf):
            try:
                ticker_obj = yf.Ticker(symbol)
                raw = ticker_obj.history(
                    start=start_d.isoformat(),
                    end=next_day(end_d).isoformat(),  # yfinance 'end' is exclusive
                    interval="1d",
                    auto_adjust=False,
                    actions=True,
                    repair=False,
                    timeout=self.timeout,
                )
            except Exception as exc:  # noqa: BLE001 - every provider failure is mapped
                mapped = map_yfinance_exception(exc, symbol, start_d, end_d)
                logger.warning("yfinance download of %s failed: %s: %s", symbol, type(exc).__name__, exc)
                raise mapped from exc
            # Read right after the download, whose response already carried the metadata (no
            # extra request): currency, exchange, instrument type, time zone, trading period.
            metadata = (_read_history_metadata(ticker_obj, symbol)
                        if isinstance(raw, pd.DataFrame) and not raw.empty else empty_provider_metadata())

        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            raise TickerNotFoundError(not_found_message(symbol, start_d, end_d))

        exchange_tz = str(getattr(raw.index, "tz", None) or DEFAULT_EXCHANGE_TZ)
        try:
            frame, notes = standardize_yfinance_history(raw)
        except ResearchError:
            raise
        except Exception as exc:  # noqa: BLE001 - an unexpected payload is a provider failure
            logger.warning("Could not standardise yfinance data for %s: %s: %s", symbol, type(exc).__name__, exc)
            raise DataProviderError(
                f"Yahoo Finance returned data for {symbol} in an unexpected format "
                f"({type(exc).__name__}: {str(exc).strip()[:200]}). {_RETRY_HINT}"
            ) from exc
        in_range = (frame.index >= pd.Timestamp(start_d)) & (frame.index <= pd.Timestamp(end_d))
        frame = frame.loc[in_range]
        period = trading_period(metadata)
        if period is not None:   # the exchange's own session times (works for every exchange)
            period_tz = metadata.get("exchange_timezone") or "UTC"   # compared as instants
            frame, note = drop_unfinished_bar(frame, self._now(period_tz), period[0], period[1])
        else:                    # fallback: 16:30 local time (New York when the index has no zone)
            frame, note = drop_incomplete_session(frame, self._now(exchange_tz), self.session_close_cutoff)
        if note:
            notes.append(note)
        if frame.empty:
            raise TickerNotFoundError(not_found_message(symbol, start_d, end_d))
        frame.attrs["notes"] = notes
        frame.attrs["provider_metadata"] = dict(metadata)
        return frame


# ---------------------------------------------------------------------------------------
# Synthetic
# ---------------------------------------------------------------------------------------


class SyntheticProvider(MarketDataProvider):
    """Deterministic simulated prices (SYNTHETIC DEMO DATA) for offline demos and tests."""

    name = "synthetic"
    is_synthetic = True
    adjustment = SYNTHETIC_ADJUSTMENT

    def __init__(self, seed: int = 7) -> None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError(f"synthetic seed must be a non-negative integer, got {seed!r}")
        self.seed = int(seed)

    def version(self) -> str:
        return f"{GENERATOR_VERSION} (numpy {np.__version__}, seed {self.seed})"

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        symbol = normalize_ticker(ticker)
        frame = generate_synthetic_ohlcv(symbol, start, end, self.seed)
        frame.attrs["notes"] = [
            f"{SYNTHETIC_LABEL}: simulated prices for the label '{symbol}' (seed {self.seed}); they are not "
            f"market observations of any real security."
        ]
        frame.attrs["provider_metadata"] = empty_provider_metadata()   # simulated units: no currency
        return frame


def get_provider(mode: str, synthetic_seed: int = 7) -> MarketDataProvider:
    """Return the provider for ``mode``: ``"market"``/``"yfinance"`` or ``"synthetic"``.

    Synthetic data is only ever returned when explicitly requested here.
    """
    key = (mode or "").strip().lower()
    if key in ("market", "yfinance"):
        return YFinanceProvider()
    if key == "synthetic":
        return SyntheticProvider(seed=synthetic_seed)
    raise ValueError(f"Unknown data mode {mode!r}; expected 'market' or 'synthetic'.")
