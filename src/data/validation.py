"""Input validation for ticker symbols, date ranges and session indexes.

Design rules
------------
* Tickers are normalised by *trimming whitespace and upper-casing only*. A ticker is never
  mapped to a different symbol: ``BRK.B`` stays ``BRK.B`` even though Yahoo Finance writes
  the share class as ``BRK-B``. :func:`provider_symbol_hint` can *suggest* the provider's
  spelling in an error message, but the choice is always left to the user.
* Any listing Yahoo Finance covers can be typed: up to 15 characters of ASCII letters, digits,
  ``.``, ``-`` and ``&``, so exchange suffixes (``RELIANCE.NS``, ``TATAMOTORS.NS``, ``VOD.L``,
  ``7203.T``) and symbols such as ``M&M.NS`` are accepted exactly as typed.
* Date ranges are calendar-date ranges ``[start, end]`` (both inclusive). ``end=None`` means
  "today"; an ``end`` in the future is clamped to today (with a note) because end-of-day
  data for future sessions cannot exist.
* Session indexes are tz-naive, normalised to midnight, named ``"date"`` and stored with a
  canonical ``datetime64[us]`` resolution so frames from different sources (provider,
  Parquet cache, synthetic generator) compare and align without surprises.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta

import pandas as pd

from src.data.errors import InvalidDateRangeError, InvalidTickerError

logger = logging.getLogger(__name__)

TICKER_PATTERN = r"^[A-Z0-9][A-Z0-9.\-&]{0,14}$"
_TICKER_RE = re.compile(TICKER_PATTERN)
MAX_TICKER_LENGTH = 15
#: Characters allowed after the first one (the first must be a letter or digit).
TICKER_PUNCTUATION = ".-&"
#: A dotted US share class that Yahoo Finance writes with a hyphen (``BRK.B`` -> ``BRK-B``).
#: Only classes A-C are hinted: one-letter exchange suffixes such as ``.L`` (London),
#: ``.T`` (Tokyo), ``.V`` or ``.F`` are real Yahoo symbols and must not be "corrected".
_SHARE_CLASS_RE = re.compile(r"^[A-Z0-9]{1,6}\.[A-C]$")

#: Earliest accepted start date. Providers address daily bars by Unix timestamps; earlier
#: dates are not meaningful for this application.
MIN_START_DATE = date(1970, 1, 2)

#: Shortest accepted date range in calendar days: about the 63 trading sessions a basic analysis
#: needs (63 / 252 sessions a year * 365 days ~ 91; a range this short can still hold fewer
#: sessions after holidays, which the loader then reports plainly). A tested model needs far more
#: (about 558 sessions, 2.2 years, with the default settings); the analysis tier is decided from
#: the sessions actually loaded (src.pipeline.plan_analysis).
MIN_RANGE_DAYS = 92

#: Canonical resolution of every session index produced by the data layer.
INDEX_UNIT = "us"

#: Columns of the standard price frame (docs/architecture.md section 2), in canonical order.
STANDARD_COLUMNS: tuple[str, ...] = (
    "open", "high", "low", "close", "volume", "raw_close", "adj_factor", "dividends", "splits",
)


def normalize_ticker(raw: str) -> str:
    """Return the canonical form of a ticker symbol: ``raw.strip().upper()``.

    Raises :class:`InvalidTickerError` (with a user-readable message) if the result is
    empty, longer than :data:`MAX_TICKER_LENGTH` (15) characters, or does not match
    :data:`TICKER_PATTERN` (letters, digits, ``.``, ``-`` and ``&``; the first character must be
    a letter or digit).
    The symbol itself is never rewritten or substituted. Non-ASCII input is rejected
    *before* upper-casing, because Unicode case mapping can turn it into a different ASCII
    symbol (``"spı".upper() == "SPI"``, ``"straße".upper() == "STRASSE"``).
    """
    if not isinstance(raw, str):
        raise InvalidTickerError(
            f"Ticker must be text such as 'SPY' or 'AAPL', got {type(raw).__name__}."
        )
    stripped = raw.strip()
    if not stripped:
        raise InvalidTickerError("Type a ticker symbol, for example SPY or AAPL.")
    if not stripped.isascii():
        bad = sorted({ch for ch in stripped if not ch.isascii()})
        raise InvalidTickerError(
            f"'{stripped[:24]}' is not a valid ticker symbol (unsupported characters: "
            f"{' '.join(ascii(c) for c in bad)}). Symbols may contain only the ASCII letters A-Z, "
            "digits, '.', '-' and '&'."
        )
    symbol = stripped.upper()
    if len(symbol) > MAX_TICKER_LENGTH:
        raise InvalidTickerError(
            f"Ticker '{symbol[:24]}' is too long ({len(symbol)} characters); symbols have at most "
            f"{MAX_TICKER_LENGTH} characters, including an exchange suffix such as .L or .NS."
        )
    if not _TICKER_RE.match(symbol):
        bad = sorted({ch for ch in symbol if not (ch.isascii() and (ch.isalnum() or ch in TICKER_PUNCTUATION))})
        detail = f" (unsupported characters: {' '.join(repr(c) for c in bad)})" if bad else ""
        raise InvalidTickerError(
            f"'{symbol}' is not a valid ticker symbol{detail}. Symbols may contain only "
            "letters, digits, '.', '-' and '&', and must start with a letter or digit. "
            "Index symbols such as ^GSPC are not supported; use an ETF such as SPY instead."
        )
    return symbol


def provider_symbol_hint(ticker: str) -> str | None:
    """Suggest Yahoo Finance's share-class spelling for a dotted symbol (``BRK.B -> BRK-B``).

    Returns a sentence to append to an error message, or ``None`` when there is nothing to
    suggest. Only a dotted share class A-C is hinted; exchange suffixes (``VOD.L``,
    ``RELIANCE.NS``, ``7203.T``) are Yahoo's own spelling and get no hint. This is only a hint:
    the data layer never substitutes the symbol itself.
    """
    if not isinstance(ticker, str) or not _SHARE_CLASS_RE.match(ticker):
        return None
    suggestion = ticker.replace(".", "-")
    return (
        f"Yahoo Finance writes share classes with a hyphen: did you mean {suggestion}? "
        "(VolatilityLab never substitutes a different symbol automatically.)"
    )


def to_date(value: str | date | datetime | pd.Timestamp, what: str = "date") -> date:
    """Parse ``value`` into a :class:`datetime.date`.

    Accepts ``date``, ``datetime``/``pd.Timestamp`` (time of day is discarded) and ISO
    ``YYYY-MM-DD`` strings. Raises :class:`InvalidDateRangeError` for anything else.
    """
    if value is None or value is pd.NaT:
        raise InvalidDateRangeError(f"The {what} is missing; please use the format YYYY-MM-DD.")
    if isinstance(value, datetime):  # includes pd.Timestamp
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        for parse in (date.fromisoformat, lambda s: datetime.fromisoformat(s).date()):
            try:
                return parse(text)
            except ValueError:
                continue
    raise InvalidDateRangeError(
        f"Could not read the {what} {value!r}; please use the format YYYY-MM-DD."
    )


def validate_date_range(
    start: str | date,
    end: str | date | None,
    today: date | None = None,
    min_span_days: int = MIN_RANGE_DAYS,
) -> tuple[date, date, list[str]]:
    """Validate an inclusive calendar-date range and return ``(start, end, notes)``.

    * ``end=None`` resolves to ``today`` (``date.today()`` in local time when ``today`` is
      not given); a note records the resolved date.
    * ``end > today`` is clamped to ``today`` with a note (future sessions cannot exist).
    * Raises :class:`InvalidDateRangeError` if ``start > today``, ``start >= end``,
      ``start`` is before :data:`MIN_START_DATE`, or ``(end - start).days < min_span_days``.
    * ``today`` may be a ``date``, ``datetime``/``pd.Timestamp`` (its date is used) or an ISO
      string; comparing a ``date`` with a ``datetime`` would otherwise raise ``TypeError``.
    """
    today = date.today() if today is None else to_date(today, "reference date (today)")
    notes: list[str] = []
    start_d = to_date(start, "start date")
    if end is None:
        end_d = today
        notes.append(
            f"No end date given; using the latest completed session up to {today.isoformat()}."
        )
    else:
        end_d = to_date(end, "end date")

    if start_d < MIN_START_DATE:
        raise InvalidDateRangeError(
            f"Start date {start_d.isoformat()} is too early; choose {MIN_START_DATE.isoformat()} or later."
        )
    if start_d > today:
        raise InvalidDateRangeError(
            f"Start date {start_d.isoformat()} is in the future (today is {today.isoformat()}); "
            "historical data can only be requested for past sessions."
        )
    if end_d > today:
        notes.append(
            f"End date {end_d.isoformat()} is in the future; it was clamped to today "
            f"({today.isoformat()}). Data are end-of-day observations, not live prices."
        )
        end_d = today
    if start_d >= end_d:
        raise InvalidDateRangeError(
            f"Start date {start_d.isoformat()} must be earlier than end date {end_d.isoformat()}."
        )
    span = (end_d - start_d).days
    if span < min_span_days:
        raise InvalidDateRangeError(
            f"The range {start_d.isoformat()} to {end_d.isoformat()} covers only {span} calendar days; "
            f"at least {min_span_days} are required (a basic analysis needs about 63 trading sessions, about 3 "
            "months; a tested model needs about 558, about 2.2 years). Choose an earlier start date."
        )
    return start_d, end_d, notes


def to_session_index(index: pd.Index) -> pd.DatetimeIndex:
    """Convert a provider index into the canonical session index.

    tz-aware timestamps are converted to *exchange-local wall-clock dates* by dropping the
    time zone (``tz_localize(None)``, not a UTC conversion), then normalised to midnight,
    cast to ``datetime64[us]`` and named ``"date"``. Order and duplicates are preserved;
    sorting and de-duplication happen in :mod:`src.data.quality`. Text dates must be
    ISO-8601 (an ambiguous ``01/02/2016`` raises ``ValueError`` instead of being guessed).
    """
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.DatetimeIndex(pd.to_datetime(index, format="ISO8601"))
    if index.tz is not None:
        index = index.tz_localize(None)
    index = index.normalize().as_unit(INDEX_UNIT)
    return pd.DatetimeIndex(index, name="date", freq=None)


def next_day(d: date) -> date:
    """Return ``d + 1 day`` (used to turn an inclusive end into an exclusive one)."""
    return d + timedelta(days=1)
