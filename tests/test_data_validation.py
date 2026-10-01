"""Tests for src.data.validation (ticker and date-range validation, session index)."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from src.data.errors import InvalidDateRangeError, InvalidTickerError, ResearchError
from src.data.validation import (
    INDEX_UNIT,
    MIN_RANGE_DAYS,
    TICKER_PATTERN,
    normalize_ticker,
    provider_symbol_hint,
    to_session_index,
    validate_date_range,
)

# ----------------------------------------------------------------------------- tickers


def test_ticker_pattern_matches_contract() -> None:
    assert TICKER_PATTERN == r"^[A-Z0-9][A-Z0-9.\-&]{0,14}$"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("SPY", "SPY"),
        ("aapl", "AAPL"),            # lowercase is upper-cased
        ("  msft \t", "MSFT"),       # surrounding whitespace stripped
        ("brk-b", "BRK-B"),
        ("BRK.B", "BRK.B"),          # NOT rewritten to BRK-B
        ("brk.b", "BRK.B"),          # case only; the dot is preserved
        ("T", "T"),                  # single character
        ("ABCDEFGHIJ", "ABCDEFGHIJ"),  # 10 characters
        ("ABCDEFGHIJKLMNO", "ABCDEFGHIJKLMNO"),  # exactly 15 characters (max)
        ("3M", "3M"),                # may start with a digit
        ("reliance.ns", "RELIANCE.NS"),  # exchange suffixes are kept exactly
        ("TATAMOTORS.NS", "TATAMOTORS.NS"),  # 13 characters
        ("m&m.ns", "M&M.NS"),        # '&' is allowed
        ("VOD.L", "VOD.L"),
        ("7203.T", "7203.T"),
    ],
)
def test_normalize_ticker_valid(raw: str, expected: str) -> None:
    assert normalize_ticker(raw) == expected


def test_normalize_ticker_never_substitutes_share_class_spelling() -> None:
    assert normalize_ticker("BRK.B") != "BRK-B"
    assert normalize_ticker("BF.B") == "BF.B"


@pytest.mark.parametrize("raw", ["", "   ", "\t\n"])
def test_normalize_ticker_empty(raw: str) -> None:
    with pytest.raises(InvalidTickerError, match="a ticker symbol, for example SPY or AAPL"):
        normalize_ticker(raw)


@pytest.mark.parametrize(
    "raw",
    ["^GSPC", "AAPL$", "AA PL", "-ABC", ".A", "&M", "EUR=X", "SPY/", "ÄAPL", "A_B"],
)
def test_normalize_ticker_invalid_characters(raw: str) -> None:
    with pytest.raises(InvalidTickerError, match="not a valid ticker"):
        normalize_ticker(raw)


def test_invalid_character_message_names_the_character() -> None:
    with pytest.raises(InvalidTickerError) as info:
        normalize_ticker("^GSPC")
    assert "'^'" in str(info.value)
    assert "SPY" in str(info.value)  # remedy: use an ETF


def test_normalize_ticker_too_long() -> None:
    with pytest.raises(InvalidTickerError, match="too long"):
        normalize_ticker("ABCDEFGHIJKLMNOP")  # 16 characters


@pytest.mark.parametrize("raw", [None, 123, b"SPY"])
def test_normalize_ticker_non_string(raw: object) -> None:
    with pytest.raises(InvalidTickerError):
        normalize_ticker(raw)  # type: ignore[arg-type]


def test_invalid_ticker_is_research_error() -> None:
    with pytest.raises(ResearchError):
        normalize_ticker("")


def test_provider_symbol_hint_only_suggests() -> None:
    hint = provider_symbol_hint("BRK.B")
    assert hint is not None and "BRK-B" in hint and "never substitutes" in hint
    assert provider_symbol_hint("AAPL") is None


@pytest.mark.parametrize("symbol", ["VOD.L", "RELIANCE.NS", "M&M.NS", "7203.T", "SHOP.TO", "BRK-B"])
def test_exchange_suffixes_get_no_share_class_hint(symbol: str) -> None:
    # '.L', '.NS', '.T' are Yahoo's own exchange suffixes: suggesting VOD-L would be wrong.
    assert provider_symbol_hint(symbol) is None


# ----------------------------------------------------------------------------- dates


def test_valid_range_strings(fixed_today: date) -> None:
    start, end, notes = validate_date_range("2016-01-01", "2026-09-29", today=fixed_today)
    assert (start, end, notes) == (date(2016, 1, 1), date(2026, 9, 29), [])


def test_date_and_datetime_inputs(fixed_today: date) -> None:
    start, end, _ = validate_date_range(date(2016, 1, 1), datetime(2020, 5, 5, 15, 30), today=fixed_today)
    assert start == date(2016, 1, 1)
    assert end == date(2020, 5, 5)
    start, _, _ = validate_date_range(pd.Timestamp("2017-03-04"), "2020-01-01", today=fixed_today)
    assert start == date(2017, 3, 4)


def test_end_none_resolves_to_today(fixed_today: date) -> None:
    start, end, notes = validate_date_range("2016-01-01", None, today=fixed_today)
    assert end == fixed_today
    assert len(notes) == 1 and fixed_today.isoformat() in notes[0]


def test_future_end_is_clamped_with_note(fixed_today: date) -> None:
    _, end, notes = validate_date_range("2016-01-01", "2027-06-30", today=fixed_today)
    assert end == fixed_today
    assert any("clamped" in n and "2027-06-30" in n for n in notes)


def test_start_after_end_rejected(fixed_today: date) -> None:
    with pytest.raises(InvalidDateRangeError, match="earlier than"):
        validate_date_range("2020-01-01", "2019-01-01", today=fixed_today)


def test_start_equal_end_rejected(fixed_today: date) -> None:
    with pytest.raises(InvalidDateRangeError):
        validate_date_range("2020-01-01", "2020-01-01", today=fixed_today, min_span_days=0)


def test_start_in_future_rejected(fixed_today: date) -> None:
    with pytest.raises(InvalidDateRangeError, match="future"):
        validate_date_range("2026-10-01", None, today=fixed_today)


def test_minimum_span_boundary(fixed_today: date) -> None:
    # The minimum is the basic-analysis floor (about 63 sessions = 92 calendar days), not a year:
    # a basic analysis over a recent window is allowed; the tier is decided from the loaded sessions.
    assert MIN_RANGE_DAYS == 92
    # 2026-06-29 -> 2026-09-29 is exactly 92 calendar days
    start, end, _ = validate_date_range("2026-06-29", "2026-09-29", today=fixed_today)
    assert (end - start).days == 92
    # one day shorter (91 days) must fail, with a message that explains the floor and the remedy
    with pytest.raises(InvalidDateRangeError, match="91 calendar days") as info:
        validate_date_range("2026-06-30", "2026-09-29", today=fixed_today)
    text = str(info.value)
    assert "at least 92 are required" in text and "63 trading sessions" in text
    assert "Choose an earlier start date" in text and "walk-forward" not in text


def test_custom_min_span(fixed_today: date) -> None:
    start, end, _ = validate_date_range("2026-08-01", "2026-09-01", today=fixed_today, min_span_days=30)
    assert (start, end) == (date(2026, 8, 1), date(2026, 9, 1))


def test_clamped_end_can_make_range_too_short(fixed_today: date) -> None:
    # end is clamped to 2026-09-29, leaving only 29 days
    with pytest.raises(InvalidDateRangeError):
        validate_date_range("2026-08-31", "2027-12-31", today=fixed_today)


@pytest.mark.parametrize("bad", ["01/02/2016", "2016-13-01", "yesterday", "2016-01-01xyz", ""])
def test_unparseable_dates(bad: str, fixed_today: date) -> None:
    with pytest.raises(InvalidDateRangeError, match="YYYY-MM-DD"):
        validate_date_range(bad, None, today=fixed_today)


def test_start_before_1970_rejected(fixed_today: date) -> None:
    with pytest.raises(InvalidDateRangeError, match="too early"):
        validate_date_range("1960-01-01", None, today=fixed_today)


# ----------------------------------------------------------------------------- index


def test_to_session_index_keeps_exchange_local_date() -> None:
    # Midnight in Tokyo is 15:00 UTC on the *previous* day. Dropping the time zone must keep
    # the exchange-local date; a UTC conversion would shift every session back by one day.
    tokyo = pd.DatetimeIndex(["2024-01-04 00:00", "2024-01-05 00:00"]).tz_localize("Asia/Tokyo")
    out = to_session_index(tokyo)
    assert list(out.strftime("%Y-%m-%d")) == ["2024-01-04", "2024-01-05"]
    # A late-evening New York stamp (04:00 UTC next day) also keeps its local date.
    ny = pd.DatetimeIndex(["2024-01-02 23:00"]).as_unit("s").tz_localize("America/New_York")
    assert to_session_index(ny)[0] == pd.Timestamp("2024-01-02")


def test_to_session_index_canonical_form() -> None:
    idx = pd.DatetimeIndex(["2024-01-02 09:30", "2024-01-03 16:00"]).as_unit("s")
    out = to_session_index(idx)
    assert out.tz is None
    assert out.name == "date"
    assert out.unit == INDEX_UNIT
    assert (out == out.normalize()).all()
    assert list(out.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03"]


# ----------------------------------------------------------------------------- review additions


@pytest.mark.parametrize(
    ("raw", "ascii_upper"),
    [("spı", "SPI"), ("straße", "STRASSE"), ("ﬁ", "FI")],
)
def test_non_ascii_input_is_rejected_not_case_mapped(raw: str, ascii_upper: str) -> None:
    # The hazard: Unicode upper-casing maps these to *different, valid-looking ASCII symbols*
    # (dotless i -> I, sharp s -> SS, the fi ligature -> FI). Accepting them would silently
    # substitute a ticker the user never typed.
    assert raw.upper() == ascii_upper
    with pytest.raises(InvalidTickerError, match="not a valid ticker"):
        normalize_ticker(raw)


@pytest.mark.parametrize(
    "today",
    [date(2026, 9, 29), datetime(2026, 9, 29, 23, 59), pd.Timestamp("2026-09-29 08:00"), "2026-09-29"],
)
def test_today_accepts_date_like_values(today) -> None:
    # A datetime 'today' used to raise TypeError (date vs datetime comparison).
    start, end, _ = validate_date_range("2016-01-01", "2030-01-01", today=today)
    assert (start, end) == (date(2016, 1, 1), date(2026, 9, 29))   # clamped to the DATE of today


# ----------------------------------------------------------------------------- universe

from src.data.universe import (  # noqa: E402 - grouped with the tests that use it
    BENCHMARK_CHOICES,
    TICKER_UNIVERSE,
    company_name,
    format_choice,
    parse_choice,
    search_universe,
)

BRIEF_SYMBOLS = (
    "SPY QQQ IWM DIA TLT GLD XLK XLF XLE XLV AAPL MSFT NVDA AMZN GOOGL META TSLA BRK-B JPM V MA "
    "UNH JNJ PG KO PEP WMT COST HD DIS NFLX AMD INTC CSCO ORCL CRM ADBE XOM CVX BAC PFE MRK BA "
    "CAT GE MCD NKE T VZ"
).split()


def test_universe_contains_required_symbols_once_and_all_are_valid() -> None:
    symbols = [s for s, _ in TICKER_UNIVERSE]
    assert len(symbols) == len(set(symbols))                    # no duplicates
    assert set(BRIEF_SYMBOLS) <= set(symbols)
    assert 40 <= len(symbols) <= 70                             # "about 50"
    for symbol, name in TICKER_UNIVERSE:
        assert normalize_ticker(symbol) == symbol                # canonical, never rewritten
        assert name and name == name.strip()
    assert set(BENCHMARK_CHOICES) == {"SPY", "QQQ", "IWM", "DIA"}
    assert BENCHMARK_CHOICES[0] == "SPY"                         # default benchmark first
    assert set(BENCHMARK_CHOICES) <= set(symbols)


def test_search_ranking_exact_then_prefix_then_substring_then_name() -> None:
    # "T": exact symbol T first; then symbols starting with T in list order (TLT, TSLA, TXN);
    # then symbols containing T elsewhere; name-only matches (e.g. "AT&T" is also exact) last.
    res = [s for s, _ in search_universe("t")]
    assert res[0] == "T"
    assert res[1:4] == ["TLT", "TSLA", "TXN"]
    assert res.index("XLK") > res.index("TXN")                   # contains no 'T' -> name match only
    # name search is case-insensitive
    assert [s for s, _ in search_universe("apple")] == ["AAPL"]
    # empty / blank query returns the whole list in order
    assert search_universe("  ") == TICKER_UNIVERSE


def test_search_treats_dot_and_hyphen_alike_but_never_rewrites() -> None:
    res = search_universe("brk.b")
    assert res[0] == ("BRK-B", "Berkshire Hathaway Inc. (Class B)")   # a result the user may pick
    assert normalize_ticker("brk.b") == "BRK.B"                       # validation never rewrites


def test_format_and_parse_choice_round_trip() -> None:
    assert format_choice("AAPL") == "AAPL — Apple Inc."
    assert parse_choice(format_choice("AAPL")) == "AAPL"
    assert format_choice("ZZZZ") == "ZZZZ" and parse_choice("ZZZZ") == "ZZZZ"
    assert company_name("MSFT") == "Microsoft Corporation" and company_name("ZZZZ") is None
    for symbol, _ in TICKER_UNIVERSE:
        assert parse_choice(format_choice(symbol)) == symbol


def test_to_session_index_parses_only_iso_text() -> None:
    out = to_session_index(pd.Index(["2024-01-02", "2024-01-03"]))
    assert list(out.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03"] and out.unit == INDEX_UNIT
    with pytest.raises(ValueError):
        to_session_index(pd.Index(["01/02/2024"]))     # ambiguous (Jan 2 or Feb 1?) -> not guessed
    with pytest.raises(ValueError):
        to_session_index(pd.RangeIndex(3))              # integers are not dates
