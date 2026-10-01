"""Data-quality cleaning and validation of standard price frames.

:func:`clean_and_validate` performs a small, fully reported set of operations and never
fills, interpolates or otherwise fabricates observations:

1. Drop rows whose date is missing - ``invalid_dates_removed`` (warning).
2. Sort by date (stable, so "first occurrence" keeps its meaning) - ``unsorted_input`` (info).
3. Drop duplicate dates, keeping the first occurrence - ``duplicates_removed`` (warning).
4. Drop rows with a missing, non-finite or non-positive open/high/low/close -
   ``invalid_price_rows_removed`` (warning).
4b. Market data only: drop provider placeholder bars (zero volume, open = high = low = close,
   provider close equal to the previous close; Yahoo inserts them on some non-US exchanges'
   holidays) - ``placeholder_bars_removed`` (warning). They are not trading sessions: kept, they
   would add zero returns to volatility windows and count toward horizons and tiers.

The remaining checks only *flag* rows (they are kept):

5. ``missing_sessions``: gaps of >= 2 consecutive missing weekdays between two rows.
   Single missing weekdays are not flagged because they are almost always exchange
   holidays; the price of that simplicity is that an isolated missing session on a normal
   trading day goes undetected (no exchange calendar is used).
6. ``ohlc_inconsistent``: ``high < low``, or open/close more than 0.5% outside
   ``[low, high]`` (i.e. ``x > high * 1.005`` or ``x < low * 0.995``).
7. ``suspicious_return``: ``|ln(close_t / close_{t-1})| > 0.40`` between consecutive rows.
8. ``zero_volume``: volume exactly 0 (Yahoo Finance reports missing volume as 0);
   ``invalid_volume``: volume missing or negative.
9. ``stale_prices``: runs of >= 5 consecutive identical provider closes (``raw_close``).

Finally :class:`DataQualityError` is raised when no rows remain and
:class:`InsufficientHistoryError` when fewer than ``min_sessions`` rows remain (the research
pipeline loads with ``min_sessions = BASIC_MIN_SESSIONS = 63``, the floor of a basic analysis;
the analysis tier is decided afterwards from the clean history, see :mod:`src.pipeline`).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from src.config import BASIC_MIN_SESSIONS, TRADING_DAYS
from src.data.errors import DataQualityError, InsufficientHistoryError
from src.data.validation import INDEX_UNIT, STANDARD_COLUMNS, to_session_index

logger = logging.getLogger(__name__)

Severity = Literal["info", "warning", "error"]

PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")

SUSPICIOUS_LOG_RETURN = 0.40
OHLC_TOLERANCE = 0.005
STALE_RUN_LENGTH = 5
MISSING_GAP_WEEKDAYS = 2
MAX_REPORTED_DATES = 10


@dataclass
class QualityIssue:
    """One data-quality finding. ``dates`` holds at most 10 ISO dates as examples."""

    severity: Severity
    code: str
    message: str
    count: int = 0
    dates: list[str] = field(default_factory=list)


@dataclass
class QualityReport:
    """Summary of the cleaning of one ticker's price frame."""

    ticker: str
    n_raw: int
    n_clean: int
    issues: list[QualityIssue]
    first_date: str | None
    last_date: str | None

    def has_errors(self) -> bool:
        """True if any issue has severity ``"error"``."""
        return any(issue.severity == "error" for issue in self.issues)

    def has_warnings(self) -> bool:
        """True if any issue has severity ``"warning"`` or ``"error"``."""
        return any(issue.severity in ("warning", "error") for issue in self.issues)

    def to_dict(self) -> dict:
        """JSON-serialisable representation."""
        return {
            "ticker": self.ticker,
            "n_raw": int(self.n_raw),
            "n_clean": int(self.n_clean),
            "first_date": self.first_date,
            "last_date": self.last_date,
            "issues": [asdict(issue) for issue in self.issues],
        }

    def summary_frame(self) -> pd.DataFrame:
        """One row per issue: severity, code, message, count, dates (comma-separated)."""
        rows = [
            {
                "severity": issue.severity,
                "code": issue.code,
                "message": issue.message,
                "count": int(issue.count),
                "dates": ", ".join(issue.dates),
            }
            for issue in self.issues
        ]
        return pd.DataFrame(rows, columns=["severity", "code", "message", "count", "dates"])


def trading_span(sessions: int) -> str:
    """Plain duration of ``sessions`` trading sessions: "3 months" below one year, else "5.2 years".

    Uses 252 sessions per year and 21 per month (the project's conventions).
    """
    if sessions < TRADING_DAYS:
        months = max(1, round(sessions / 21))
        return f"{months} month{'s' if months != 1 else ''}"
    return f"{sessions / TRADING_DAYS:.1f} years"


def _iso(dates: pd.DatetimeIndex | list[pd.Timestamp], limit: int = MAX_REPORTED_DATES) -> list[str]:
    return [pd.Timestamp(d).strftime("%Y-%m-%d") for d in list(dates)[:limit]]


def _examples_suffix(dates: list[str], total: int) -> str:
    if not dates:
        return ""
    more = f" (first {len(dates)} of {total} shown)" if total > len(dates) else ""
    return f" Dates: {', '.join(dates)}{more}."


def _prepare(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Validate the schema and return a float64 copy with the canonical index."""
    missing = [c for c in STANDARD_COLUMNS if c not in df.columns]
    if missing:
        raise DataQualityError(
            f"The price data for {ticker} is missing required columns: {', '.join(missing)}."
        )
    out = df.loc[:, list(STANDARD_COLUMNS)].copy()
    try:
        out = out.astype("float64")
    except (TypeError, ValueError) as exc:
        raise DataQualityError(
            f"The price data for {ticker} contains non-numeric values ({exc})."
        ) from exc
    try:
        out.index = to_session_index(out.index)
    except (TypeError, ValueError) as exc:
        raise DataQualityError(f"The price data for {ticker} has an invalid date index ({exc}).") from exc
    return out


def _weekday_gaps(index: pd.DatetimeIndex) -> tuple[list[str], int, int]:
    """Gaps of >= MISSING_GAP_WEEKDAYS weekdays strictly between consecutive sessions.

    Returns (first missing weekday of each gap, number of gaps, total missing weekdays).
    """
    if len(index) < 2:
        return [], 0, 0
    days = index.values.astype("datetime64[D]")
    prev, nxt = days[:-1], days[1:]
    between = np.busday_count(prev + np.timedelta64(1, "D"), nxt)
    gap_pos = np.flatnonzero(between >= MISSING_GAP_WEEKDAYS)
    first_missing = [
        str(np.busday_offset(prev[p] + np.timedelta64(1, "D"), 0, roll="forward")) for p in gap_pos
    ]
    return first_missing, int(gap_pos.size), int(between[gap_pos].sum())


def _stale_runs(raw_close: np.ndarray, index: pd.DatetimeIndex) -> tuple[list[str], int, int, int]:
    """Runs of >= STALE_RUN_LENGTH consecutive identical values.

    Returns (run start dates, number of runs, longest run, rows in runs).
    """
    n = raw_close.size
    if n < STALE_RUN_LENGTH:
        return [], 0, 0, 0
    same_as_prev = np.zeros(n, dtype=bool)
    same_as_prev[1:] = raw_close[1:] == raw_close[:-1]  # NaN never equals NaN
    run_id = np.cumsum(~same_as_prev)  # 1-based run labels
    lengths = np.bincount(run_id)
    long_runs = np.flatnonzero(lengths >= STALE_RUN_LENGTH)
    if long_runs.size == 0:
        return [], 0, 0, 0
    starts = [int(np.argmax(run_id == rid)) for rid in long_runs]
    return (
        _iso(index[starts]),
        int(long_runs.size),
        int(lengths[long_runs].max()),
        int(lengths[long_runs].sum()),
    )


def placeholder_bar_mask(frame: pd.DataFrame) -> np.ndarray:
    """Rows that are provider placeholders, not trading sessions: volume exactly 0, open = high =
    low = close, and a provider close (``raw_close``) equal to the previous row's.

    Yahoo Finance inserts such bars on some non-US exchanges' holidays (prices copied from the
    previous close). The first row has no previous close and is never flagged. Exact equality is
    used: a session with any price change or any volume is never a placeholder.
    """
    o, h, lo, c = (frame[col].to_numpy(dtype=float) for col in PRICE_COLUMNS)
    vol = frame["volume"].to_numpy(dtype=float)
    raw = frame["raw_close"].to_numpy(dtype=float)
    prev = np.concatenate([[np.nan], raw[:-1]])
    return (vol == 0) & (o == h) & (h == lo) & (lo == c) & (raw == prev)


def clean_and_validate(df: pd.DataFrame, ticker: str, min_sessions: int,
                       drop_placeholder_bars: bool = True) -> tuple[pd.DataFrame, QualityReport]:
    """Clean a standard price frame and report every data-quality finding.

    Returns ``(clean_frame, report)``. ``clean_frame`` has the standard columns (float64),
    a strictly increasing, unique ``datetime64[us]`` index named ``"date"``, only rows
    with finite positive open/high/low/close, and empty ``attrs`` (provider notes travel in
    :class:`src.data.loader.DataMeta`, so a fresh download and a cache hit return identical
    frames). Nothing is filled or interpolated. With ``drop_placeholder_bars`` (market data;
    the loader turns it off for synthetic data) provider placeholder bars
    (:func:`placeholder_bar_mask`) are removed with a warning.

    Raises
    ------
    DataQualityError
        if the schema is invalid or no usable rows remain.
    InsufficientHistoryError
        if fewer than ``min_sessions`` rows remain. The message states the sessions
        available, since when, the sessions needed and remedies. The exception carries
        ``n_available``, ``n_required``, ``first_date``, ``last_date`` and ``report``.
    """
    n_raw = int(len(df))
    issues: list[QualityIssue] = []
    frame = _prepare(df, ticker)
    frame.attrs = {}

    # 1. missing dates (removed first so a NaT row cannot make sorted input look unsorted)
    nat = frame.index.isna()
    if nat.any():
        frame = frame.loc[~nat]
        issues.append(QualityIssue("warning", "invalid_dates_removed",
                                   f"Removed {int(nat.sum())} row(s) without a valid date.", int(nat.sum())))

    # 2. sort (stable)
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index(kind="mergesort")
        issues.append(QualityIssue("info", "unsorted_input",
                                   "The provider returned rows out of date order; they were sorted by date."))

    # 3. duplicates (keep first)
    dup = frame.index.duplicated(keep="first")
    if dup.any():
        dup_dates = frame.index[dup].unique()
        shown = _iso(dup_dates)
        issues.append(QualityIssue(
            "warning", "duplicates_removed",
            f"Removed {int(dup.sum())} duplicate row(s) for {len(dup_dates)} date(s); "
            "the first occurrence of each date was kept." + _examples_suffix(shown, len(dup_dates)),
            int(dup.sum()), shown,
        ))
        frame = frame.loc[~dup]

    # 4. invalid prices (drop, never fill)
    prices = frame.loc[:, list(PRICE_COLUMNS)].to_numpy()
    invalid = ~(np.isfinite(prices) & (prices > 0)).all(axis=1)
    if invalid.any():
        bad_dates = frame.index[invalid]
        shown = _iso(bad_dates)
        issues.append(QualityIssue(
            "warning", "invalid_price_rows_removed",
            f"Removed {int(invalid.sum())} row(s) with missing, non-finite or non-positive "
            "open/high/low/close prices. Nothing was filled or interpolated, so the return on the "
            "next available session spans the gap." + _examples_suffix(shown, int(invalid.sum())),
            int(invalid.sum()), shown,
        ))
        frame = frame.loc[~invalid]

    # 4b. placeholder bars (market data): no trading, prices copied from the previous close
    if drop_placeholder_bars and len(frame) > 1:
        placeholder = placeholder_bar_mask(frame)
        if placeholder.any():
            shown = _iso(frame.index[placeholder])
            n_ph = int(placeholder.sum())
            issues.append(QualityIssue(
                "warning", "placeholder_bars_removed",
                f"Removed {n_ph} placeholder bar(s) with no trading (zero volume, prices equal to the previous "
                "close, usually exchange holidays). They are not trading sessions, so they would add zero "
                "returns to volatility estimates." + _examples_suffix(shown, n_ph),
                n_ph, shown,
            ))
            frame = frame.loc[~placeholder]

    frame.index = pd.DatetimeIndex(frame.index, name="date", freq=None).as_unit(INDEX_UNIT)
    n_clean = int(len(frame))
    first = frame.index[0].strftime("%Y-%m-%d") if n_clean else None
    last = frame.index[-1].strftime("%Y-%m-%d") if n_clean else None

    if n_clean == 0:
        issues.append(QualityIssue("error", "no_usable_data",
                                   f"No usable price observations remain for {ticker}."))
        report = QualityReport(ticker, n_raw, 0, issues, None, None)
        err = DataQualityError(
            f"No usable price observations remain for {ticker} after data-quality cleaning "
            f"({n_raw} raw row(s) received). Nothing was filled or fabricated; the data cannot be used."
        )
        err.report = report  # type: ignore[attr-defined]
        raise err

    issues.extend(_flag_issues(frame))

    report = QualityReport(ticker, n_raw, n_clean, issues, first, last)
    if n_clean < min_sessions:
        what = "even a basic analysis" if min_sessions <= BASIC_MIN_SESSIONS else "the research protocol"
        message = (
            f"Not enough price history for {ticker}: only {n_clean} usable daily sessions are available "
            f"(from {first} to {last}), but {what} needs at least {min_sessions} sessions "
            f"(about {trading_span(min_sessions)} of trading). {ticker} may be newly listed: try again "
            f"later, when more sessions have traded. If the provider has older data, choose an earlier "
            f"start date (the provider's history for {ticker} may begin on {first})."
        )
        report.issues.append(QualityIssue("error", "insufficient_history", message, n_clean))
        err = InsufficientHistoryError(message)
        err.n_available = n_clean  # type: ignore[attr-defined]
        err.n_required = int(min_sessions)  # type: ignore[attr-defined]
        err.first_date = first  # type: ignore[attr-defined]
        err.last_date = last  # type: ignore[attr-defined]
        err.report = report  # type: ignore[attr-defined]
        raise err

    logger.info("%s: %d raw rows -> %d clean sessions (%s to %s), %d issue(s)",
                ticker, n_raw, n_clean, first, last, len(issues))
    return frame, report


def _flag_issues(frame: pd.DataFrame) -> list[QualityIssue]:
    """Checks 5-9 (flag only) on an already cleaned frame."""
    issues: list[QualityIssue] = []
    idx = frame.index

    # 5. missing sessions
    gap_dates, n_gaps, n_missing = _weekday_gaps(idx)
    if n_gaps:
        shown = gap_dates[:MAX_REPORTED_DATES]
        issues.append(QualityIssue(
            "warning", "missing_sessions",
            f"{n_gaps} gap(s) of {MISSING_GAP_WEEKDAYS} or more consecutive weekdays without data "
            f"({n_missing} weekdays in total). Some may be genuine market closures (for example "
            "Hurricane Sandy in October 2012); others may be missing data. Nothing was filled; the "
            "return after a gap spans several sessions. Single missing weekdays are not flagged "
            "because they are usually exchange holidays." + _examples_suffix(shown, n_gaps),
            n_gaps, shown,
        ))

    o, h, lo, c = (frame[col].to_numpy() for col in PRICE_COLUMNS)

    # 6. OHLC consistency
    upper, lower = h * (1.0 + OHLC_TOLERANCE), lo * (1.0 - OHLC_TOLERANCE)
    bad_ohlc = (h < lo) | (o > upper) | (o < lower) | (c > upper) | (c < lower)
    if bad_ohlc.any():
        shown = _iso(idx[bad_ohlc])
        issues.append(QualityIssue(
            "warning", "ohlc_inconsistent",
            f"{int(bad_ohlc.sum())} row(s) where high < low, or the open/close lies more than "
            f"{OHLC_TOLERANCE:.1%} outside the day's low-high range. The rows were kept; range-based "
            "features on these days are unreliable." + _examples_suffix(shown, int(bad_ohlc.sum())),
            int(bad_ohlc.sum()), shown,
        ))

    # 7. suspicious returns (consecutive rows)
    if len(c) > 1:
        log_ret = np.abs(np.diff(np.log(c)))
        suspicious = np.flatnonzero(log_ret > SUSPICIOUS_LOG_RETURN) + 1
        if suspicious.size:
            shown = _iso(idx[suspicious])
            issues.append(QualityIssue(
                "warning", "suspicious_return",
                f"{suspicious.size} daily log return(s) with |r| > {SUSPICIOUS_LOG_RETURN:.2f} "
                f"(a move above +{np.expm1(SUSPICIOUS_LOG_RETURN):.0%} or below "
                f"{np.expm1(-SUSPICIOUS_LOG_RETURN):.0%}). They may be genuine or data errors such as an "
                "unadjusted split. They were kept and will influence volatility estimates."
                + _examples_suffix(shown, int(suspicious.size)),
                int(suspicious.size), shown,
            ))

    # 8. volume
    vol = frame["volume"].to_numpy()
    zero = vol == 0
    if zero.any():
        shown = _iso(idx[zero])
        issues.append(QualityIssue(
            "warning", "zero_volume",
            f"{int(zero.sum())} session(s) with zero reported volume (Yahoo Finance reports missing "
            "volume as 0). The rows were kept; volume-based features on these days are unreliable."
            + _examples_suffix(shown, int(zero.sum())),
            int(zero.sum()), shown,
        ))
    bad_vol = ~np.isfinite(vol) | (vol < 0)
    if bad_vol.any():
        shown = _iso(idx[bad_vol])
        issues.append(QualityIssue(
            "warning", "invalid_volume",
            f"{int(bad_vol.sum())} session(s) with missing or negative volume. The rows were kept; "
            "volume values were not filled." + _examples_suffix(shown, int(bad_vol.sum())),
            int(bad_vol.sum()), shown,
        ))

    # 9. stale prices
    run_dates, n_runs, longest, n_rows = _stale_runs(frame["raw_close"].to_numpy(), idx)
    if n_runs:
        shown = run_dates[:MAX_REPORTED_DATES]
        issues.append(QualityIssue(
            "warning", "stale_prices",
            f"{n_runs} run(s) of at least {STALE_RUN_LENGTH} consecutive identical closing prices "
            f"({n_rows} rows in total, longest {longest} sessions). Repeated prices can indicate stale "
            "or illiquid quotes. The rows were kept." + _examples_suffix(shown, n_runs),
            n_runs, shown,
        ))
    return issues


def check_calendar_alignment(
    stock_index: pd.DatetimeIndex,
    bench_index: pd.DatetimeIndex,
    ticker: str,
    benchmark: str,
) -> QualityIssue | None:
    """Sessions on which the benchmark traded but the stock has no row.

    Only benchmark sessions inside the stock's own span ``[first, last]`` are
    considered: before the stock's first session it did not exist in the data, and after its
    last session there is no later stock return that could span the gap (for example the
    benchmark's latest bar was final while the stock's was still excluded as unfinished, or
    the stock was delisted; the loader's coverage notes report short histories). Returns
    ``None`` if there are none.
    """
    if len(stock_index) == 0 or len(bench_index) == 0:
        return None
    stock = to_session_index(stock_index).dropna()
    bench = to_session_index(bench_index).dropna()
    if len(stock) == 0 or len(bench) == 0:
        return None
    first, last = stock.min(), stock.max()
    candidates = bench[(bench >= first) & (bench <= last)].unique()
    missing = candidates.difference(stock)
    if len(missing) == 0:
        return None
    shown = _iso(missing)
    return QualityIssue(
        "warning", "calendar_mismatch",
        f"{len(missing)} session(s) on which {benchmark} traded but {ticker} has no data "
        f"(counting between {ticker}'s first and last sessions, {first.strftime('%Y-%m-%d')} to "
        f"{last.strftime('%Y-%m-%d')}). Benchmark features are aligned to {ticker}'s dates without "
        f"filling, so the {ticker} return after such a session spans more than one day."
        + _examples_suffix(shown, len(missing)),
        len(missing), shown,
    )
