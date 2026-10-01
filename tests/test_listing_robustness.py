"""Robustness for any listing: calendars, time zones, instrument types and provider quirks.

* A listing that trades Sunday to Thursday (Riyadh, Qatar, Cairo) against a Monday-Friday benchmark:
  with same-date alignment every 20/60-session benchmark window contains a missing day, so those
  benchmark inputs are entirely missing; they are left out with a warning instead of crashing the
  gradient-boosting fit ("window shape cannot be larger than input array shape").
* A listing whose exchange closes before the benchmark's (Tokyo, London, Riyadh vs New York): each
  session uses the benchmark's previous close, the latest one known at the listing's close.
* Instrument types that are not stocks or ETFs (crypto, currencies, futures, indices, options) are
  refused with a plain message; mutual funds stay allowed.
* Provider placeholder bars (zero volume, prices copied from the previous close) are removed.
* Job messages: no repeated title in compare rows; a listing with no usable bars says what to do.
* The short profile's calibration window: shortened (and so the refit schedule) only between 558
  and about 620 sessions (docs/methodology.md section 14).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.api.jobs import NO_USABLE_DATA_TITLE, failure_message, row_error_text
from src.api.models import Message
from src.config import BACKTEST_HORIZON, ResearchConfig
from src.data.errors import DataQualityError, InvalidTickerError
from src.data.loader import DataMeta
from src.data.providers import MarketDataProvider, empty_provider_metadata
from src.data.quality import clean_and_validate, placeholder_bar_mask
from src.data.synthetic import generate_synthetic_ohlcv
from src.features.engineering import BENCHMARK_FEATURES, align_benchmark_close, build_features
from src.models.walkforward import plan_calibration_size
from src.pipeline import (
    UNSUPPORTED_INSTRUMENT_TYPES,
    benchmark_closes_later,
    check_instrument_type,
    run_research,
    short_profile_config,
    unusable_benchmark_features,
)

TODAY = date(2026, 9, 29)
SUN_THU = "Sun Mon Tue Wed Thu"
NY = {"currency": "USD", "exchange": "NYSEArca", "instrument_type": "ETF", "exchange_timezone": "America/New_York",
      "trading_period_start": "2026-09-28T09:30:00-04:00", "trading_period_end": "2026-09-28T16:00:00-04:00"}
RIYADH = {"currency": "SAR", "exchange": "Saudi", "instrument_type": "EQUITY", "exchange_timezone": "Asia/Riyadh",
          "trading_period_start": "2026-09-28T10:00:00+03:00", "trading_period_end": "2026-09-28T15:00:00+03:00"}


class MetaFrameProvider(MarketDataProvider):
    """Market-mode provider serving fixed frames with provider metadata (no network)."""

    name = "metaframes"
    is_synthetic = False
    reports_metadata = True
    adjustment = "test frames"

    def __init__(self, frames: dict[str, pd.DataFrame], metadata: dict[str, dict]) -> None:
        self.frames, self.metadata = frames, metadata

    def version(self) -> str:
        return "metaframes 1.0"

    def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        f = self.frames[ticker]
        f = f.loc[(f.index >= pd.Timestamp(start)) & (f.index <= pd.Timestamp(end))].copy()
        f.attrs["notes"] = []
        f.attrs["provider_metadata"] = {**empty_provider_metadata(), **self.metadata.get(ticker, {})}
        return f


def _sun_thu_frame(n: int, end: str = "2026-06-30") -> pd.DataFrame:
    """``n`` synthetic bars on a Sunday-Thursday calendar (values from the weekday generator)."""
    base = generate_synthetic_ohlcv("SAUDI", date(2018, 1, 1), date(2026, 6, 30), 5).iloc[-n:]
    idx = pd.bdate_range(end=end, periods=n, freq="C", weekmask=SUN_THU, name="date").as_unit("us")
    return base.set_axis(idx)


def _meta(**fields) -> DataMeta:
    base = dict(ticker="X", provider="p", provider_version="1", is_synthetic=False, retrieved_at="2026-09-28T00:00Z",
                requested_start="2016-01-01", requested_end="2026-09-28", first_date="2016-01-04",
                last_date="2026-09-25", n_rows=10, adjustment="", snapshot_hash="", from_cache=False)
    return DataMeta(**{**base, **fields})


def _config(ticker: str, benchmark: str | None, start: str = "2016-01-01") -> ResearchConfig:
    return ResearchConfig().with_updates(data={"mode": "market", "ticker": ticker, "benchmark": benchmark,
                                               "start": start, "end": "2026-06-30"})


# ---------------------------------------------------------------------------------------
# Benchmark alignment
# ---------------------------------------------------------------------------------------
def test_asof_alignment_uses_the_previous_benchmark_close() -> None:
    bench = pd.DataFrame({"close": [10.0, 11.0, 12.0, 13.0, 14.0]},
                         index=pd.DatetimeIndex(["2026-09-21", "2026-09-22", "2026-09-23", "2026-09-24",
                                                 "2026-09-25"]))        # Mon-Fri
    stock = pd.DatetimeIndex(["2026-09-20", "2026-09-21", "2026-09-22", "2026-09-27", "2026-09-28"])  # Sun..Mon
    same = align_benchmark_close(bench, stock)
    assert same.isna().tolist() == [True, False, False, True, True]
    asof = align_benchmark_close(bench, stock, asof_before=True)
    # Sunday 20th: nothing before it (NaN); Monday 21st: nothing strictly before (NaN); Tuesday 22nd:
    # Monday's close; Sunday 27th and Monday 28th: Friday 25th's close (the latest known)
    assert asof.iloc[:2].isna().all() and asof.iloc[2:].tolist() == [10.0, 14.0, 14.0]
    assert asof.name == "bench_close"


def test_benchmark_closes_later_compares_the_closes_in_utc() -> None:
    ny, riyadh = _meta(**NY), _meta(**RIYADH)
    tokyo = _meta(exchange_timezone="Asia/Tokyo", trading_period_end="2026-09-29T15:30:00+09:00")
    london = _meta(exchange_timezone="Europe/London", trading_period_end="2026-09-28T16:30:00+01:00")
    toronto = _meta(exchange_timezone="America/Toronto", trading_period_end="2026-09-28T16:00:00-04:00")
    for stock in (riyadh, tokyo, london):
        assert benchmark_closes_later(stock, ny)
    assert not benchmark_closes_later(toronto, ny)           # the same instant: same-date alignment
    assert not benchmark_closes_later(ny, ny) and not benchmark_closes_later(ny, london)
    assert not benchmark_closes_later(_meta(), ny)           # no metadata (e.g. an old cache entry)
    assert not benchmark_closes_later(_meta(is_synthetic=True, **RIYADH), ny)
    assert not benchmark_closes_later(riyadh, None)


def test_unusable_benchmark_features() -> None:
    idx = pd.bdate_range("2020-01-01", periods=400)
    feats = pd.DataFrame({"rv_20": np.linspace(0.1, 0.2, 400), "bench_mom_20": np.linspace(0, 1, 400),
                          "bench_rv_20": np.nan, "corr_bench_60": np.r_[np.full(300, np.nan),
                                                                         np.linspace(0, 1, 100)]}, index=idx)
    # bench_rv_20: never computed; corr_bench_60: missing in every row of the first training window
    assert unusable_benchmark_features(feats, 252) == ["bench_rv_20", "corr_bench_60"]
    assert unusable_benchmark_features(feats.drop(columns=["bench_rv_20"]), 350) == []


@pytest.mark.slow
def test_sunday_to_thursday_listing_runs_without_the_dead_benchmark_inputs() -> None:
    """2222.SR-like calendar, no exchange metadata (same-date alignment): bench_rv_20 and corr_bench_60 are
    missing on every row, are left out with a warning, and the run completes."""
    stock = _sun_thu_frame(700)
    spy = generate_synthetic_ohlcv("SPY", date(2015, 1, 1), date(2026, 6, 30), 11)
    provider = MetaFrameProvider({"SAUDI.SR": stock, "SPY": spy}, {"SAUDI.SR": {"currency": "SAR"}})
    feats = build_features(stock, spy, include_benchmark=True)
    assert feats["bench_rv_20"].notna().sum() == 0 and feats["corr_bench_60"].notna().sum() == 0
    r = run_research(_config("SAUDI.SR", "SPY"), provider=provider, today=TODAY)
    assert r.tier == "short"
    assert not {"bench_rv_20", "corr_bench_60"} & set(r.features.columns)
    assert "bench_mom_20" in r.features.columns and r.benchmark_features_used
    assert any(w.startswith("Calendar check:") for w in r.warnings)   # no exchange times: the old warning
    warning = next(w for w in r.warnings if "could not be computed and were left out" in w)
    assert "bench_rv_20" in warning and "corr_bench_60" in warning and "SAUDI.SR" in warning
    for wf in r.forecasts.values():
        assert np.isfinite(wf.latest.point)


@pytest.mark.slow
def test_listing_that_closes_before_the_benchmark_uses_its_previous_close() -> None:
    """With exchange metadata (Riyadh 15:00 vs New York 16:00), every session takes SPY's previous close:
    no Sunday gaps, nothing from after the listing's close, and the run says so."""
    stock = _sun_thu_frame(700)
    spy = generate_synthetic_ohlcv("SPY", date(2015, 1, 1), date(2026, 6, 30), 11)
    provider = MetaFrameProvider({"SAUDI.SR": stock, "SPY": spy}, {"SAUDI.SR": RIYADH, "SPY": NY})
    r = run_research(_config("SAUDI.SR", "SPY"), provider=provider, today=TODAY)
    assert set(BENCHMARK_FEATURES) <= set(r.features.columns)
    assert not any("could not be computed" in w for w in r.warnings)
    assert any("SPY closes after SAUDI.SR's exchange" in n and "previous close" in n for n in r.notes)
    # SPY's Fridays are not missing SAUDI.SR data: a plain note, not a calendar warning
    assert not any(w.startswith("Calendar check") for w in r.warnings)
    assert any(n.startswith("Calendar check: SAUDI.SR trades on a different exchange calendar from SPY")
               for n in r.notes)
    expected = build_features(r.prices, r.benchmark_prices, include_benchmark=True, benchmark_asof_before=True)
    pd.testing.assert_series_equal(r.features["bench_rv_20"], expected["bench_rv_20"].loc[r.features.index])
    assert r.features["bench_rv_20"].notna().mean() > 0.95


def test_us_listings_keep_the_same_date_alignment() -> None:
    """Same time zone: the exact pre-existing path (golden numbers are unaffected)."""
    assert not benchmark_closes_later(_meta(**{**NY, "instrument_type": "EQUITY"}), _meta(**NY))


# ---------------------------------------------------------------------------------------
# Instrument types
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", sorted(UNSUPPORTED_INSTRUMENT_TYPES))
def test_non_equity_instruments_are_refused_plainly(kind: str) -> None:
    with pytest.raises(InvalidTickerError) as info:
        check_instrument_type(_meta(ticker="BTC-USD", instrument_type=kind))
    text = str(info.value)
    assert "BTC-USD" in text and "stocks and ETFs" in text and "Nothing was substituted" in text
    msg = failure_message(info.value)
    assert msg.title == "Invalid ticker" and msg.text == text


@pytest.mark.parametrize("kind", ["EQUITY", "ETF", "MUTUALFUND", None])
def test_stocks_etfs_funds_and_unknown_types_pass(kind) -> None:
    check_instrument_type(_meta(instrument_type=kind))


def test_a_typed_crypto_symbol_stops_before_any_modelling() -> None:
    frame = generate_synthetic_ohlcv("BTC-USD", date(2016, 1, 1), date(2026, 6, 30), 3)
    provider = MetaFrameProvider({"BTC-USD": frame}, {"BTC-USD": {"currency": "USD",
                                                                  "instrument_type": "CRYPTOCURRENCY"}})
    with pytest.raises(InvalidTickerError, match="cryptocurrency"):
        run_research(_config("BTC-USD", None), provider=provider, today=TODAY)


# ---------------------------------------------------------------------------------------
# Placeholder bars
# ---------------------------------------------------------------------------------------
def test_placeholder_bars_are_removed_with_a_warning() -> None:
    frame = generate_synthetic_ohlcv("NPN.JO", date(2025, 11, 3), date(2026, 3, 31), 2)
    holiday = ["2025-12-25", "2025-12-26", "2026-01-01"]
    for d in holiday:
        pos = frame.index.get_loc(pd.Timestamp(d))
        prev = frame.iloc[pos - 1]
        for col in ("open", "high", "low", "close"):
            frame.iloc[pos, frame.columns.get_loc(col)] = prev["close"]
        frame.iloc[pos, frame.columns.get_loc("raw_close")] = prev["raw_close"]
        frame.iloc[pos, frame.columns.get_loc("volume")] = 0.0
    mask = placeholder_bar_mask(frame)
    assert list(frame.index[mask].strftime("%Y-%m-%d")) == holiday
    clean, report = clean_and_validate(frame, "NPN.JO", 63)
    assert len(clean) == len(frame) - 3 and not set(holiday) & set(clean.index.strftime("%Y-%m-%d"))
    issue = next(i for i in report.issues if i.code == "placeholder_bars_removed")
    assert issue.count == 3 and issue.dates == holiday and "usually exchange holidays" in issue.message
    # synthetic data are never touched, and a genuine zero-volume day with a price change is kept
    same, rep = clean_and_validate(frame, "NPN.JO", 63, drop_placeholder_bars=False)
    assert len(same) == len(frame) and not any(i.code == "placeholder_bars_removed" for i in rep.issues)
    traded = frame.copy()
    traded.iloc[5, traded.columns.get_loc("volume")] = 0.0
    assert not placeholder_bar_mask(traded)[5]


# ---------------------------------------------------------------------------------------
# Job messages
# ---------------------------------------------------------------------------------------
def test_compare_rows_do_not_repeat_the_title() -> None:
    m = Message(kind="error", title="Not enough price history",
                text="Not enough price history for XAIW: only 34 usable daily sessions.")
    assert row_error_text(m) == "Not enough price history for XAIW: only 34 usable daily sessions."
    other = Message(kind="error", title="Invalid ticker", text="'^X' is not a valid ticker symbol.")
    assert row_error_text(other).startswith("Invalid ticker: '^X' is not")


def test_a_listing_without_usable_bars_says_what_to_do() -> None:
    frame = generate_synthetic_ohlcv("3LTS.L", date(2026, 1, 5), date(2026, 1, 5), 1)
    frame.loc[:, ["open", "high", "low", "close"]] = np.nan
    with pytest.raises(DataQualityError) as info:
        clean_and_validate(frame, "3LTS.L", 63)
    msg = failure_message(info.value)
    assert msg.title == NO_USABLE_DATA_TITLE == "No usable price data"
    assert msg.text.startswith("No usable price observations remain for 3LTS.L")
    assert "delisted" in msg.text and "nothing was substituted" in msg.text
    generic = failure_message(DataQualityError("The price data for X is missing required columns: close."))
    assert generic.title == "The research run could not be completed"


# ---------------------------------------------------------------------------------------
# Short profile: the documented calibration band
# ---------------------------------------------------------------------------------------
def test_short_profile_calibration_is_shortened_only_below_about_621_sessions() -> None:
    """Modelling rows = sessions - 60 (warm-up). From 558 sessions the 20-session walk-forward runs with a
    shortened calibration window (63-125 rows, with a warning); from 621 it is the full 126 rows, so the
    refit schedule no longer depends on the total history (methodology section 14)."""
    model = short_profile_config(ResearchConfig()).model
    cal_558, w_558 = plan_calibration_size(558 - 60, BACKTEST_HORIZON, model)
    cal_620, w_620 = plan_calibration_size(620 - 60, BACKTEST_HORIZON, model)
    cal_621, w_621 = plan_calibration_size(621 - 60, BACKTEST_HORIZON, model)
    assert (cal_558, cal_620, cal_621) == (63, 125, 126)
    assert w_558 and w_620 and w_621 == []
