"""Tests for the deterministic synthetic OHLCV generator and SyntheticProvider."""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis

from src.data.loader import compute_snapshot_hash
from src.data.providers import SyntheticProvider, YFinanceProvider, get_provider
from src.data.quality import clean_and_validate
from src.data.synthetic import (
    MARKET_DRIFT,
    STANDARD_COLUMNS,
    SYNTHETIC_EPOCH,
    generate_synthetic_ohlcv,
    ticker_crc,
    ticker_params,
)
from src.data.universe import TICKER_UNIVERSE

START, END = date(2016, 1, 1), date(2026, 9, 29)


@pytest.fixture(scope="module")
def spy() -> pd.DataFrame:
    return generate_synthetic_ohlcv("SPY", START, END, seed=7)


def _log_returns(df: pd.DataFrame) -> pd.Series:
    return np.log(df["close"]).diff().dropna()


# ----------------------------------------------------------------------------- determinism


def test_identical_inputs_give_identical_frames_and_hashes(spy: pd.DataFrame) -> None:
    again = generate_synthetic_ohlcv("SPY", START, END, seed=7)
    pd.testing.assert_frame_equal(spy, again, check_exact=True)
    assert compute_snapshot_hash(spy) == compute_snapshot_hash(again)


def test_ticker_case_is_normalised() -> None:
    a = generate_synthetic_ohlcv("aapl", date(2020, 1, 1), date(2021, 1, 1), seed=3)
    b = generate_synthetic_ohlcv("AAPL", date(2020, 1, 1), date(2021, 1, 1), seed=3)
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_different_seed_or_ticker_changes_data(spy: pd.DataFrame) -> None:
    h = compute_snapshot_hash(spy)
    assert compute_snapshot_hash(generate_synthetic_ohlcv("SPY", START, END, seed=8)) != h
    assert compute_snapshot_hash(generate_synthetic_ohlcv("QQQ", START, END, seed=7)) != h
    # a shorter range is a different snapshot (one row fewer) ...
    assert compute_snapshot_hash(generate_synthetic_ohlcv("SPY", START, date(2026, 9, 28), seed=7)) != h


def test_history_does_not_depend_on_requested_range(spy: pd.DataFrame) -> None:
    # ... but the rows it shares with the longer range are bit-identical: extending 'end'
    # appends sessions without rewriting history (like real end-of-day data), and a later
    # 'start' is a pure slice. With end=None ("today") the demo history must not change daily.
    shorter = generate_synthetic_ohlcv("SPY", START, date(2026, 9, 28), seed=7)
    pd.testing.assert_frame_equal(spy.loc[shorter.index], shorter, check_exact=True)
    later = generate_synthetic_ohlcv("SPY", date(2016, 1, 4), END, seed=7)
    pd.testing.assert_frame_equal(spy.loc[later.index], later, check_exact=True)
    inner = generate_synthetic_ohlcv("SPY", date(2020, 3, 2), date(2021, 3, 1), seed=7)
    pd.testing.assert_frame_equal(spy.loc[inner.index], inner, check_exact=True)
    # also for a range that ends BEFORE the price anchor date, and one from the epoch
    old = generate_synthetic_ohlcv("SPY", date(1990, 1, 1), date(2000, 12, 29), seed=7)
    full = generate_synthetic_ohlcv("SPY", SYNTHETIC_EPOCH, END, seed=7)
    pd.testing.assert_frame_equal(full.loc[old.index], old, check_exact=True)
    pd.testing.assert_frame_equal(full.loc[spy.index], spy, check_exact=True)


def test_stock_and_benchmark_share_factor_even_with_different_ranges() -> None:
    stock = generate_synthetic_ohlcv("AAPL", date(2018, 1, 1), END, seed=7)
    bench_full = generate_synthetic_ohlcv("SPY", START, END, seed=7)
    bench_part = generate_synthetic_ohlcv("SPY", date(2018, 1, 1), END, seed=7)
    r_stock = _log_returns(stock)
    corr_full = r_stock.corr(_log_returns(bench_full).loc[r_stock.index])
    corr_part = r_stock.corr(_log_returns(bench_part).loc[r_stock.index])
    assert corr_full == corr_part and corr_full > 0.3


def test_price_anchor_and_epoch_bounds() -> None:
    # The close on the anchor session (Mon 2016-01-04) is the ticker's start_price, whatever
    # range is requested; exp(log(P0) + 0) can differ from P0 only in the last bit.
    p0 = ticker_params("MSFT", 3).start_price
    for s, e in [(date(2015, 6, 1), date(2016, 6, 1)), (date(2016, 1, 4), date(2030, 1, 1))]:
        df = generate_synthetic_ohlcv("MSFT", s, e, seed=3)
        assert df.loc["2016-01-04", "close"] == pytest.approx(p0, rel=1e-13)
    first = generate_synthetic_ohlcv("MSFT", SYNTHETIC_EPOCH, date(1970, 1, 9), seed=3)
    assert first.index[0] == pd.Timestamp("1970-01-02") and len(first) == 6
    with pytest.raises(ValueError, match="1970-01-02"):
        generate_synthetic_ohlcv("MSFT", date(1969, 12, 31), date(1971, 1, 1), seed=3)


def test_ticker_hash_is_crc32_not_python_hash() -> None:
    import zlib

    assert ticker_crc("SPY") == zlib.crc32(b"SPY")
    assert ticker_params("SPY", 7) == ticker_params("SPY", 7)
    assert ticker_params("SPY", 7) != ticker_params("SPY", 8)


def test_shared_market_factor_correlates_tickers_within_a_seed() -> None:
    a = _log_returns(generate_synthetic_ohlcv("AAPL", START, END, seed=7))
    b = _log_returns(generate_synthetic_ohlcv("XOM", START, END, seed=7))
    c = _log_returns(generate_synthetic_ohlcv("XOM", START, END, seed=99))
    assert a.corr(b) > 0.3          # same seed -> common market factor
    assert abs(a.corr(c)) < 0.1     # different seed -> independent market factor


def test_provider_matches_generator_and_labels_data() -> None:
    provider = SyntheticProvider(seed=11)
    frame = provider.fetch("msft", date(2020, 1, 1), date(2022, 1, 1))
    direct = generate_synthetic_ohlcv("MSFT", date(2020, 1, 1), date(2022, 1, 1), seed=11)
    pd.testing.assert_frame_equal(frame, direct, check_exact=True)
    assert provider.name == "synthetic" and provider.is_synthetic
    assert provider.adjustment == "Synthetic prices with no corporate actions (SYNTHETIC DEMO DATA)"
    assert any("SYNTHETIC DEMO DATA" in note for note in frame.attrs["notes"])
    assert "seed 11" in provider.version() and "numpy" in provider.version()


def test_get_provider_is_explicit() -> None:
    assert isinstance(get_provider("synthetic", synthetic_seed=5), SyntheticProvider)
    assert get_provider("synthetic", synthetic_seed=5).seed == 5
    assert isinstance(get_provider("market"), YFinanceProvider)
    assert isinstance(get_provider("yfinance"), YFinanceProvider)
    with pytest.raises(ValueError):
        get_provider("demo")


# ----------------------------------------------------------------------------- calendar and schema


def test_weekday_calendar_covers_requested_range(spy: pd.DataFrame) -> None:
    expected = pd.bdate_range(START, END)
    assert spy.index.equals(pd.DatetimeIndex(expected, name="date"))
    assert spy.index[0] == pd.Timestamp("2016-01-01")    # a Friday: included
    assert spy.index[-1] == pd.Timestamp("2026-09-29")   # a Tuesday: included (inclusive end)
    assert (spy.index.dayofweek < 5).all()
    # start on a Saturday -> first session is the following Monday
    sat = generate_synthetic_ohlcv("SPY", date(2024, 1, 6), date(2024, 1, 12), seed=1)
    assert list(sat.index.strftime("%Y-%m-%d")) == [
        "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12"]


def test_schema(spy: pd.DataFrame) -> None:
    assert list(spy.columns) == list(STANDARD_COLUMNS)
    assert all(dtype == np.float64 for dtype in spy.dtypes)
    assert spy.index.name == "date" and spy.index.tz is None and spy.index.unit == "us"
    assert spy.index.is_monotonic_increasing and spy.index.is_unique


def test_empty_range_and_bad_arguments() -> None:
    empty = generate_synthetic_ohlcv("SPY", date(2024, 1, 6), date(2024, 1, 7), seed=1)  # Sat-Sun
    assert empty.empty and list(empty.columns) == list(STANDARD_COLUMNS)
    with pytest.raises(ValueError):
        generate_synthetic_ohlcv("SPY", date(2024, 2, 1), date(2024, 1, 1), seed=1)
    with pytest.raises(ValueError):
        generate_synthetic_ohlcv("SPY", date(2024, 1, 1), date(2024, 2, 1), seed=-1)
    with pytest.raises(ValueError):
        SyntheticProvider(seed=-3)


def test_generation_is_fast() -> None:
    t0 = time.perf_counter()
    generate_synthetic_ohlcv("NVDA", START, END, seed=7)
    assert time.perf_counter() - t0 < 1.0


# ----------------------------------------------------------------------------- consistency


@pytest.mark.parametrize("ticker", ["SPY", "AAPL", "TSLA", "KO", "BRK-B"])
def test_ohlc_consistency(ticker: str) -> None:
    df = generate_synthetic_ohlcv(ticker, START, END, seed=7)
    assert (df[["open", "high", "low", "close"]] > 0).all().all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["high"] > df["low"]).all()
    assert (df["volume"] >= 1).all() and (df["volume"] == np.round(df["volume"])).all()
    assert (df["raw_close"] == df["close"]).all()
    assert (df["adj_factor"] == 1.0).all()
    assert (df["dividends"] == 0.0).all() and (df["splits"] == 0.0).all()


def test_open_is_previous_close_times_gap(spy: pd.DataFrame) -> None:
    # overnight gap + intraday move reproduce the close-to-close return exactly
    r = np.log(spy["close"]).diff().iloc[1:]
    gap = np.log(spy["open"] / spy["close"].shift(1)).iloc[1:]
    intraday = np.log(spy["close"] / spy["open"]).iloc[1:]
    np.testing.assert_allclose((gap + intraday).to_numpy(), r.to_numpy(), atol=1e-12)
    # the overnight gap carries a minority of the variance (phi = 0.25 by design)
    share = gap.var() / r.var()
    assert 0.12 < share < 0.40


@pytest.mark.parametrize("ticker", ["SPY", "AAPL", "MSFT", "KO"])
def test_synthetic_data_passes_quality_checks(ticker: str) -> None:
    df = generate_synthetic_ohlcv(ticker, START, END, seed=7)
    clean, report = clean_and_validate(df, ticker, min_sessions=1300)
    assert report.issues == []
    assert len(clean) == len(df)


# ----------------------------------------------------------------------------- realism


def test_plausible_volatility_levels() -> None:
    ann_vols = []
    for symbol, _ in TICKER_UNIVERSE[:20]:
        r = _log_returns(generate_synthetic_ohlcv(symbol, START, END, seed=7))
        ann_vols.append(r.std() * np.sqrt(252))
        rv60 = np.sqrt(252 * (r**2).rolling(60).mean()).dropna()
        assert rv60.quantile(0.05) > 0.05, symbol
        assert rv60.quantile(0.95) < 0.90, symbol
        assert r.abs().max() < 0.40, symbol   # no single-day move that the quality check would flag
    ann = np.array(ann_vols)
    assert ((ann > 0.10) & (ann < 0.45)).all(), ann


@pytest.mark.parametrize("seed", [0, 1, 123])
def test_plausible_volatility_levels_for_other_seeds(seed: int) -> None:
    # Realism must not hinge on the default seed. Theoretical range (module docstring):
    # sd^2 = beta^2 * E[m^2 h] + idio^2 with E[m^2 h] ~ (0.79 * 0.14^2 + 0.21 * 0.28^2) = 0.032,
    # beta in [0.6, 1.4], idio in [0.08, 0.30] -> sd between ~13% and ~39% annualised.
    for symbol, _ in TICKER_UNIVERSE[::4]:
        r = _log_returns(generate_synthetic_ohlcv(symbol, START, END, seed=seed))
        ann = r.std() * np.sqrt(252)
        assert 0.10 < ann < 0.45, (seed, symbol, ann)
        assert r.abs().max() < 0.40, (seed, symbol)


def test_high_volatility_episodes_exist(spy: pd.DataFrame) -> None:
    r = _log_returns(spy)
    rv20 = np.sqrt(252 * (r**2).rolling(20).mean()).dropna()
    assert rv20.max() > 1.5 * rv20.median()
    assert rv20.quantile(0.99) > 1.3 * rv20.quantile(0.50)


def test_fat_tails_and_volatility_clustering() -> None:
    pooled_kurt, acf_sq, acf_abs = [], [], []
    for symbol in ["SPY", "AAPL", "MSFT", "JPM", "XOM", "KO"]:
        r = _log_returns(generate_synthetic_ohlcv(symbol, START, END, seed=7)).to_numpy()
        pooled_kurt.append(kurtosis(r))                  # excess kurtosis (normal = 0)
        sq, ab = r**2, np.abs(r)
        acf_sq.append(np.corrcoef(sq[1:], sq[:-1])[0, 1])
        acf_abs.append(np.mean([np.corrcoef(ab[k:], ab[:-k])[0, 1] for k in range(1, 11)]))
    assert min(pooled_kurt) > 1.0            # fat tails
    assert min(acf_sq) > 0.02                # squared returns autocorrelated
    assert min(acf_abs) > 0.05               # |r| persistence over 1..10 lags


def test_volume_rises_with_absolute_return(spy: pd.DataFrame) -> None:
    r = np.log(spy["close"]).diff()
    corr = np.log(spy["volume"]).corr(r.abs())
    assert corr > 0.2


def test_drift_parameter_is_slightly_positive_for_every_universe_ticker() -> None:
    # expected annual log drift = beta * MARKET_DRIFT + alpha with beta >= 0.6 and alpha >= -0.02,
    # so it is at least 0.6 * 0.06 - 0.02 = 0.016 > 0 and at most 1.4 * 0.06 + 0.03 = 0.114.
    for symbol, _ in TICKER_UNIVERSE:
        p = ticker_params(symbol, 7)
        drift = p.beta * MARKET_DRIFT + p.alpha
        assert 0.016 <= drift <= 0.114, (symbol, drift)
