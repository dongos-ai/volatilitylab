"""Tests for ``src.backtesting.comparison.run_strategy_comparison``."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.backtesting.comparison import (
    ADJUSTED_PRICE_DISCLOSURE,
    STRATEGY_KEYS,
    StrategyComparison,
    run_strategy_comparison,
    subperiod_result,
)
from src.backtesting.risk import METRIC_KEYS, compute_metrics
from src.config import BacktestConfig
from src.data.errors import InsufficientHistoryError
from tests.conftest import make_price_frame

N = 700
ML_START = 100   # first row with an ML forecast (the binding constraint)
HIST_START = 40  # first row with a historical-vol forecast


@pytest.fixture
def inputs() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    prices = make_price_frame(n=N, seed=3)
    i = np.arange(N)
    hist = pd.Series(0.08 + 0.10 * np.abs(np.sin(i / 15)), index=prices.index)
    ml = pd.Series(0.09 + 0.08 * np.abs(np.cos(i / 20)), index=prices.index)
    hist.iloc[:HIST_START] = np.nan
    ml.iloc[:ML_START] = np.nan
    return prices, ml, hist


@pytest.fixture
def comp(inputs) -> StrategyComparison:
    prices, ml, hist = inputs
    return run_strategy_comparison(prices, ml, hist, BacktestConfig(), holdout_start=prices.index[500])


def test_identical_dates_from_first_common_signal_to_last_session(comp, inputs):
    prices = inputs[0]
    expected = prices.index[ML_START:]
    assert comp.start == prices.index[ML_START]
    assert comp.end == prices.index[-1]
    for group in (comp.net, comp.gross):
        assert set(group) == set(STRATEGY_KEYS)
        for res in group.values():
            assert res.daily.index.equals(expected)
            # day 0 is all cash and nothing trades
            assert res.daily["equity"].iloc[0] == 100_000.0
            assert res.daily["shares"].iloc[0] == 0.0
            assert not res.daily["traded"].iloc[0]


def test_signals_are_executed_one_session_later(comp, inputs):
    prices, ml, hist = inputs
    dates = prices.index[ML_START:]
    for key, forecast in (("vt_ml", ml), ("vt_hist", hist)):
        expected = (0.10 / forecast.reindex(dates)).clip(0, 1).to_numpy()
        signal = comp.net[key].daily["signal_weight"].to_numpy()
        assert np.isnan(signal[0])
        np.testing.assert_allclose(signal[1:], expected[:-1], rtol=0, atol=1e-15)
    # the first fill happens at the open of the session after the start, never on day 0
    for key in STRATEGY_KEYS:
        assert comp.net[key].trades["date"].iloc[0] == dates[1]
        assert comp.net[key].trades["fill"].iloc[0] == "open"


def test_buy_and_hold_is_one_entry_plus_liquidation(comp):
    trades = comp.net["buy_hold"].trades
    assert trades["action"].tolist() == ["BUY", "LIQUIDATE"]
    assert (comp.net["buy_hold"].daily["signal_weight"].iloc[1:] == 1.0).all()
    np.testing.assert_allclose(comp.net["buy_hold"].daily["weight"].iloc[1:-1], 1.0, atol=1e-12)


def test_gross_has_no_costs_and_ends_above_net(comp):
    for key in STRATEGY_KEYS:
        net, gross = comp.net[key], comp.gross[key]
        assert gross.total_costs == 0.0
        assert net.total_costs > 0.0
        assert gross.final_equity > net.final_equity
        # identical trade decisions: costs never change when a strategy trades
        assert net.trades["date"].tolist() == gross.trades["date"].tolist()
    assert comp.metrics_gross.loc["vt_ml", "total_costs"] == 0.0


def test_metric_tables_have_contract_shape(comp):
    for frame in (comp.metrics_net, comp.metrics_gross, comp.metrics_holdout):
        assert frame.index.tolist() == list(STRATEGY_KEYS)
        assert frame.columns.tolist() == METRIC_KEYS
    assert comp.metrics_display["net"].shape == comp.metrics_net.shape
    assert comp.metrics_notes["net"].shape == comp.metrics_net.shape
    assert comp.metrics_net.loc["buy_hold", "avg_exposure"] == pytest.approx(1.0, abs=1e-12)
    assert comp.metrics_net.loc["buy_hold", "n_trades"] == 2
    assert comp.metrics_net.loc["vt_ml", "n_days"] == N - ML_START - 1


def test_holdout_metrics_are_rebased_at_the_holdout_start(comp, inputs):
    prices = inputs[0]
    base = prices.index[500]
    assert comp.holdout_start == base
    for key in STRATEGY_KEYS:
        net = comp.net[key]
        eq = net.daily["equity"]
        sub = comp.holdout_results[key]
        assert sub.daily.index[0] == base
        assert sub.daily["equity"].iloc[0] == pytest.approx(100_000.0, rel=1e-12)
        # holdout cumulative return = E_end / E_base - 1 on the original curve
        assert comp.metrics_holdout.loc[key, "cumulative_return"] == pytest.approx(eq.iloc[-1] / eq.loc[base] - 1, rel=1e-10)
        assert comp.metrics_holdout.loc[key, "n_days"] == N - 1 - 500
        # only costs/trades strictly after the base close count, as a fraction of E_base
        later_costs = net.daily["cost"].loc[net.daily.index > base].sum()
        assert comp.metrics_holdout.loc[key, "total_costs_pct"] == pytest.approx(later_costs / eq.loc[base], rel=1e-10)
        assert comp.metrics_holdout.loc[key, "n_trades"] == (net.trades["date"] > base).sum()
        # positions held at the base close carry in: same weights, no re-entry trade
        np.testing.assert_allclose(sub.daily["weight"], net.daily["weight"].loc[base:], atol=1e-12)
    assert comp.metrics_holdout.loc["buy_hold", "n_trades"] == 1  # only the final liquidation


def test_holdout_excludes_trades_made_on_the_base_session(comp, inputs):
    # Choose a holdout start on which vt_ml actually trades at the open. That trade was driven
    # by the previous (pre-holdout) close, is already reflected in the base equity, and must not
    # be counted in the holdout's trades or costs.
    prices, ml, hist = inputs
    trade_dates = comp.net["vt_ml"].trades["date"]
    base = trade_dates[trade_dates > prices.index[450]].iloc[0]
    sub_comp = run_strategy_comparison(prices, ml, hist, BacktestConfig(), holdout_start=base)
    net = sub_comp.net["vt_ml"]
    eq_base = net.daily["equity"].loc[base]
    assert net.daily.loc[base, "cost"] > 0
    assert sub_comp.metrics_holdout.loc["vt_ml", "n_trades"] == (net.trades["date"] > base).sum()
    later_costs = net.daily["cost"].loc[net.daily.index > base].sum()
    assert sub_comp.metrics_holdout.loc["vt_ml", "total_costs"] == pytest.approx(later_costs * 100_000.0 / eq_base, rel=1e-10)
    holdout_daily = sub_comp.holdout_results["vt_ml"].daily
    assert holdout_daily["cost"].iloc[0] == 0.0 and not holdout_daily["traded"].iloc[0]
    assert np.isnan(holdout_daily["daily_return"].iloc[0])


def test_holdout_start_between_sessions_uses_next_session(inputs):
    prices, ml, hist = inputs
    saturday = prices.index[500] + pd.Timedelta(days=(5 - prices.index[500].weekday()) % 7)
    assert saturday.weekday() == 5
    comp = run_strategy_comparison(prices, ml, hist, BacktestConfig(), holdout_start=saturday)
    assert comp.holdout_start == prices.index[prices.index > saturday][0]
    early = run_strategy_comparison(prices, ml, hist, BacktestConfig(), holdout_start=prices.index[0])
    assert early.holdout_start == early.start
    assert any("precedes the backtest start" in w for w in early.warnings)
    none = run_strategy_comparison(prices, ml, hist, BacktestConfig(), holdout_start=None)
    assert none.metrics_holdout is None and none.holdout_start is None


def test_holdout_results_are_a_consistent_rebased_portfolio(comp, inputs):
    # Re-basing multiplies every currency amount and the share count by k = capital / E_base.
    # The re-based portfolio must still satisfy equity = cash + shares * close on every row and
    # earn exactly the original returns after the base close.
    prices = inputs[0]
    base = comp.holdout_start
    close = prices["close"].loc[base:]
    for key in STRATEGY_KEYS:
        full = comp.net[key].daily.loc[base:]
        sub = comp.holdout_results[key].daily
        k = 100_000.0 / full["equity"].iloc[0]
        np.testing.assert_allclose(sub["shares"], full["shares"] * k, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sub["cash"], full["cash"] * k, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(sub["holdings_value"], sub["shares"] * close, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(sub["equity"], sub["cash"] + sub["shares"] * close, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(sub["daily_return"].iloc[1:], full["daily_return"].iloc[1:], rtol=1e-12, atol=1e-15)
        trades = comp.holdout_results[key].trades
        full_trades = comp.net[key].trades
        full_trades = full_trades.loc[full_trades["date"] > base].reset_index(drop=True)
        np.testing.assert_allclose(trades["shares"], full_trades["shares"] * k, rtol=1e-12)
        np.testing.assert_allclose(trades["cost"], full_trades["cost"] * k, rtol=1e-12)


def test_subperiod_result_scaling_is_exact_for_the_first_session():
    prices = make_price_frame(n=60, seed=8)
    idx = prices.index
    ml = pd.Series(0.15, index=idx)
    comp = run_strategy_comparison(prices, ml, ml, BacktestConfig(rebalance_band=0.0))
    full = comp.net["vt_ml"]
    same = subperiod_result(full, idx[0])
    np.testing.assert_allclose(same.daily["equity"], full.daily["equity"], rtol=1e-12)
    assert len(same.trades) == len(full.trades)


def test_annual_returns_compound_to_the_total_return(comp):
    years = comp.annual_returns.index.tolist()
    assert years == sorted(set(comp.net["vt_ml"].daily.index.year))
    for key in STRATEGY_KEYS:
        total = comp.net[key].final_equity / 100_000.0
        assert np.prod(1 + comp.annual_returns[key].to_numpy()) == pytest.approx(total, rel=1e-12)


def test_cost_sensitivity(comp):
    cs = comp.cost_sensitivity
    assert cs.index.names == ["cost_bps", "strategy"]
    assert cs.index.get_level_values("cost_bps").unique().tolist() == [0.0, 5.0, 10.0, 25.0, 50.0]
    assert {"sharpe", "cagr", "total_cost", "final_equity"} <= set(cs.columns)
    for key in STRATEGY_KEYS:
        finals = cs.xs(key, level="strategy")["final_equity"].to_numpy()
        assert np.all(np.diff(finals) < 0), key
        assert cs.loc[(0.0, key), "total_cost"] == 0.0
        # 0 bps reproduces the gross run; the default 1 + 4 = 5 bps reproduces the net run
        assert cs.loc[(0.0, key), "final_equity"] == pytest.approx(comp.gross[key].final_equity, rel=1e-12)
        assert cs.loc[(5.0, key), "final_equity"] == pytest.approx(comp.net[key].final_equity, rel=1e-12)
        assert cs.loc[(5.0, key), "total_cost"] == pytest.approx(comp.net[key].total_costs, rel=1e-12)


def test_cost_sensitivity_uses_the_same_metric_conventions_as_the_main_tables(inputs):
    # With a non-zero cash rate the Sharpe ratio depends on rf. The 5 bps row (= the 1 + 4 bps
    # default) must reproduce the net Sharpe/CAGR and the 0 bps row the gross ones.
    prices, ml, hist = inputs
    comp = run_strategy_comparison(prices, ml, hist, BacktestConfig(cash_rate_annual=0.03))
    cs = comp.cost_sensitivity
    for key in STRATEGY_KEYS:
        assert cs.loc[(5.0, key), "sharpe"] == pytest.approx(comp.metrics_net.loc[key, "sharpe"], rel=1e-12)
        assert cs.loc[(5.0, key), "cagr"] == pytest.approx(comp.metrics_net.loc[key, "cagr"], rel=1e-12)
        assert cs.loc[(0.0, key), "sharpe"] == pytest.approx(comp.metrics_gross.loc[key, "sharpe"], rel=1e-12)
    # and rf really matters here: the rf = 0 Sharpe of the same net run is different
    rf0 = compute_metrics(comp.net["vt_ml"], rf_annual=0.0)["sharpe"].value
    assert abs(rf0 - cs.loc[(5.0, "vt_ml"), "sharpe"]) > 1e-3


def test_assumptions_and_labels(comp):
    a = comp.assumptions
    assert a["price_adjustment"] == ADJUSTED_PRICE_DISCLOSURE
    assert a["price_adjustment"] == (
        "Fills use split- and dividend-adjusted open/close prices as a total-return approximation; "
        "these are not literal historical execution prices."
    )
    assert "illustrative" in a["costs_note"]
    assert a["target_vol"] == 0.10 and a["cost_per_side_bps"] == 5.0 and a["rebalance_band"] == 0.05
    assert a["cash_rate_annual"] == 0.0 and a["sharpe_rf_annual"] == 0.0
    assert "open of session t+1" in a["execution_convention"]
    assert "close" in a["exit_cost_convention"]
    assert "not a directional forecast" in a["interpretation"]
    json.dumps(a)  # the manifest must be able to store the assumptions verbatim
    # One display name per strategy key, and the chart layer's default legend names are the same
    # (src.visualization.charts copies them); the wording itself is display text.
    from src.backtesting.comparison import STRATEGY_KEYS, STRATEGY_LABELS
    from src.visualization.charts import STRATEGY_LABELS as CHART_LABELS

    assert comp.labels == STRATEGY_LABELS == CHART_LABELS
    assert list(comp.labels) == list(STRATEGY_KEYS) and all(v.strip() for v in comp.labels.values())
    assert len(set(comp.labels.values())) == len(comp.labels)


def test_missing_forecast_on_an_interior_date_means_no_signal_for_both_rules(inputs):
    prices, ml, hist = inputs
    ml = ml.copy()
    gap_date = prices.index[300]
    ml.loc[gap_date] = np.nan
    comp = run_strategy_comparison(prices, ml, hist, BacktestConfig(rebalance_band=0.0))
    next_day = prices.index[301]
    for key in ("vt_hist", "vt_ml"):
        d = comp.net[key].daily
        assert np.isnan(d.loc[next_day, "signal_weight"])
        assert not d.loc[next_day, "traded"]
    assert comp.net["buy_hold"].daily.loc[next_day, "signal_weight"] == 1.0
    assert any(w.startswith("1 session(s)") and "lack one of the forecasts" in w for w in comp.warnings)


def test_forecast_missing_only_on_the_last_session_needs_no_warning(inputs):
    # The target decided at the final close is never executed, so nothing is held back.
    prices, ml, hist = inputs
    ml = ml.copy()
    ml.iloc[-1] = np.nan
    comp = run_strategy_comparison(prices, ml, hist, BacktestConfig())
    assert comp.end == prices.index[-1]
    assert not any("lack one of the forecasts" in w for w in comp.warnings)


def test_non_positive_forecasts_are_not_signals(inputs):
    # Zero / negative forecasts are invalid (target/forecast would be inf or negative): they
    # neither start the backtest nor produce a target.
    prices, ml, hist = inputs
    ml = ml.copy()
    ml.iloc[ML_START:ML_START + 5] = 0.0
    ml.iloc[ML_START + 5] = -0.2
    hist = hist.copy()
    hist.iloc[300] = 0.0
    comp = run_strategy_comparison(prices, ml, hist, BacktestConfig(rebalance_band=0.0))
    assert comp.start == prices.index[ML_START + 6]
    for key in ("vt_hist", "vt_ml"):
        assert np.isnan(comp.net[key].daily.loc[prices.index[301], "signal_weight"])
        assert not comp.net[key].daily.loc[prices.index[301], "traded"]


def test_duplicate_forecast_dates_are_rejected_clearly(inputs):
    prices, ml, hist = inputs
    duplicated = pd.concat([ml, ml.iloc[[-1]]])
    with pytest.raises(ValueError, match="duplicate dates"):
        run_strategy_comparison(prices, duplicated, hist, BacktestConfig())


def test_changing_future_forecasts_does_not_change_past_equity(inputs):
    prices, ml, hist = inputs
    k = 400
    ml_changed = ml.copy()
    ml_changed.iloc[k:] = ml_changed.iloc[k:] * 3.0
    a = run_strategy_comparison(prices, ml, hist, BacktestConfig())
    b = run_strategy_comparison(prices, ml_changed, hist, BacktestConfig())
    cut = prices.index[k]
    ea, eb = a.net["vt_ml"].daily["equity"], b.net["vt_ml"].daily["equity"]
    pd.testing.assert_series_equal(ea.loc[:cut], eb.loc[:cut])
    assert ea.loc[prices.index[k + 1]] != eb.loc[prices.index[k + 1]]
    for key in ("buy_hold", "vt_hist"):
        pd.testing.assert_series_equal(a.net[key].daily["equity"], b.net[key].daily["equity"])


def test_zero_cost_config_makes_net_equal_gross(inputs):
    prices, ml, hist = inputs
    comp = run_strategy_comparison(prices, ml, hist, BacktestConfig(commission_bps=0.0, slippage_bps=0.0))
    for key in STRATEGY_KEYS:
        pd.testing.assert_series_equal(comp.net[key].daily["equity"], comp.gross[key].daily["equity"])


def test_config_is_respected(inputs):
    prices, ml, hist = inputs
    cfg = BacktestConfig(max_weight=0.5, cash_rate_annual=0.02, target_vol=0.2)
    comp = run_strategy_comparison(prices, ml, hist, cfg)
    for key in ("vt_hist", "vt_ml"):
        assert comp.net[key].daily["signal_weight"].max() <= 0.5
        assert comp.net[key].daily["exposure"].max() <= 0.5 + 0.06  # band 0.05 plus price drift
        expected = compute_metrics(comp.net[key], rf_annual=0.02, var_level=cfg.var_level)["sharpe"].value
        assert comp.metrics_net.loc[key, "sharpe"] == pytest.approx(expected, rel=1e-12)
    assert comp.net["buy_hold"].daily["signal_weight"].iloc[1:].eq(1.0).all()
    assert comp.assumptions["sharpe_rf_annual"] == 0.02


def test_risk_sizing_statistics(comp, inputs):
    rs = comp.risk_sizing
    assert rs.index.tolist() == list(STRATEGY_KEYS)
    assert not rs.loc["buy_hold", "targets_vol"] and rs.loc["vt_ml", "targets_vol"]
    assert rs.loc["buy_hold", "avg_exposure"] == pytest.approx(1.0, abs=1e-12)
    assert np.isnan(rs.loc["buy_hold", "pct_signals_at_cap"])
    # ml in [0.09, 0.17] > target 0.10 except near 0.09: weights 0.10/ml; cap hit only if ml <= 0.10
    ml_vals = inputs[1].iloc[ML_START:-1].to_numpy()
    assert rs.loc["vt_ml", "pct_signals_at_cap"] == pytest.approx(np.mean(ml_vals <= 0.10), abs=1e-12)
    for key in ("vt_hist", "vt_ml"):
        assert rs.loc[key, "avg_exposure"] < 1.0
    for key in STRATEGY_KEYS:
        assert rs.loc[key, "realized_vol"] == pytest.approx(comp.metrics_net.loc[key, "ann_vol"], rel=1e-12)
        assert rs.loc[key, "realized_to_target"] == pytest.approx(rs.loc[key, "realized_vol"] / 0.10, rel=1e-12)
        assert rs.loc[key, "n_rolling_windows"] == (N - ML_START - 1) - 63 + 1
        # rolling statistics re-derived independently: every block of 63 consecutive daily net
        # returns (sessions 1..n) -> sample std (ddof=1) * sqrt(252); then plain percentiles.
        r = comp.net[key].daily["daily_return"].to_numpy()[1:]
        vols = np.array([np.std(r[j:j + 63], ddof=1) * np.sqrt(252) for j in range(len(r) - 62)])
        assert rs.loc[key, "rolling_vol_median"] == pytest.approx(np.median(vols), rel=1e-9)
        assert rs.loc[key, "rolling_vol_p10"] == pytest.approx(np.percentile(vols, 10), rel=1e-9)
        assert rs.loc[key, "rolling_vol_p90"] == pytest.approx(np.percentile(vols, 90), rel=1e-9)
        assert rs.loc[key, "pct_windows_above_target"] == pytest.approx(np.mean(vols > 0.10), abs=1e-12)
        assert rs.loc[key, "mean_abs_deviation_from_target"] == pytest.approx(np.mean(np.abs(vols - 0.10)), rel=1e-9)


def test_errors_when_no_common_signal(inputs):
    prices, ml, hist = inputs
    with pytest.raises(InsufficientHistoryError):
        run_strategy_comparison(prices, ml * np.nan, hist, BacktestConfig())
    only_last = ml * np.nan
    only_last.iloc[-1] = 0.2
    with pytest.raises(InsufficientHistoryError):
        run_strategy_comparison(prices, only_last, hist, BacktestConfig())
