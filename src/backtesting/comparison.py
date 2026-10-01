"""Like-for-like comparison of buy-and-hold with two volatility-targeting rules.

Strategies (all long-only, stock + cash, identical dates, identical engine and costs)
------------------------------------------------------------------------------------
* ``buy_hold`` -- target weight 1.0 on every signal date: buys at the first open after the
  start and never trades again (the weight stays exactly 1 with zero cash) until the final
  exit.
* ``vt_hist`` -- ``w_t = clip(target_vol / hist_forecast_t, 0, max_weight)``.
* ``vt_ml``   -- ``w_t = clip(target_vol / ml_forecast_t, 0, max_weight)``.

The forecasts must be *historical out-of-sample* 20-session volatility forecasts (the
walk-forward predictions), each made at the close of its date ``t``. The resulting weight is
executed at the open of ``t+1`` by :func:`src.backtesting.engine.run_backtest`.

Dates
-----
A *signal date* is a session on which both forecasts are finite and positive. The backtest
starts on the first signal date (day 0, all cash, no trade) and ends on the last session in
``prices``; all three strategies use exactly these dates. If one forecast is missing on a
later date, *both* volatility-targeting strategies receive "no signal" for that date (they
hold their positions) so that neither is advantaged.

Volatility targeting here is a **risk-sizing experiment**, not a claim about direction:
lower exposure mechanically lowers volatility and drawdowns, so a smaller drawdown does not
by itself demonstrate forecasting skill. ``risk_sizing`` reports average exposure and how
realised volatility compares with the target to make that visible.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.backtesting.engine import (
    BacktestResult,
    CostModel,
    constant_weights,
    run_backtest,
    volatility_target_weights,
)
from src.backtesting.risk import annual_returns as _annual_returns
from src.backtesting.risk import compute_metrics, metrics_frames
from src.config import BACKTEST_HORIZON, TRADING_DAYS, BacktestConfig
from src.data.errors import InsufficientHistoryError

logger = logging.getLogger(__name__)

STRATEGY_KEYS: tuple[str, ...] = ("buy_hold", "vt_hist", "vt_ml")
STRATEGY_LABELS: dict[str, str] = {
    "buy_hold": "Buy & hold",
    "vt_hist": "Vol target · historical vol",
    "vt_ml": "Vol target · ML forecast",
}
ROLLING_VOL_WINDOW: int = 63

ADJUSTED_PRICE_DISCLOSURE: str = (
    "Fills use split- and dividend-adjusted open/close prices as a total-return approximation; "
    "these are not literal historical execution prices."
)
EXECUTION_CONVENTION: str = (
    "Each target weight is computed from forecasts available at the close of session t and is "
    "executed at the open of session t+1. The overnight move (close t to open t+1) accrues to the "
    "position held before the trade; only the intraday move (open to close of t+1) accrues to the "
    "new position. Trades are sized so that the post-cost weight equals the target exactly; with a "
    "rebalance band b > 0 no trade is made unless |target - current weight| > b (a target of 0 "
    "always exits in full, and a flat portfolio enters only when the target exceeds b). Day 0 is "
    "all cash."
)
EXIT_COST_CONVENTION: str = (
    "Any position still open on the last session is sold at that session's close and the same "
    "per-side cost rate is charged on the exit notional, so final equity is net of exit costs."
)
COSTS_NOTE: str = (
    "Default transaction costs (commission plus slippage, charged per side on traded notional) are "
    "illustrative assumptions, not measured costs for any broker or security."
)
INTERPRETATION_NOTE: str = (
    "Volatility targeting is a risk-sizing experiment, not a directional forecast. Lower average "
    "exposure mechanically reduces volatility and drawdowns; differences versus buy-and-hold do not "
    "by themselves demonstrate forecasting skill. Compare realised volatility with the target and "
    "with the historical-volatility rule on the same dates. These are simulated results, not "
    "trading recommendations."
)


@dataclass
class StrategyComparison:
    """Result of :func:`run_strategy_comparison` (contract fields first, extras after)."""

    start: pd.Timestamp
    end: pd.Timestamp
    holdout_start: pd.Timestamp | None
    net: dict[str, BacktestResult]
    gross: dict[str, BacktestResult]
    metrics_net: pd.DataFrame
    metrics_gross: pd.DataFrame
    metrics_holdout: pd.DataFrame | None
    annual_returns: pd.DataFrame
    cost_sensitivity: pd.DataFrame
    assumptions: dict
    labels: dict[str, str]
    #: formatted strings per section ("net", "gross", "holdout"), same shape as metrics_*
    metrics_display: dict[str, pd.DataFrame] = field(default_factory=dict)
    #: explanatory notes per section (None where there is no note)
    metrics_notes: dict[str, pd.DataFrame] = field(default_factory=dict)
    #: per strategy: exposure statistics and realised volatility versus the target
    risk_sizing: pd.DataFrame | None = None
    #: net results re-based at the holdout base session (None when no holdout)
    holdout_results: dict[str, BacktestResult] | None = None
    warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- helpers
def _valid_forecast(values: pd.Series) -> np.ndarray:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return np.isfinite(arr) & (arr > 0)


def common_signal_dates(prices_index: pd.DatetimeIndex, ml_forecast: pd.Series,
                        hist_forecast: pd.Series) -> pd.DatetimeIndex:
    """Sessions of ``prices_index`` where both forecasts are finite and positive."""
    ml = ml_forecast.reindex(prices_index)
    hist = hist_forecast.reindex(prices_index)
    mask = _valid_forecast(ml) & _valid_forecast(hist)
    return prices_index[mask]


def build_target_weights(dates: pd.DatetimeIndex, ml_forecast: pd.Series, hist_forecast: pd.Series,
                         cfg: BacktestConfig) -> dict[str, pd.Series]:
    """Target weights (decided at each close) for every strategy on ``dates``.

    Volatility-targeting weights are NaN ("no signal", hold) wherever either forecast is
    missing, so both rules act on exactly the same signal dates.
    """
    ml = ml_forecast.reindex(dates)
    hist = hist_forecast.reindex(dates)
    both = _valid_forecast(ml) & _valid_forecast(hist)
    w_hist = volatility_target_weights(hist, cfg.target_vol, cfg.max_weight)
    w_ml = volatility_target_weights(ml, cfg.target_vol, cfg.max_weight)
    w_hist = w_hist.where(both)
    w_ml = w_ml.where(both)
    return {
        "buy_hold": constant_weights(dates, 1.0),
        "vt_hist": w_hist.rename("target_weight"),
        "vt_ml": w_ml.rename("target_weight"),
    }


def _run_all(prices: pd.DataFrame, weights: dict[str, pd.Series], costs: CostModel,
             cfg: BacktestConfig) -> dict[str, BacktestResult]:
    return {
        key: run_backtest(
            prices,
            weights[key],
            costs,
            initial_capital=cfg.initial_capital,
            cash_rate_annual=cfg.cash_rate_annual,
            rebalance_band=cfg.rebalance_band,
            liquidate_at_end=cfg.liquidate_at_end,
            name=key,
        )
        for key in STRATEGY_KEYS
    }


def subperiod_result(result: BacktestResult, base_date: pd.Timestamp) -> BacktestResult:
    """Re-base a backtest at the close of ``base_date`` (used for holdout sub-period metrics).

    The slice starts with the equity at the close of ``base_date`` rescaled to the original
    initial capital; the first return is the next session's. Positions held at that close
    carry in unchanged (no re-entry trade or cost); trades and costs on or before
    ``base_date`` are excluded. Because every trade in the engine is proportional to the
    portfolio value, scaling all currency columns and share counts by the same factor gives
    exactly the portfolio that would have started from the initial capital with the
    carried-in weight.
    """
    daily = result.daily.loc[base_date:].copy()
    if daily.empty:
        raise ValueError("base_date is after the end of the backtest")
    scale = result.initial_capital / float(daily["equity"].iloc[0])
    for col in ("traded_notional", "cost", "shares", "cash", "holdings_value", "equity"):
        daily[col] = daily[col] * scale
    first = daily.index[0]
    daily.loc[first, "daily_return"] = np.nan
    daily.loc[first, "cost"] = 0.0
    daily.loc[first, "traded_notional"] = 0.0
    daily.loc[first, "turnover"] = 0.0
    daily.loc[first, "traded"] = False

    trades = result.trades.loc[result.trades["date"] > first].copy()
    for col in ("shares", "notional", "cost", "equity_after"):
        trades[col] = trades[col] * scale
    trades = trades.reset_index(drop=True)
    return BacktestResult(
        name=result.name,
        daily=daily,
        trades=trades,
        initial_capital=result.initial_capital,
        cost_rate=result.cost_rate,
        cash_rate_annual=result.cash_rate_annual,
        rebalance_band=result.rebalance_band,
        liquidate_at_end=result.liquidate_at_end,
    )


def risk_sizing_table(results: dict[str, BacktestResult], target_vol: float, max_weight: float = 1.0,
                      window: int = ROLLING_VOL_WINDOW) -> pd.DataFrame:
    """Exposure and realised-volatility-versus-target statistics per strategy.

    Columns: ``targets_vol`` (False for buy-and-hold, which has no target), ``target_vol``,
    ``avg_exposure``/``min_exposure``/``max_exposure`` (close weight before any final exit,
    sessions 1..n), ``pct_signals_at_cap`` (share of the targets applying at sessions 1..n that
    sit at ``max_weight``, i.e.
    forecast vol <= target / max_weight; NaN for buy-and-hold), ``realized_vol``
    (``std(r, ddof=1)*sqrt(252)`` of daily net returns over the whole period -- a demeaned
    estimate, whereas the forecasts are root-mean-square; the difference is negligible for
    daily returns), ``realized_minus_target``, ``realized_to_target``, and over rolling ``window``-
    session realised volatilities: ``rolling_vol_median``, ``rolling_vol_p10``,
    ``rolling_vol_p90``, ``pct_windows_above_target``, ``mean_abs_deviation_from_target``,
    ``n_rolling_windows``.
    """
    rows = {}
    for key, res in results.items():
        daily = res.daily.iloc[1:]
        r = daily["daily_return"].astype(float)
        exposure = daily["exposure"].astype(float) if "exposure" in daily else daily["weight"].astype(float)
        signals = daily["signal_weight"].astype(float)
        signals = signals[np.isfinite(signals.to_numpy())]
        realized = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(r) >= 2 else np.nan
        rolling = (r.rolling(window, min_periods=window).std(ddof=1) * math.sqrt(TRADING_DAYS)).dropna()
        has_windows = len(rolling) > 0
        rows[key] = {
            "targets_vol": key != "buy_hold",
            "target_vol": float(target_vol),
            "avg_exposure": float(exposure.mean()) if len(exposure) else np.nan,
            "min_exposure": float(exposure.min()) if len(exposure) else np.nan,
            "max_exposure": float(exposure.max()) if len(exposure) else np.nan,
            "pct_signals_at_cap": (
                float((signals >= max_weight - 1e-12).mean()) if len(signals) and key != "buy_hold" else np.nan
            ),
            "realized_vol": realized,
            "realized_minus_target": realized - target_vol,
            "realized_to_target": realized / target_vol,
            "rolling_vol_median": float(rolling.median()) if has_windows else np.nan,
            "rolling_vol_p10": float(rolling.quantile(0.10)) if has_windows else np.nan,
            "rolling_vol_p90": float(rolling.quantile(0.90)) if has_windows else np.nan,
            "pct_windows_above_target": float((rolling > target_vol).mean()) if has_windows else np.nan,
            "mean_abs_deviation_from_target": float((rolling - target_vol).abs().mean()) if has_windows else np.nan,
            "n_rolling_windows": int(len(rolling)),
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "strategy"
    return frame


def cost_sensitivity_table(prices: pd.DataFrame, weights: dict[str, pd.Series], cfg: BacktestConfig) -> pd.DataFrame:
    """Re-run every strategy for each total per-side cost in ``cfg.cost_sensitivity_bps``.

    Each value is the *total* per-side cost in bps (commission + slippage), applied as
    ``CostModel(commission_bps=value, slippage_bps=0)``; everything else is unchanged.
    Index: (``cost_bps``, ``strategy``); columns: ``sharpe``, ``cagr``, ``total_cost``,
    ``final_equity`` (NaN where a metric is not available).
    """
    records = []
    seen: set[float] = set()
    for bps in cfg.cost_sensitivity_bps:
        bps = float(bps)
        if bps in seen:
            continue
        seen.add(bps)
        results = _run_all(prices, weights, CostModel(commission_bps=bps, slippage_bps=0.0), cfg)
        for key in STRATEGY_KEYS:
            metrics = compute_metrics(results[key], rf_annual=cfg.cash_rate_annual, var_level=cfg.var_level)
            records.append(
                {
                    "cost_bps": bps,
                    "strategy": key,
                    "sharpe": np.nan if metrics["sharpe"].value is None else metrics["sharpe"].value,
                    "cagr": np.nan if metrics["cagr"].value is None else metrics["cagr"].value,
                    "total_cost": results[key].total_costs,
                    "final_equity": results[key].final_equity,
                }
            )
    frame = pd.DataFrame.from_records(records, columns=["cost_bps", "strategy", "sharpe", "cagr", "total_cost", "final_equity"])
    return frame.set_index(["cost_bps", "strategy"])


def _assumptions(cfg: BacktestConfig, start: pd.Timestamp, end: pd.Timestamp, n_sessions: int,
                 annual: pd.DataFrame, holdout_base: pd.Timestamp | None) -> dict:
    costs = CostModel(cfg.commission_bps, cfg.slippage_bps)
    years = list(annual.index)
    if years:
        annual_note = (
            f"Calendar-year returns of the net equity curves. The first year ({years[0]}) is measured "
            f"from the backtest start and the last year ({years[-1]}) to the last session, so both "
            "may be partial years."
        )
    else:
        annual_note = "No calendar-year returns (the backtest has fewer than two sessions)."
    return {
        "start": start.date().isoformat(),
        "end": end.date().isoformat(),
        "n_sessions": int(n_sessions),
        "forecast_horizon_sessions": BACKTEST_HORIZON,
        "target_vol": float(cfg.target_vol),
        "weight_rule": (
            "w_t = clip(target_vol / forecast_vol_t, 0, max_weight) using the out-of-sample "
            f"{BACKTEST_HORIZON}-session volatility forecast made at the close of t; buy-and-hold uses w_t = 1."
        ),
        "max_weight": float(cfg.max_weight),
        "leverage_and_shorting": (
            "Not allowed: every target weight lies in [0, 1] (the volatility-targeting weights are further "
            "capped at max_weight; buy-and-hold is always 1) and cash never becomes negative."
        ),
        "commission_bps": float(cfg.commission_bps),
        "slippage_bps": float(cfg.slippage_bps),
        "cost_per_side_bps": float(costs.total_bps),
        "costs_note": COSTS_NOTE,
        "gross_definition": "Gross results re-run the identical strategies with zero commission and slippage.",
        "cash_rate_annual": float(cfg.cash_rate_annual),
        "cash_rate_note": (
            f"Uninvested cash earns {cfg.cash_rate_annual:.2%} per year, compounded per session as "
            "(1 + rate)^(1/252) - 1."
        ),
        "sharpe_rf_annual": float(cfg.cash_rate_annual),
        "sortino_mar_annual": 0.0,
        "var_level": float(cfg.var_level),
        "rebalance_band": float(cfg.rebalance_band),
        "initial_capital": float(cfg.initial_capital),
        "liquidate_at_end": bool(cfg.liquidate_at_end),
        "execution_convention": EXECUTION_CONVENTION,
        "exit_cost_convention": EXIT_COST_CONVENTION if cfg.liquidate_at_end else (
            "The final position is not liquidated; final equity is marked at the last close without an exit cost."
        ),
        "price_adjustment": ADJUSTED_PRICE_DISCLOSURE,
        "signal_dates": (
            "The backtest starts on the first session on which both the ML and the historical-volatility "
            "forecasts exist (day 0, all cash) and ends on the last available session; all strategies use "
            "identical dates. The target decided at the final close is never executed."
        ),
        "holdout_convention": (
            "Holdout metrics re-base each net equity curve at the close of the first backtest session on or "
            f"after the holdout start ({holdout_base.date().isoformat()}); positions held at that close carry "
            "in without a re-entry cost, and the first holdout return is the following session's. Currency "
            "amounts (equity, costs) are for a portfolio re-based to the initial capital at that close. The sub-period "
            "runs to the last session, including the final sessions whose forecast targets are not yet "
            "observable (their forecasts are still genuine out-of-sample signals)."
            if holdout_base is not None else "No holdout sub-period was evaluated."
        ),
        "annual_returns_note": annual_note,
        "cost_sensitivity_note": (
            "Each sensitivity value is the total per-side cost in bps (commission plus slippage) applied to "
            "every traded notional, including the final exit; all other settings are unchanged."
        ),
        "metric_conventions": (
            "Sharpe = mean(r - rf_d)/std(r - rf_d)*sqrt(252) with rf = the cash rate; Sortino uses a 0% "
            "minimum acceptable return and downside deviation over all days; VaR/ES are historical one-day "
            "losses; annualisation uses 252 sessions."
        ),
        "interpretation": INTERPRETATION_NOTE,
    }


# ----------------------------------------------------------------------------- main entry
def run_strategy_comparison(prices: pd.DataFrame, ml_forecast: pd.Series, hist_forecast: pd.Series,
                            cfg: BacktestConfig, holdout_start: pd.Timestamp | None = None) -> StrategyComparison:
    """Backtest buy-and-hold, historical-vol targeting and ML-vol targeting on identical dates.

    Parameters
    ----------
    prices:
        Standard (adjusted) price frame covering at least the backtest period.
    ml_forecast, hist_forecast:
        Out-of-sample annualised 20-session volatility forecasts indexed by the date whose
        close they were made at. Never pass forecasts from a model fitted on all data.
    cfg:
        Backtest configuration (target vol, costs, cash rate, band, capital, ...).
    holdout_start:
        First date of the forecasting holdout segment; net metrics are recomputed on the
        re-based sub-period that starts at the close of the first backtest session on or
        after it (see :func:`subperiod_result`).

    Raises
    ------
    InsufficientHistoryError
        If fewer than two sessions remain from the first common signal date.
    """
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must be indexed by a DatetimeIndex")
    for label, forecast in (("ml_forecast", ml_forecast), ("hist_forecast", hist_forecast)):
        if not forecast.index.is_unique:
            raise ValueError(f"{label} has duplicate dates; exactly one forecast per session is required")
    signal_dates = common_signal_dates(prices.index, ml_forecast, hist_forecast)
    if len(signal_dates) == 0:
        raise InsufficientHistoryError(
            "No session has both an out-of-sample ML forecast and a historical-volatility forecast, "
            "so the strategies cannot be backtested."
        )
    start = signal_dates[0]
    start_pos = int(prices.index.get_loc(start))
    dates = prices.index[start_pos:]
    if len(dates) < 2:
        raise InsufficientHistoryError(
            f"Only {len(dates)} session is available from the first forecast date {start.date()}; "
            "at least 2 are needed to backtest."
        )
    end = dates[-1]
    warnings: list[str] = []
    # Only targets decided at closes 0..n-2 are ever executed (the final close has no next
    # session), so a forecast missing on the last session changes nothing and is not counted.
    n_missing = int((~dates[:-1].isin(signal_dates)).sum())
    if n_missing > 0:
        warnings.append(
            f"{n_missing} session(s) inside the backtest lack one of the forecasts; on those closes the "
            "volatility-targeting strategies received no new target and held their positions into the "
            "next session."
        )

    weights = build_target_weights(dates, ml_forecast, hist_forecast, cfg)
    net_costs = CostModel(cfg.commission_bps, cfg.slippage_bps)
    net = _run_all(prices, weights, net_costs, cfg)
    gross = _run_all(prices, weights, CostModel(0.0, 0.0), cfg)
    for group in (net, gross):
        for res in group.values():
            if not res.daily.index.equals(dates):
                raise RuntimeError("strategies were not evaluated on identical dates")

    metric_kwargs = {"rf_annual": cfg.cash_rate_annual, "mar_annual": 0.0, "var_level": cfg.var_level}
    sections: dict[str, dict[str, BacktestResult]] = {"net": net, "gross": gross}

    holdout_base: pd.Timestamp | None = None
    holdout_results: dict[str, BacktestResult] | None = None
    if holdout_start is not None:
        requested = pd.Timestamp(holdout_start)
        pos = int(dates.searchsorted(requested))
        if requested < start:
            warnings.append(
                f"The holdout start {requested.date()} precedes the backtest start {start.date()}; holdout "
                "metrics therefore cover the whole backtest."
            )
        if pos >= len(dates) - 1:
            warnings.append(
                "The holdout period has fewer than two sessions inside the backtest; holdout metrics are not available."
            )
        else:
            holdout_base = dates[pos]
            holdout_results = {k: subperiod_result(v, holdout_base) for k, v in net.items()}
            sections["holdout"] = holdout_results

    frames = {name: metrics_frames(group, **metric_kwargs) for name, group in sections.items()}
    values = {name: f["value"] for name, f in frames.items()}
    displays = {name: f["display"] for name, f in frames.items()}
    notes = {name: f["note"] for name, f in frames.items()}

    annual = pd.DataFrame({key: _annual_returns(net[key].daily["equity"]) for key in STRATEGY_KEYS})
    annual.index.name = "year"

    comparison = StrategyComparison(
        start=start,
        end=end,
        holdout_start=holdout_base,
        net=net,
        gross=gross,
        metrics_net=values["net"],
        metrics_gross=values["gross"],
        metrics_holdout=values.get("holdout"),
        annual_returns=annual,
        cost_sensitivity=cost_sensitivity_table(prices, weights, cfg),
        assumptions=_assumptions(cfg, start, end, len(dates), annual, holdout_base),
        labels=dict(STRATEGY_LABELS),
        metrics_display=displays,
        metrics_notes=notes,
        risk_sizing=risk_sizing_table(net, cfg.target_vol, cfg.max_weight),
        holdout_results=holdout_results,
        warnings=warnings,
    )
    logger.info(
        "strategy comparison %s..%s (%d sessions): final net equity %s",
        start.date(), end.date(), len(dates),
        {k: round(v.final_equity, 2) for k, v in net.items()},
    )
    return comparison
