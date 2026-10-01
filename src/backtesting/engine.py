"""Daily-bar backtesting engine for long-only volatility-targeting *experiments*.

This module simulates what a portfolio holding one stock and cash would have experienced
if it had followed a sequence of target weights decided at each session's close. It is a
research simulation on historical, split- and dividend-adjusted daily bars; it is not an
execution system and places no orders.

Timing convention (normative, see ``docs/architecture.md`` section 7)
---------------------------------------------------------------------
The backtest dates are ``target_weights.index`` -- a contiguous slice of the sessions in
``prices``. Row ``i`` of the output is session ``s_i``. ``target_weights`` at ``s_i`` is the
target decided with information up to and including the **close** of ``s_i``; it can only be
acted on at the **open** of the next session ``s_{i+1}``.

* Day 0 (``i = 0``): the portfolio is all cash (``initial_capital``) and nothing trades.
* Session ``i >= 1``:

  1. Cash accrues interest for one session: ``cash *= 1 + rf_d`` with
     ``rf_d = (1 + cash_rate_annual) ** (1/252) - 1``.
  2. Pre-trade value at the open: ``V_open = cash + shares * open_i`` and current weight
     ``w_cur = shares * open_i / V_open``.  The overnight move ``close_{i-1} -> open_i`` has
     therefore accrued to the position held *before* any trade.
  3. The executable target is ``w* = target_weights[i - 1]`` (decided at the previous close).
  4. Trade at ``open_i`` if ``w*`` is finite and either ``w* == 0`` while a position is held
     (a full exit is never suppressed by the band) or ``|w* - w_cur| > rebalance_band``.
     With ``rebalance_band > 0`` the band also governs the first entry: a flat portfolio
     enters only if ``w* > rebalance_band``; otherwise it stays flat. A non-finite ``w*``
     means "no signal": the position is held unchanged and drifts with the price.
     The traded notional ``N`` (positive = buy) is chosen so that the **post-cost** weight is
     exactly ``w*``::

         buy : N = (w* * V_open - H) / (1 + w* * c)
         sell: N = (w* * V_open - H) / (1 - w* * c)
         cost = c * |N|,   cash -= N + cost,   shares += N / open_i

     where ``H = shares * open_i`` and ``c = CostModel.rate``. (Derivation: after the trade the
     portfolio is worth ``V_open - c|N|`` and the holding ``H + N``; setting their ratio to
     ``w*`` gives the two formulas.) A target of exactly 0 sells every share (``N = -H``).
  5. Equity at the close: ``equity_i = cash + shares * close_i``. The intraday move
     ``open_i -> close_i`` accrues to the post-trade position. No return is ever earned on a
     position before it is filled.

* End of backtest: if ``liquidate_at_end`` the remaining shares are sold at the final close
  and the exit cost ``c * notional`` is charged (exit-cost convention), so the final row's
  equity is net of the exit cost and fully in cash. The target decided at the final close is
  never executed (there is no next session).
* No leverage and no shorting: every finite target must lie in ``[0, 1]``; cash never
  becomes negative (floating-point dust below ``1e-9`` of the portfolio value is clamped to 0
  and anything larger raises).

Output columns (``BacktestResult.daily``, one row per session)
--------------------------------------------------------------
``signal_weight``   target that applies at this session's open (decided at the previous close;
                    NaN on day 0 or when no signal was available). Whether it is actually
                    traded depends on the rebalance rule in step 4 (see ``traded``).
``traded``          whether any trade happened this session (open rebalance or final exit)
``traded_notional`` sum of ``|N|`` traded this session (currency)
``cost``            transaction costs charged this session (currency)
``shares``, ``cash``, ``holdings_value = shares * close``, ``equity = cash + holdings_value``
``weight``          ``holdings_value / equity`` at the close (0 after the final liquidation)
``exposure``        (extra) invested weight at the close *before* any end-of-backtest
                    liquidation; equals ``weight`` on every other row
``daily_return``    ``equity_i / equity_{i-1} - 1`` (close-to-close, net of costs; NaN on day 0)
``turnover``        sum over this session's trades of ``|N| / (portfolio value just before
                    that trade)`` (``V_open`` for open trades, pre-exit equity for the exit)
``open``, ``close`` (extra) the adjusted fill prices used

Prices are split- and dividend-adjusted open/close prices used as a total-return
approximation; they are not literal historical execution prices.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS

logger = logging.getLogger(__name__)

#: Weight differences at or below this are treated as zero (pure floating-point noise).
WEIGHT_TOLERANCE: float = 1e-12
#: Negative cash smaller than this fraction of the portfolio value is floating-point dust.
CASH_DUST_TOLERANCE: float = 1e-9

DAILY_COLUMNS: list[str] = [
    "signal_weight",
    "traded",
    "traded_notional",
    "cost",
    "shares",
    "cash",
    "holdings_value",
    "equity",
    "weight",
    "exposure",
    "daily_return",
    "turnover",
    "open",
    "close",
]

TRADE_COLUMNS: list[str] = [
    "date",
    "action",
    "fill",
    "price",
    "shares",
    "notional",
    "cost",
    "weight_before",
    "weight_after",
    "target_weight",
    "equity_after",
]


@dataclass(frozen=True)
class CostModel:
    """Proportional transaction-cost model (illustrative, not a broker's fee schedule).

    Every traded notional ``N`` (buy or sell, including the final exit) is charged
    ``rate * |N|`` with ``rate = (commission_bps + slippage_bps) / 1e4``. Slippage is modelled
    as a proportional cost on the fill, not as a change in the fill price.
    """

    commission_bps: float = 1.0
    slippage_bps: float = 4.0

    def __post_init__(self) -> None:
        for label, value in (("commission_bps", self.commission_bps), ("slippage_bps", self.slippage_bps)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{label} must be a finite, non-negative number of basis points")
        if self.rate >= 1.0:
            raise ValueError("total transaction cost must be below 10,000 bps (100%) per side")

    @property
    def rate(self) -> float:
        """Cost per unit of traded notional: ``(commission_bps + slippage_bps) / 1e4``."""
        return (self.commission_bps + self.slippage_bps) / 1e4

    @property
    def total_bps(self) -> float:
        """Total per-side cost in basis points."""
        return self.commission_bps + self.slippage_bps


@dataclass
class BacktestResult:
    """Output of :func:`run_backtest` (see the module docstring for every column)."""

    name: str
    daily: pd.DataFrame
    trades: pd.DataFrame
    initial_capital: float
    cost_rate: float
    cash_rate_annual: float = 0.0
    rebalance_band: float = 0.0
    liquidate_at_end: bool = True

    @property
    def final_equity(self) -> float:
        """Equity on the last row (after the exit cost when liquidated)."""
        return float(self.daily["equity"].iloc[-1])

    @property
    def total_costs(self) -> float:
        """Sum of all transaction costs charged."""
        return float(self.daily["cost"].sum())


def daily_cash_rate(cash_rate_annual: float, trading_days: int = TRADING_DAYS) -> float:
    """Per-session cash return ``rf_d = (1 + rf_annual) ** (1 / trading_days) - 1``."""
    if not math.isfinite(cash_rate_annual) or cash_rate_annual <= -1.0:
        raise ValueError("cash_rate_annual must be a finite number greater than -100%")
    return (1.0 + cash_rate_annual) ** (1.0 / trading_days) - 1.0


def volatility_target_weights(forecast_vol: pd.Series, target_vol: float, max_weight: float = 1.0) -> pd.Series:
    """Volatility-targeting weights ``w_t = clip(target_vol / forecast_vol_t, 0, max_weight)``.

    ``forecast_vol_t`` must be the annualised (decimal) volatility forecast made at the close of
    ``t``; the weight is therefore also known at the close of ``t`` and is executed at the next
    open by :func:`run_backtest`. Non-finite or non-positive forecasts give NaN ("no signal").
    """
    if not math.isfinite(target_vol) or target_vol <= 0:
        raise ValueError("target_vol must be a positive, finite decimal volatility")
    if not 0.0 < max_weight <= 1.0:
        raise ValueError("max_weight must be in (0, 1]; leverage is not supported")
    vol = pd.to_numeric(forecast_vol, errors="coerce").astype(float)
    valid = np.isfinite(vol.to_numpy()) & (vol.to_numpy() > 0)
    raw = pd.Series(np.nan, index=vol.index, dtype=float)
    raw.loc[valid] = target_vol / vol.loc[valid]
    weights = raw.clip(lower=0.0, upper=max_weight)
    return weights.rename("target_weight")


def constant_weights(index: pd.DatetimeIndex, weight: float = 1.0) -> pd.Series:
    """A constant target (``weight=1.0`` is buy-and-hold: buy at the first open, then hold)."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    return pd.Series(float(weight), index=index, name="target_weight", dtype=float)


def _prepare_inputs(prices: pd.DataFrame, target_weights: pd.Series) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """Validate inputs; return (dates, opens, closes, weights) aligned on the backtest dates."""
    for col in ("open", "close"):
        if col not in prices.columns:
            raise ValueError(f"prices must contain an adjusted '{col}' column")
    if not isinstance(prices.index, pd.DatetimeIndex) or not isinstance(target_weights.index, pd.DatetimeIndex):
        raise ValueError("prices and target_weights must be indexed by a DatetimeIndex")
    if len(target_weights) == 0:
        raise ValueError("target_weights is empty: no backtest dates")
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("prices index must be unique and strictly increasing")
    if not target_weights.index.is_unique or not target_weights.index.is_monotonic_increasing:
        raise ValueError("target_weights index must be unique and strictly increasing")

    positions = prices.index.get_indexer(target_weights.index)
    if (positions < 0).any():
        missing = target_weights.index[positions < 0][:3]
        raise ValueError(f"target_weights contains dates that are not sessions in prices, e.g. {list(missing)}")
    if len(positions) > 1 and not np.all(np.diff(positions) == 1):
        raise ValueError("backtest dates must be a contiguous slice of the sessions in prices")

    opens = prices["open"].to_numpy(dtype=float)[positions]
    closes = prices["close"].to_numpy(dtype=float)[positions]
    if not (np.all(np.isfinite(opens)) and np.all(np.isfinite(closes)) and np.all(opens > 0) and np.all(closes > 0)):
        raise ValueError("open/close prices must be finite and positive on every backtest date")

    weights = pd.to_numeric(target_weights, errors="coerce").to_numpy(dtype=float)
    finite = weights[np.isfinite(weights)]
    if finite.size and (finite.min() < 0.0 or finite.max() > 1.0):
        raise ValueError("target weights must lie in [0, 1]: no shorting and no leverage")

    dates = pd.DatetimeIndex(target_weights.index, name="date")
    return dates, opens, closes, weights


def _should_trade(w_star: float, w_cur: float, shares: float, band: float) -> bool:
    """Trading rule at an open (see module docstring, step 4)."""
    if not math.isfinite(w_star):
        return False  # no signal: hold the current position
    if w_star == 0.0:
        return shares > 0.0  # a full exit is never suppressed by the band
    return abs(w_star - w_cur) > band + WEIGHT_TOLERANCE


def _open_trade_notional(w_star: float, v_open: float, holding: float, rate: float) -> float:
    """Signed notional that makes the post-cost weight exactly ``w_star``.

    buy: ``(w*·V - H)/(1 + w*·c)``; sell: ``(w*·V - H)/(1 - w*·c)``; ``w* = 0`` sells ``H``.
    """
    if w_star == 0.0:
        return -holding
    gap = w_star * v_open - holding
    if gap >= 0.0:
        return gap / (1.0 + w_star * rate)
    return gap / (1.0 - w_star * rate)


def _clean_cash(cash: float, scale: float, context: str) -> float:
    """Clamp negative floating-point dust to zero; raise on genuinely negative cash."""
    if cash >= 0.0:
        return cash
    if -cash <= CASH_DUST_TOLERANCE * max(scale, 1.0):
        return 0.0
    raise RuntimeError(f"cash became negative ({cash:.6f}) {context}; leverage is not allowed")


def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.Series,
    costs: CostModel,
    initial_capital: float = 100_000.0,
    cash_rate_annual: float = 0.0,
    rebalance_band: float = 0.0,
    liquidate_at_end: bool = True,
    name: str = "strategy",
) -> BacktestResult:
    """Simulate a long-only stock/cash portfolio (timing convention in the module docstring).

    Parameters
    ----------
    prices:
        Standard price frame with adjusted ``open`` and ``close``.
    target_weights:
        Target stock weight in ``[0, 1]`` decided at each session's close (NaN = no signal).
        Its index defines the backtest dates and must be a contiguous slice of ``prices``.
    costs:
        Proportional :class:`CostModel`; ``costs.rate`` is charged on every traded notional.
    initial_capital:
        Cash at the close of day 0.
    cash_rate_annual:
        Annual return on cash, compounded per session as ``(1 + rf) ** (1/252) - 1``.
    rebalance_band:
        No trade unless ``|w* - w_cur| > rebalance_band`` (a target of 0 always exits).
    liquidate_at_end:
        Sell the remaining position at the final close and charge the exit cost.
    name:
        Label stored on the result.
    """
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    if not math.isfinite(rebalance_band) or rebalance_band < 0:
        raise ValueError("rebalance_band must be a non-negative weight")
    dates, opens, closes, weights = _prepare_inputs(prices, target_weights)
    rate = costs.rate
    rf_d = daily_cash_rate(cash_rate_annual)
    n = len(dates)

    signal = np.full(n, np.nan)
    traded = np.zeros(n, dtype=bool)
    traded_notional = np.zeros(n)
    cost_arr = np.zeros(n)
    shares_arr = np.zeros(n)
    cash_arr = np.zeros(n)
    holdings_arr = np.zeros(n)
    equity_arr = np.zeros(n)
    exposure_arr = np.zeros(n)
    turnover_arr = np.zeros(n)
    trades: list[dict] = []

    cash = float(initial_capital)
    shares = 0.0
    cash_arr[0] = cash
    equity_arr[0] = cash

    for i in range(1, n):
        cash *= 1.0 + rf_d
        price_open = opens[i]
        holding = shares * price_open
        v_open = cash + holding
        if v_open <= 0.0:
            raise RuntimeError(f"portfolio value is not positive at the open of {dates[i].date()}")
        w_cur = holding / v_open
        w_star = float(weights[i - 1])
        signal[i] = w_star

        if _should_trade(w_star, w_cur, shares, rebalance_band):
            notional = _open_trade_notional(w_star, v_open, holding, rate)
            cost = rate * abs(notional)
            cash = _clean_cash(cash - notional - cost, v_open, f"at the open of {dates[i].date()}")
            shares = 0.0 if w_star == 0.0 else shares + notional / price_open
            post_value = cash + shares * price_open
            traded[i] = True
            traded_notional[i] += abs(notional)
            cost_arr[i] += cost
            turnover_arr[i] += abs(notional) / v_open
            trades.append(
                {
                    "date": dates[i],
                    "action": "BUY" if notional > 0 else "SELL",
                    "fill": "open",
                    "price": price_open,
                    "shares": notional / price_open,
                    "notional": notional,
                    "cost": cost,
                    "weight_before": w_cur,
                    "weight_after": shares * price_open / post_value,
                    "target_weight": w_star,
                    "equity_after": post_value,
                }
            )

        price_close = closes[i]
        holdings_close = shares * price_close
        equity_close = cash + holdings_close
        exposure_arr[i] = holdings_close / equity_close

        if i == n - 1 and liquidate_at_end and shares > 0.0:
            exit_notional = holdings_close
            exit_cost = rate * exit_notional
            cash = cash + exit_notional - exit_cost
            sold = shares
            shares = 0.0
            traded[i] = True
            traded_notional[i] += exit_notional
            cost_arr[i] += exit_cost
            turnover_arr[i] += exit_notional / equity_close
            trades.append(
                {
                    "date": dates[i],
                    "action": "LIQUIDATE",
                    "fill": "close",
                    "price": price_close,
                    "shares": -sold,
                    "notional": -exit_notional,
                    "cost": exit_cost,
                    "weight_before": exposure_arr[i],
                    "weight_after": 0.0,
                    "target_weight": 0.0,
                    "equity_after": cash,
                }
            )
            holdings_close = 0.0
            equity_close = cash

        shares_arr[i] = shares
        cash_arr[i] = cash
        holdings_arr[i] = holdings_close
        equity_arr[i] = equity_close

    weight_arr = np.divide(holdings_arr, equity_arr, out=np.zeros(n), where=equity_arr > 0)
    daily_return = np.full(n, np.nan)
    if n > 1:
        daily_return[1:] = equity_arr[1:] / equity_arr[:-1] - 1.0

    daily = pd.DataFrame(
        {
            "signal_weight": signal,
            "traded": traded,
            "traded_notional": traded_notional,
            "cost": cost_arr,
            "shares": shares_arr,
            "cash": cash_arr,
            "holdings_value": holdings_arr,
            "equity": equity_arr,
            "weight": weight_arr,
            "exposure": exposure_arr,
            "daily_return": daily_return,
            "turnover": turnover_arr,
            "open": opens,
            "close": closes,
        },
        index=dates,
    )
    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    if trades_df.empty:
        trades_df = _empty_trades(dates.dtype)

    logger.debug(
        "backtest %s: %d sessions, %d trades, final equity %.2f, costs %.2f",
        name, n, len(trades_df), equity_arr[-1], cost_arr.sum(),
    )
    return BacktestResult(
        name=name,
        daily=daily,
        trades=trades_df,
        initial_capital=float(initial_capital),
        cost_rate=rate,
        cash_rate_annual=float(cash_rate_annual),
        rebalance_band=float(rebalance_band),
        liquidate_at_end=bool(liquidate_at_end),
    )


def _empty_trades(date_dtype: object = "datetime64[ns]") -> pd.DataFrame:
    """Empty trade log with the documented columns (``date`` uses the backtest index dtype)."""
    return pd.DataFrame(
        {
            "date": pd.Series([], dtype=date_dtype),
            "action": pd.Series([], dtype=object),
            "fill": pd.Series([], dtype=object),
            **{c: pd.Series([], dtype=float) for c in TRADE_COLUMNS if c not in ("date", "action", "fill")},
        },
        columns=TRADE_COLUMNS,
    )
