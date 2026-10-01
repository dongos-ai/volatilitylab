"""Risk and performance statistics for simulated (backtested) equity curves.

All statistics are computed from the engine's close-to-close net equity curve
``E_0, E_1, ..., E_n`` (``E_0`` = initial capital at the close of day 0) and the ``n`` daily
returns ``r_i = E_i / E_{i-1} - 1``. Annualisation uses 252 sessions per year
(``src.config.TRADING_DAYS``); ``years = n / 252``.

Definitions
-----------
* Cumulative return ``E_n / E_0 - 1``.
* CAGR ``(E_n / E_0) ** (1 / years) - 1``.
* Annualised volatility ``std(r, ddof=1) * sqrt(252)``.
* Sharpe ratio ``mean(r - rf_d) / std(r - rf_d, ddof=1) * sqrt(252)`` with the explicit
  risk-free rate converted per session as ``rf_d = (1 + rf_annual) ** (1/252) - 1``.
* Sortino ratio ``mean(r - mar_d) / sqrt(mean(min(r - mar_d, 0) ** 2)) * sqrt(252)``, the
  downside deviation being taken over *all* ``n`` observations with the explicit minimum
  acceptable return ``mar_d`` converted like ``rf_d``.
* Drawdown ``E_t / max_{u <= t} E_u - 1``; maximum drawdown is its minimum (a number <= 0).
* Calmar ratio ``CAGR / |max drawdown|``.
* Historical one-day VaR / expected shortfall at level ``L`` (reported as positive loss
  fractions): ``q = quantile(r, 1 - L)`` with linear interpolation between order statistics
  (numpy's default), ``VaR = -q``, ``ES = -mean(r[r <= q])``.
* Average exposure: mean invested weight at the close (before any end-of-backtest exit) over
  sessions ``1..n``.
* Annual turnover: ``sum(turnover_i) / years`` where ``turnover_i`` is traded notional
  divided by the portfolio value just before each trade (entry and final exit included).

A statistic is reported as "not available" (``value=None`` with a ``note``) when it is not
meaningful: fewer than 20 daily returns for annualised statistics, zero volatility, no
drawdown (Calmar), no downside observations (Sortino) or fewer than 100 observations for a
tail (VaR/ES) estimate. CAGR and the Calmar ratio annualise fewer than 252 returns only with
a caution note. These are statistics of a *simulation*; they are not forecasts of future
performance.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtesting.engine import BacktestResult, daily_cash_rate
from src.config import TRADING_DAYS

logger = logging.getLogger(__name__)

#: Minimum number of daily returns for annualised statistics.
MIN_RETURNS_ANNUALISED: int = 20
#: Minimum number of daily returns for a historical VaR / ES estimate.
MIN_TAIL_OBS: int = 100
#: Daily standard deviations at or below this are treated as exactly zero.
ZERO_VOL_TOLERANCE: float = 1e-12
NOT_AVAILABLE: str = "n/a"

METRIC_KEYS: list[str] = [
    "cumulative_return",
    "cagr",
    "ann_vol",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "avg_exposure",
    "turnover_annual",
    "total_costs",
    "total_costs_pct",
    "n_trades",
    "var_95",
    "es_95",
    "n_days",
]

METRIC_LABELS: dict[str, str] = {
    "cumulative_return": "Cumulative return",
    "cagr": "CAGR",
    "ann_vol": "Annualised volatility",
    "sharpe": "Sharpe ratio",
    "sortino": "Sortino ratio",
    "max_drawdown": "Maximum drawdown",
    "calmar": "Calmar ratio",
    "avg_exposure": "Average exposure",
    "turnover_annual": "Annual turnover",
    "total_costs": "Total transaction costs",
    "total_costs_pct": "Total costs (% of initial capital)",
    "n_trades": "Number of trades",
    "var_95": "Historical 1-day VaR (95%)",
    "es_95": "Historical 1-day expected shortfall (95%)",
    "n_days": "Daily returns",
}


@dataclass
class Metric:
    """One statistic: numeric ``value`` (None when not available), formatted ``display`` and
    an optional ``note`` explaining why it is unavailable or should be read with caution."""

    value: float | None
    display: str
    note: str | None = None


# ----------------------------------------------------------------------------- formatting
def format_pct(value: float | None) -> str:
    """Decimal -> percentage with 2 dp (0.1234 -> '12.34%'); None -> 'n/a'."""
    return NOT_AVAILABLE if value is None else f"{value * 100:.2f}%"


def format_ratio(value: float | None) -> str:
    """Ratio with 2 dp; None -> 'n/a'."""
    return NOT_AVAILABLE if value is None else f"{value:.2f}"


def format_currency(value: float | None) -> str:
    """Currency with thousands separators and 2 dp (-1234.5 -> '-$1,234.50'); None -> 'n/a'."""
    if value is None:
        return NOT_AVAILABLE
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def format_count(value: float | None) -> str:
    """Integer count with thousands separators; None -> 'n/a'."""
    return NOT_AVAILABLE if value is None else f"{int(round(value)):,}"


def format_multiple(value: float | None) -> str:
    """Multiple of capital with 2 dp (2.5 -> '2.50x'); None -> 'n/a'."""
    return NOT_AVAILABLE if value is None else f"{value:.2f}x"


def format_level(level: float) -> str:
    """Confidence level without spurious rounding (0.95 -> '95%', 0.975 -> '97.5%')."""
    return f"{round(level * 100, 6):g}%"


# ----------------------------------------------------------------------------- primitives
def _clean_returns(returns: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    return arr[np.isfinite(arr)]


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Drawdown ``E_t / cummax(E)_t - 1`` (0 at a new high, negative below it)."""
    eq = equity.astype(float)
    return (eq / eq.cummax() - 1.0).rename("drawdown")


def max_drawdown(equity: pd.Series) -> float:
    """Most negative drawdown (e.g. ``[100, 120, 90, 110] -> -0.25``); 0.0 if none occurred."""
    if len(equity) == 0:
        return 0.0
    return float(min(drawdown_series(equity).min(), 0.0))


def cagr(equity: pd.Series, trading_days: int = TRADING_DAYS) -> float | None:
    """Compound annual growth ``(E_n / E_0) ** (trading_days / n) - 1`` over ``n`` returns.

    ``None`` if there is no return (``len(equity) < 2``) or the equity is not positive.
    """
    eq = np.asarray(equity, dtype=float)
    if eq.size < 2 or not np.all(np.isfinite(eq[[0, -1]])) or eq[0] <= 0 or eq[-1] < 0:
        return None
    n_returns = eq.size - 1
    growth = eq[-1] / eq[0]
    return float(growth ** (trading_days / n_returns) - 1.0)


def annualized_volatility(returns: pd.Series | np.ndarray, trading_days: int = TRADING_DAYS) -> float | None:
    """``std(r, ddof=1) * sqrt(trading_days)``; None with fewer than 2 finite returns."""
    r = _clean_returns(returns)
    if r.size < 2:
        return None
    return float(np.std(r, ddof=1) * math.sqrt(trading_days))


def sharpe_ratio(returns: pd.Series | np.ndarray, rf_annual: float = 0.0,
                 trading_days: int = TRADING_DAYS) -> float | None:
    """``mean(r - rf_d) / std(r - rf_d, ddof=1) * sqrt(252)``; None if < 2 obs or zero vol."""
    r = _clean_returns(returns)
    if r.size < 2:
        return None
    excess = r - daily_cash_rate(rf_annual, trading_days)
    sd = float(np.std(excess, ddof=1))
    if sd <= ZERO_VOL_TOLERANCE:
        return None
    return float(np.mean(excess) / sd * math.sqrt(trading_days))


def sortino_ratio(returns: pd.Series | np.ndarray, mar_annual: float = 0.0,
                  trading_days: int = TRADING_DAYS) -> float | None:
    """``mean(r - mar_d) / sqrt(mean(min(r - mar_d, 0)^2)) * sqrt(252)``; None if no downside."""
    r = _clean_returns(returns)
    if r.size < 1:
        return None
    excess = r - daily_cash_rate(mar_annual, trading_days)
    downside = math.sqrt(float(np.mean(np.minimum(excess, 0.0) ** 2)))
    if downside <= ZERO_VOL_TOLERANCE:
        return None
    return float(np.mean(excess) / downside * math.sqrt(trading_days))


def historical_var_es(returns: pd.Series, level: float = 0.95) -> tuple[float | None, float | None]:
    """Historical one-day VaR and expected shortfall as positive loss fractions.

    ``q = quantile(r, 1 - level)`` (linear interpolation), ``VaR = -q``,
    ``ES = -mean(r[r <= q])``. ``(None, None)`` with fewer than 100 finite observations.
    """
    if not 0.5 < level < 1.0:
        raise ValueError("level must be in (0.5, 1)")
    r = _clean_returns(returns)
    if r.size < MIN_TAIL_OBS:
        return None, None
    q = float(np.quantile(r, 1.0 - level))
    tail = r[r <= q]
    return -q, float(-np.mean(tail))


def annual_returns(equity: pd.Series) -> pd.Series:
    """Calendar-year returns: ``E(last session of Y) / E(last session of Y-1) - 1``.

    The first year is measured from the first equity observation (the backtest start), so the
    first and last years are usually partial years.
    """
    if len(equity) < 2:
        return pd.Series([], dtype=float, name="annual_return", index=pd.Index([], dtype=int, name="year"))
    eq = equity.astype(float)
    years = pd.DatetimeIndex(eq.index).year
    year_end = eq.groupby(years).last()
    previous = year_end.shift(1)
    previous.iloc[0] = float(eq.iloc[0])
    out = year_end / previous - 1.0
    out.index = pd.Index(out.index.astype(int), name="year")
    return out.rename("annual_return")


# ----------------------------------------------------------------------------- metrics
def _na(note: str) -> Metric:
    return Metric(None, NOT_AVAILABLE, note)


def compute_metrics(result: BacktestResult, rf_annual: float = 0.0, mar_annual: float = 0.0,
                    var_level: float = 0.95) -> dict[str, Metric]:
    """Performance and risk statistics of one backtest (definitions in the module docstring).

    Keys: ``cumulative_return, cagr, ann_vol, sharpe, sortino, max_drawdown, calmar,
    avg_exposure, turnover_annual, total_costs, total_costs_pct, n_trades, var_95, es_95,
    n_days`` (``n_days`` = number of daily returns, i.e. sessions after day 0). ``var_95`` and
    ``es_95`` use ``var_level`` (0.95 by default; a note states any other level).
    """
    daily = result.daily
    equity = daily["equity"].astype(float)
    returns = _clean_returns(daily["daily_return"].iloc[1:])
    n = int(returns.size)
    years = n / TRADING_DAYS
    few = f"fewer than {MIN_RETURNS_ANNUALISED} daily returns"
    out: dict[str, Metric] = {}

    # cumulative return
    if n < 1:
        out["cumulative_return"] = _na("no daily returns (the backtest has a single session)")
    else:
        cum = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
        out["cumulative_return"] = Metric(cum, format_pct(cum))

    # CAGR
    growth = cagr(equity)
    short_note = (
        f"annualised from {n} daily returns (less than one year); treat with caution"
        if n < TRADING_DAYS else None
    )
    undefined_growth = "the equity curve is not positive, so compound growth is undefined"
    if n < MIN_RETURNS_ANNUALISED:
        out["cagr"] = _na(few)
    elif growth is None:
        out["cagr"] = _na(undefined_growth)
    else:
        out["cagr"] = Metric(growth, format_pct(growth), short_note)

    # annualised volatility
    vol = annualized_volatility(returns)
    if n < MIN_RETURNS_ANNUALISED or vol is None:
        out["ann_vol"] = _na(few)
    else:
        out["ann_vol"] = Metric(vol, format_pct(vol))

    # Sharpe
    if n < MIN_RETURNS_ANNUALISED:
        out["sharpe"] = _na(few)
    else:
        sharpe = sharpe_ratio(returns, rf_annual)
        out["sharpe"] = (
            _na("zero volatility: daily excess returns do not vary")
            if sharpe is None else Metric(sharpe, format_ratio(sharpe))
        )

    # Sortino
    if n < MIN_RETURNS_ANNUALISED:
        out["sortino"] = _na(few)
    else:
        sortino = sortino_ratio(returns, mar_annual)
        out["sortino"] = (
            _na("no downside observations: no daily return fell below the minimum acceptable return")
            if sortino is None else Metric(sortino, format_ratio(sortino))
        )

    # maximum drawdown and Calmar
    if len(equity) < 2:
        out["max_drawdown"] = _na("fewer than 2 equity observations")
        mdd = None
    else:
        mdd = max_drawdown(equity)
        out["max_drawdown"] = Metric(mdd, format_pct(mdd))
    if n < MIN_RETURNS_ANNUALISED:
        out["calmar"] = _na(few)
    elif growth is None:
        out["calmar"] = _na(undefined_growth)
    elif mdd is None or mdd > -ZERO_VOL_TOLERANCE:
        out["calmar"] = _na("no drawdown occurred, so the Calmar ratio is undefined")
    else:
        calmar = growth / abs(mdd)
        calmar_note = None if short_note is None else f"uses a CAGR {short_note}"
        out["calmar"] = Metric(calmar, format_ratio(calmar), calmar_note)

    # exposure and turnover
    exposure_col = "exposure" if "exposure" in daily.columns else "weight"
    if n < 1:
        out["avg_exposure"] = _na("no daily returns")
    else:
        avg_exp = float(daily[exposure_col].iloc[1:].mean())
        out["avg_exposure"] = Metric(avg_exp, format_pct(avg_exp))
    if n < MIN_RETURNS_ANNUALISED:
        out["turnover_annual"] = _na(few)
    else:
        turnover = float(daily["turnover"].sum() / years)
        out["turnover_annual"] = Metric(turnover, format_multiple(turnover))

    # costs and trades
    total_costs = float(daily["cost"].sum())
    out["total_costs"] = Metric(total_costs, format_currency(total_costs))
    costs_pct = total_costs / result.initial_capital
    out["total_costs_pct"] = Metric(costs_pct, format_pct(costs_pct))
    n_trades = float(len(result.trades))
    out["n_trades"] = Metric(n_trades, format_count(n_trades))

    # tail risk
    var, es = historical_var_es(pd.Series(returns), var_level)
    level_note = None if math.isclose(var_level, 0.95) else f"computed at the {format_level(var_level)} level"
    if var is None:
        tail_note = f"fewer than {MIN_TAIL_OBS} observations for a {format_level(var_level)} tail estimate"
        out["var_95"] = _na(tail_note)
        out["es_95"] = _na(tail_note)
    else:
        out["var_95"] = Metric(var, format_pct(var), level_note)
        out["es_95"] = Metric(es, format_pct(es), level_note)

    out["n_days"] = Metric(float(n), format_count(n))
    return {key: out[key] for key in METRIC_KEYS}


def metrics_frames(results: dict[str, BacktestResult], **kwargs) -> dict[str, pd.DataFrame]:
    """Strategy x metric tables for every field from one :func:`compute_metrics` pass.

    Returns ``{"value": floats (NaN where not available), "display": strings,
    "note": notes (None where there is none)}``; ``kwargs`` go to :func:`compute_metrics`.
    """
    computed = {key: compute_metrics(result, **kwargs) for key, result in results.items()}
    frames: dict[str, pd.DataFrame] = {}
    for field in ("value", "display", "note"):
        rows = {key: {m: _metric_field(metric, field) for m, metric in metrics.items()}
                for key, metrics in computed.items()}
        frame = pd.DataFrame.from_dict(rows, orient="index", columns=METRIC_KEYS)
        frame.index.name = "strategy"
        if field == "value":
            frame = frame.astype(float)
        elif field == "note":
            frame = frame.astype(object)
            frame = frame.where(frame.notna(), None)  # keep None (not NaN) for "no note"
        frames[field] = frame
    return frames


def metrics_frame(results: dict[str, BacktestResult], *, field: str = "value", **kwargs) -> pd.DataFrame:
    """Strategy x metric table from :func:`compute_metrics` (``kwargs`` are forwarded).

    ``field="value"`` gives floats (NaN where not available), ``"display"`` the formatted
    strings and ``"note"`` the explanatory notes (None where there is none).
    """
    if field not in {"value", "display", "note"}:
        raise ValueError("field must be 'value', 'display' or 'note'")
    return metrics_frames(results, **kwargs)[field]


def _metric_field(metric: Metric, field: str) -> object:
    if field == "value":
        return np.nan if metric.value is None else float(metric.value)
    return getattr(metric, field)
