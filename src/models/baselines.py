"""Baseline volatility forecasts (thin wrappers over ``src.features.volatility``).

Both baselines are *causal*: the forecast stored on row ``t`` is computed from returns
``r_{t-k}, ..., r_t`` only (information through the close of session ``t``), so it is a
legitimate forecast of the forward target ``sigma_(t,h)`` defined on the same row.

* **Historical volatility** (trailing root-mean-square volatility)::

      hist_t = sqrt(252 / w * sum_{i=0}^{w-1} r_{t-i}^2)

  NaN until ``w`` non-missing returns are available. The same number is used as the
  forecast for every horizon ("flat" term structure / random-walk volatility forecast).

* **EWMA volatility** (RiskMetrics-style, lambda = 0.94 by default)::

      s2_{t0} = mean(r_{first}^2, ..., r_{first + init_window - 1}^2)   (t0 = row of the
                                                                          init_window-th return)
      s2_t    = lam * s2_{t-1} + (1 - lam) * r_t^2                     (t > t0)
      ewma_t  = sqrt(252 * s2_t)

  NaN before initialisation. Also flat across horizons.

Both are root-mean-square estimators (no sample-mean subtraction), matching the forecast
target ``sigma_(t,h) = sqrt((252/h) * sum_{i=1..h} r_{t+i}^2)``. They are computed on the
*full* return history and then re-indexed to the modelling frame by the caller, so the
EWMA recursion is initialised as early as possible; this is still causal because each
value only depends on earlier returns.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import TRADING_DAYS, ModelConfig
from src.features.volatility import ewma_volatility, trailing_realized_vol

logger = logging.getLogger(__name__)

BASELINE_COLUMNS: tuple[str, str] = ("hist", "ewma")


def historical_vol_forecast(returns: pd.Series, window: int = 20,
                            trading_days: int = TRADING_DAYS) -> pd.Series:
    """Trailing RMS volatility forecast ``sqrt(252/window * sum_{i=0}^{window-1} r_{t-i}^2)``.

    Row ``t`` uses returns through ``t`` only; NaN until ``window`` returns exist.
    The returned series is named ``"hist"`` and shares ``returns.index``.
    """
    return trailing_realized_vol(returns, window, trading_days).rename("hist")


def ewma_vol_forecast(returns: pd.Series, lam: float = 0.94, init_window: int = 20,
                      trading_days: int = TRADING_DAYS) -> pd.Series:
    """EWMA volatility forecast, annualised ``sqrt(252 * s2_t)`` (see module docstring).

    ``s2`` is initialised on the row of the ``init_window``-th valid return as the mean of
    the first ``init_window`` squared returns and updated with
    ``s2_t = lam * s2_{t-1} + (1 - lam) * r_t^2`` afterwards. NaN before initialisation.
    The returned series is named ``"ewma"`` and shares ``returns.index``.
    """
    return ewma_volatility(returns, lam=lam, init_window=init_window,
                           trading_days=trading_days).rename("ewma")


def baseline_forecasts(returns: pd.Series, cfg: ModelConfig) -> pd.DataFrame:
    """Both baselines on the FULL return history.

    Returns a DataFrame with columns ``["hist", "ewma"]`` and ``index == returns.index``.
    Window/decay parameters come from ``cfg.hist_vol_window``, ``cfg.ewma_lambda`` and
    ``cfg.ewma_init_window``. The caller re-indexes the result to the modelling frame.
    """
    hist = historical_vol_forecast(returns, window=cfg.hist_vol_window)
    ewma = ewma_vol_forecast(returns, lam=cfg.ewma_lambda, init_window=cfg.ewma_init_window)
    out = pd.DataFrame({"hist": hist, "ewma": ewma}, index=returns.index)
    logger.debug("baseline forecasts: %d rows, first valid hist=%s ewma=%s", len(out),
                 out["hist"].first_valid_index(), out["ewma"].first_valid_index())
    return out
