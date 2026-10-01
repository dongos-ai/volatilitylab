"""Daily log returns and the forward-looking realised-volatility target.

Timing convention (docs/architecture.md, sections 0 and 3)
----------------------------------------------------------
* ``r_t = ln(C_t / C_{t-1})`` on the adjusted close. Row ``t`` of the return series is
  known at the close of session ``t``; the first row is NaN.
* The forecast target on row ``t`` is the annualised root-mean-square realised volatility
  of the *next* ``h`` sessions::

      y_t = sigma_(t,h) = sqrt( (252 / h) * sum_{i=1..h} r_{t+i}^2 )

  It is "root-mean-square" because no sample mean is subtracted: over short horizons the
  mean daily return is tiny relative to its noise, and dropping it keeps the target on the
  same scale as the RMS feature estimators in :mod:`src.features.volatility`.
  The factor ``252 / h`` converts the mean squared daily return to an annual variance using
  the 252-sessions-per-year convention (``src.config.TRADING_DAYS``).
* ``y_t`` uses returns of sessions ``t+1 .. t+h``; it is therefore observable only at the
  close of session ``t+h`` (see :func:`label_available_dates`). The last ``h`` rows can never
  have a target and are used for inference only.
* ``y_t`` is NaN unless *all* ``h`` future returns exist (``min_periods = h``).

:func:`forward_realized_vol` contains the only forward (negative) shift permitted anywhere
in ``src/``; ``tests/test_no_lookahead_patterns.py`` enforces this.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS

logger = logging.getLogger(__name__)


def _check_horizon(horizon: int) -> int:
    if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}")
    return int(horizon)


def log_returns(close: pd.Series) -> pd.Series:
    """Daily log returns ``r_t = ln(C_t / C_{t-1})`` of an adjusted close series.

    Row ``t`` uses closes ``t-1`` and ``t`` only; the first value is NaN. Non-positive or
    missing closes produce NaN returns (never +/-inf); nothing is filled.
    """
    c = close.astype("float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(c / c.shift(1))
    n_bad = int((c <= 0).sum())
    if n_bad:
        logger.warning("log_returns: %d non-positive closes produce NaN returns", n_bad)
    r = r.mask(np.isinf(r))
    return r.rename("log_return")


def forward_realized_vol(returns: pd.Series, horizon: int, trading_days: int = TRADING_DAYS) -> pd.Series:
    """Forward annualised RMS realised volatility over the next ``horizon`` sessions.

    ``y_t = sqrt((trading_days / h) * sum_{i=1..h} r_{t+i}^2)``.

    Implementation: ``(r**2).rolling(h, min_periods=h).sum()`` is the trailing sum
    ``sum_{i=0..h-1} r_{s-i}^2`` on row ``s``; shifting it by ``-h`` moves the value computed
    on row ``s = t+h`` to row ``t``, i.e. ``sum_{i=1..h} r_{t+i}^2``. This is the ONLY
    forward shift in the code base. The result is NaN unless all ``h`` future returns
    exist, so the last ``h`` rows are always NaN.
    """
    h = _check_horizon(horizon)
    if trading_days <= 0:
        raise ValueError("trading_days must be positive")
    sq = returns.astype("float64") ** 2
    future_sum = sq.rolling(h, min_periods=h).sum().shift(-h)
    y = np.sqrt(future_sum * (trading_days / h))
    return y.rename(f"target_rv_{h}")


def label_available_dates(index: pd.DatetimeIndex, horizon: int) -> pd.Series:
    """Date on which the target of each row becomes observable: session ``t+h`` of ``index``.

    ``index`` is the trading-session index of the modelling frame (one row per session),
    so ``t+h`` counts *sessions*, not calendar days. The last ``h`` rows get ``NaT`` because
    their label windows extend beyond the available data. Implemented positionally (no
    shifting of data), preserving the index's datetime resolution.
    """
    h = _check_horizon(horizon)
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a pandas DatetimeIndex")
    k = min(h, len(index))
    future = index[k:]
    missing = pd.DatetimeIndex([pd.NaT] * k, dtype=index.dtype)
    values = future.append(missing)
    return pd.Series(values, index=index, name="label_date")


def realized_vol_target(close: pd.Series, horizon: int, trading_days: int = TRADING_DAYS) -> pd.Series:
    """Convenience wrapper: :func:`forward_realized_vol` of :func:`log_returns` of ``close``."""
    return forward_realized_vol(log_returns(close), horizon, trading_days)
