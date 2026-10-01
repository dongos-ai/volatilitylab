"""Canonical causal volatility estimators.

These functions are shared by the feature builder (``src.features.engineering``) and the
baseline forecasters (``src.models.baselines``) so that the EWMA *feature* and the EWMA
*baseline forecast* are numerically identical.

Both estimators are root-mean-square (they do not subtract a sample mean), matching the
forecast target ``sigma_(t,h) = sqrt((252/h) * sum r_(t+i)^2)``. Row ``t`` uses returns up
to and including ``r_t`` only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS


def trailing_realized_vol(returns: pd.Series, window: int, trading_days: int = TRADING_DAYS) -> pd.Series:
    """Annualised trailing RMS volatility: ``sqrt(252/window * sum_{i=0}^{window-1} r_{t-i}^2)``.

    NaN until ``window`` non-missing returns are available in the window.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    sq = returns.astype(float) ** 2
    total = sq.rolling(window, min_periods=window).sum()
    return np.sqrt(total * (trading_days / window)).rename(f"rv_{window}")


def ewma_volatility(
    returns: pd.Series,
    lam: float = 0.94,
    init_window: int = 20,
    trading_days: int = TRADING_DAYS,
) -> pd.Series:
    """RiskMetrics-style EWMA volatility, annualised.

    ``s2`` is initialised on the row of the ``init_window``-th valid return as the mean of
    the first ``init_window`` squared returns, then updated recursively::

        s2_t = lam * s2_{t-1} + (1 - lam) * r_t^2

    Rows before initialisation are NaN, so no value depends on later returns. A missing
    return leaves the variance unchanged (no update) rather than inventing a value.
    """
    if not 0.0 < lam < 1.0:
        raise ValueError("lam must be in (0, 1)")
    if init_window < 1:
        raise ValueError("init_window must be >= 1")
    r = returns.astype(float).to_numpy()
    out = np.full(r.shape, np.nan)
    valid_positions = np.flatnonzero(np.isfinite(r))
    if valid_positions.size < init_window:
        return pd.Series(out, index=returns.index, name="ewma_vol")
    init_pos = valid_positions[init_window - 1]
    s2 = float(np.mean(r[valid_positions[:init_window]] ** 2))
    out[init_pos] = s2
    for pos in range(init_pos + 1, r.size):
        if np.isfinite(r[pos]):
            s2 = lam * s2 + (1.0 - lam) * r[pos] ** 2
        out[pos] = s2
    return pd.Series(np.sqrt(out * trading_days), index=returns.index, name="ewma_vol")
