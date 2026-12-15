"""Point-forecast loss functions shared by model tuning and evaluation.

All inputs are annualised volatilities in decimal units. QLIKE is computed on the
*variance* scale (Patton, 2011):

    L(s2, h2) = s2 / h2 - ln(s2 / h2) - 1,   s2 = realised variance, h2 = forecast variance

It is zero for a perfect forecast, strictly positive otherwise, and penalises
under-prediction of variance more heavily than over-prediction. It is robust to noise in
the realised-variance proxy for ranking forecasts.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

_EPS = 1e-12


def _pair(y: ArrayLike, p: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    if y_arr.shape != p_arr.shape:
        raise ValueError(f"shape mismatch: {y_arr.shape} vs {p_arr.shape}")
    return y_arr, p_arr


def mae(y: ArrayLike, p: ArrayLike) -> float:
    y_arr, p_arr = _pair(y, p)
    if y_arr.size == 0:
        return float("nan")
    return float(np.mean(np.abs(y_arr - p_arr)))


def rmse(y: ArrayLike, p: ArrayLike) -> float:
    y_arr, p_arr = _pair(y, p)
    if y_arr.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_arr - p_arr) ** 2)))


def variance_ratios(y_vol: ArrayLike, p_vol: ArrayLike) -> np.ndarray:
    """Realised divided by forecast variance, with the same floor as QLIKE."""
    y_arr, p_arr = _pair(y_vol, p_vol)
    s2 = np.maximum(y_arr**2, _EPS)
    h2 = np.maximum(p_arr**2, _EPS)
    return s2 / h2


def qlike_losses(y_vol: ArrayLike, p_vol: ArrayLike) -> np.ndarray:
    """Per-observation QLIKE on the variance scale (see module docstring)."""
    ratio = variance_ratios(y_vol, p_vol)
    return ratio - np.log(ratio) - 1.0


def qlike(y_vol: ArrayLike, p_vol: ArrayLike) -> float:
    losses = qlike_losses(y_vol, p_vol)
    if losses.size == 0:
        return float("nan")
    return float(np.mean(losses))
