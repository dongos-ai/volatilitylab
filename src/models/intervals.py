"""Split-conformal prediction intervals on log-volatility residuals.

Method (documented in the methodology and shown in the UI)
---------------------------------------------------------
For one refit at session ``T`` the model is fitted on the (purged) training rows only and
then predicts the calibration rows ``c0 .. T-h`` whose outcomes are all observable at the
close of ``T``. The log residuals on those rows are

    e_i = ln(y_i) - ln(pred_i),        i = 1..n

With ``alpha = 1 - coverage`` and the *finite-sample* order-statistic ranks

    k_lo = floor((n + 1) * alpha / 2)
    k_hi = ceil((n + 1) * (1 - alpha / 2))

the interval quantiles are ``q_lo = e_(k_lo)`` (the ``k_lo``-th smallest residual; ``-inf``
if ``k_lo < 1``) and ``q_hi = e_(k_hi)`` (``+inf`` if ``k_hi > n``). A forecast ``pred`` then
gets the interval

    [pred * exp(q_lo), pred * exp(q_hi)]          (lower bound 0 when q_lo = -inf)

which is non-negative by construction. If the calibration residuals and the future residual
were exchangeable (e.g. i.i.d.), each tail would be missed with probability at most
``alpha / 2``, so coverage would be at least ``coverage``. Volatility residuals are serially
dependent and markets shift, so **realised coverage can differ from the nominal level**; the
evaluation layer reports the realised out-of-sample coverage instead of assuming it.

Note: the point forecast is not guaranteed to lie inside the interval (if more than
``1 - alpha/2`` of the calibration residuals share a sign, i.e. the model was systematically
biased on the calibration rows, both bounds sit on one side of the point).

Floating-point note: ``coverage`` is converted to a rational with
``Fraction(coverage).limit_denominator(10**6)`` before computing the ranks, so e.g.
``coverage=0.8, n=99`` gives exactly ``k_lo = 10`` and ``k_hi = 90`` (naive float arithmetic
gives 9 and 91 because ``1 - 0.8 = 0.19999999999999996``).
"""

from __future__ import annotations

import logging
import math
from fractions import Fraction

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def conformal_ranks(n: int, coverage: float) -> tuple[int, int]:
    """Return ``(k_lo, k_hi)`` = ``(floor((n+1)*alpha/2), ceil((n+1)*(1-alpha/2)))`` exactly."""
    if not 0.0 < coverage < 1.0:
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    if n < 0:
        raise ValueError("n must be >= 0")
    alpha = 1 - Fraction(coverage).limit_denominator(10**6)
    k_lo = math.floor((n + 1) * alpha / 2)
    k_hi = math.ceil((n + 1) * (1 - alpha / 2))
    return int(k_lo), int(k_hi)


def log_residuals(y: np.ndarray | pd.Series, pred: np.ndarray | pd.Series) -> np.ndarray:
    """``ln(y) - ln(pred)`` for pairs where both are finite and strictly positive (others dropped)."""
    y_arr = np.asarray(y, dtype=float).ravel()
    p_arr = np.asarray(pred, dtype=float).ravel()
    if y_arr.shape != p_arr.shape:
        raise ValueError(f"shape mismatch: {y_arr.shape} vs {p_arr.shape}")
    ok = np.isfinite(y_arr) & np.isfinite(p_arr) & (y_arr > 0) & (p_arr > 0)
    return np.log(y_arr[ok]) - np.log(p_arr[ok])


def calibrate_log_residual_interval(y_cal: np.ndarray, pred_cal: np.ndarray,
                                    coverage: float = 0.8) -> tuple[float, float]:
    """Finite-sample split-conformal quantiles ``(q_lo, q_hi)`` of the log residuals.

    ``e = ln(y) - ln(pred)`` on calibration pairs that are finite and strictly positive
    (invalid pairs are dropped and logged); ``q_lo`` is the ``k_lo``-th smallest ``e``
    (``-inf`` if ``k_lo < 1``) and ``q_hi`` the ``k_hi``-th smallest (``+inf`` if
    ``k_hi > n``), with ranks from :func:`conformal_ranks`.
    """
    e = log_residuals(y_cal, pred_cal)
    n_in = int(np.asarray(y_cal).size)
    if e.size < n_in:
        logger.debug("calibration: dropped %d invalid (non-finite / non-positive) pairs", n_in - e.size)
    n = int(e.size)
    k_lo, k_hi = conformal_ranks(n, coverage)
    e_sorted = np.sort(e)
    q_lo = float(e_sorted[k_lo - 1]) if k_lo >= 1 else float("-inf")
    q_hi = float(e_sorted[k_hi - 1]) if k_hi <= n else float("inf")
    return q_lo, q_hi


def apply_interval(pred: np.ndarray | pd.Series, q_lo: float, q_hi: float) -> tuple[np.ndarray, np.ndarray]:
    """``lower = pred * exp(q_lo)`` (0 when ``q_lo == -inf``), ``upper = pred * exp(q_hi)``.

    ``upper`` is ``+inf`` when ``q_hi == +inf``. Non-finite or non-positive predictions give
    NaN bounds. The lower bound is always ``>= 0``.
    """
    if not (q_lo <= q_hi or math.isnan(q_lo) or math.isnan(q_hi)):
        raise ValueError(f"q_lo ({q_lo}) must be <= q_hi ({q_hi})")
    p = np.asarray(pred, dtype=float)
    valid = np.isfinite(p) & (p > 0)
    lower = np.full(p.shape, np.nan)
    upper = np.full(p.shape, np.nan)
    lower[valid] = 0.0 if q_lo == float("-inf") else p[valid] * math.exp(q_lo)
    upper[valid] = np.inf if q_hi == float("inf") else p[valid] * math.exp(q_hi)
    return lower, upper
