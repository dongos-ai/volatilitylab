"""Rebuild supervised forecasts from the source panel, without importing the training code.

The ridge prediction is solved from its normal equations. For the five log-link
fits, replay the recorded coefficients on independently constructed features
and check the gradient of the strictly convex penalised loss. Forecasts alone
cannot certify that the coefficients came from the correct training window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.config import TRADING_DAYS
from src.industry.source import Study


def _features(r: np.ndarray) -> np.ndarray:
    """Reference implementation using explicit trailing windows and a scalar EWMA."""
    x = np.full((len(r), 6), np.nan)
    for col, window in enumerate((5, 20, 60)):
        daily = sliding_window_view(r * r, window).mean(axis=1)
        x[window - 1 :, col] = np.sqrt(TRADING_DAYS * daily)
    x[19, 3] = x[19, 1]
    for i in range(20, len(r)):
        x[i, 3] = np.sqrt(0.94 * x[i - 1, 3] ** 2 + 0.06 * TRADING_DAYS * r[i] ** 2)
    trailing = sliding_window_view(r, 20)
    total = (trailing**2).sum(axis=1)
    neg = (np.minimum(trailing, 0) ** 2).sum(axis=1)
    positive = total > 0
    x[19:, 4] = np.divide(neg, total, where=positive, out=np.zeros(len(total)))
    x[19:, 5] = np.divide(r[19:], np.sqrt(total / 20), where=positive, out=np.zeros(len(total)))
    x[:, :4] = np.log(np.maximum(x[:, :4], 1e-6))
    return x


def reference_inputs(simple: pd.DataFrame, member: str) -> dict[str, np.ndarray]:
    own = _features(np.log1p(simple[member].to_numpy()))
    others = simple.to_numpy()[:, simple.columns != member]
    peer = _features(np.log1p(others.sum(axis=1) / others.shape[1]))
    designs = {"symmetric": own[:, :4], "own": own}
    for name, lag in (("peers", 0), ("lag1", 1), ("stale", 252)):
        delayed = np.full_like(peer, np.nan)
        delayed[lag:] = peer[: len(peer) - lag]
        designs[name] = np.column_stack((own, delayed))
    return {name: np.asfortranarray(matrix) for name, matrix in designs.items()}


def audit_regressions(
    designs: dict[str, np.ndarray],
    squared: np.ndarray,
    predictions: pd.DataFrame,
    fits: pd.DataFrame,
    start: int,
    horizon: int,
    plan: Study,
) -> None:
    """Independently reconstruct every supervised prediction on one industry and horizon."""
    variance = TRADING_DAYS * sliding_window_view(squared[1:], horizon).mean(axis=1)
    variance = np.maximum(variance, 1e-10)
    implied = {key: np.empty(len(predictions)) for key in (*designs, "har_ridge")}
    schedule = range(start, len(variance), plan.refit)
    for t, fit in zip(schedule, fits.itertuples(), strict=True):
        # The final h-day observation ends exactly at the refit close.
        train = slice(t - horizon + 1 - plan.train, t - horizon + 1)
        y = variance[train]
        end = min(t + plan.refit, len(variance))
        dest = slice(t - start, end - start)
        for name, raw in designs.items():
            x = raw[train]
            center, scale = x.mean(axis=0), x.std(axis=0)
            scale[scale < 1e-12] = 1.0
            z = (x - center) / scale
            test = (raw[t:end] - center) / scale
            if name == "symmetric":
                log_vol = 0.5 * np.log(y)
                beta = np.linalg.solve(z.T @ z + 10 * np.eye(4), z.T @ (log_vol - log_vol.mean()))
                implied["har_ridge"][dest] = np.exp(log_vol.mean() + test @ beta)

            slopes = np.asarray(getattr(fit, f"{name}_slopes", None), dtype=float)
            intercept = getattr(fit, f"{name}_intercept", np.nan)
            if slopes.shape != (x.shape[1],) or not np.isfinite(slopes).all() or not np.isfinite(intercept):
                raise ValueError(f"missing or invalid {name} coefficients")
            residual = 1 - y / np.exp(intercept + z @ slopes)
            score = z.T @ residual / len(y) + plan.alpha * slopes
            norm = np.max(np.abs(np.r_[residual.mean(), score]))
            if not np.isfinite(norm) or norm > 1e-8:
                raise ValueError(f"{name} optimality check failed at {fit.refit_date.date()}")
            implied[name][dest] = np.exp(0.5 * (intercept + test @ slopes))

    for name, path in implied.items():
        if not np.allclose(predictions[name], np.maximum(path, 1e-5), rtol=2e-9, atol=2e-11):
            raise ValueError(f"{name} differs from independent regression replay")
