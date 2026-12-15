"""Penalised log-link variance regression shared by the app and industry study.

For positive variance targets v and eta = a + Z b, minimise
mean(eta + v exp(-eta)) + alpha * b'b / 2. This is variance QLIKE up
to constants in v. The intercept is free. At the optimum the *training*
mean of v / exp(eta) is one, a useful check on the implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import TRADING_DAYS


def asymmetric_inputs(raw: np.ndarray) -> np.ndarray:
    """Log 5/20/60-day and EWMA scales, downside variance share, signed daily shock.

    Inputs are four annualised RMS volatilities, annualised downside RMS
    over 20 sessions, and today's log return. Set a flat window's two
    ratios to zero. Bound ratios at their mathematical limits, including
    when inputs are permuted separately in the importance audit.
    """
    x = np.asarray(raw, dtype=float)
    if x.ndim != 2 or x.shape[1] != 6:
        raise ValueError("expected six volatility and return features")
    x = np.where(np.isfinite(x), x, np.nan)
    out = np.empty_like(x)
    out[:, :4] = np.log(np.maximum(x[:, :4], 1e-6))
    scale = x[:, 1]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        share = np.square(x[:, 4] / scale)
        shock = np.sqrt(TRADING_DAYS) * x[:, 5] / scale
    out[:, 4] = np.where(scale == 0, 0.0, np.clip(share, 0, 1))
    out[:, 5] = np.where(scale == 0, 0.0, np.clip(shock, -np.sqrt(20), np.sqrt(20)))
    return out


@dataclass(frozen=True)
class VarianceFit:
    """One fitted window. Statistics are learned exclusively from that window."""

    center: np.ndarray
    scale: np.ndarray
    medians: np.ndarray
    intercept: float
    slopes: np.ndarray
    iterations: int
    gradient_norm: float

    @classmethod
    def train(cls, X: np.ndarray, variance: np.ndarray, alpha: float,
              *, max_iter: int = 60) -> VarianceFit:
        x, y = np.asarray(X, dtype=float), np.asarray(variance, dtype=float)
        if x.ndim != 2 or min(x.shape) == 0 or y.shape != (len(x),):
            raise ValueError("expected feature shape (n, p) and variance shape (n,)")
        if not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError("variance must be finite and positive")
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")

        missing = ~np.isfinite(x)
        if missing.all(axis=0).any():
            raise ValueError("a training feature is entirely missing")
        medians = None
        if missing.any():
            medians = np.nanmedian(np.where(missing, np.nan, x), axis=0)
            x = np.where(missing, medians, x)
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.0
        z = np.column_stack((np.ones(len(x)), (x - center) / scale))
        penalty = np.full(z.shape[1], float(alpha))
        penalty[0] = 0
        beta = np.zeros(z.shape[1])
        beta[0] = np.log(y.mean())

        # The Hessian is positive definite for alpha > 0 and a nonempty
        # sample. Damping avoids overshooting when a new shock dominates.
        for step in range(max_iter):
            eta = z @ beta
            ratio = y * np.exp(-eta)
            grad = (z.T @ (1 - ratio)) / len(y) + penalty * beta
            norm = float(np.max(np.abs(grad)))
            if norm < 1e-9:
                # Complete training panels need no imputation during scoring.
                # Retain true training medians for novel missing app inputs.
                if medians is None:
                    medians = np.median(x, axis=0)
                return cls(center, scale, medians, float(beta[0]), beta[1:], step, norm)
            hessian = (z.T * ratio) @ z / len(y) + np.diag(penalty)
            direction = np.linalg.solve(hessian, grad)
            delta = z @ direction
            decrement = grad @ direction
            length = 1.0
            for _ in range(40):
                # Evaluate the objective *change* via expm1 to avoid subtracting
                # two nearly equal large objectives close to convergence.
                with np.errstate(over="ignore"):
                    change = np.mean(ratio * np.expm1(length * delta) - length * delta)
                change += (penalty * direction) @ (0.5 * length**2 * direction - length * beta)
                if change <= -1e-4 * length * decrement:
                    beta -= length * direction
                    break
                length *= 0.5
            else:
                raise RuntimeError("variance regression line search failed")
        raise RuntimeError(f"variance regression failed to converge in {max_iter} iterations")

    def variance(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.slopes):
            raise ValueError("incompatible prediction feature shape")
        if not np.isfinite(x).all():
            x = np.where(np.isfinite(x), x, self.medians)
        z = (x - self.center) / self.scale
        log_v = self.intercept + np.einsum("ij,j->i", z, self.slopes)
        with np.errstate(over="raise", invalid="raise"):
            return np.exp(log_v)
