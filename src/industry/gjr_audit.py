"""Check GJR estimation independently of the optimiser and its reverse-mode score."""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from scipy.signal import lfilter

# In unit-RMS coordinates the estimator bounds omega and caps expected persistence.
_LOWER = np.array([1e-8, 0.0, 0.0, 0.0])
_RHO = np.array([0.0, 1.0, 0.5, 1.0])
_CAP = 0.999
_ACTIVE = 1e-8
_SCORE_LIMIT = 1e-3


def _forward_score(theta: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and RMS sensitivities of log variance, with the initial state held fixed."""
    omega, alpha, gamma, beta = theta
    squared = x * x
    negative = squared * (x < 0)
    initial = max(float(squared[:63].mean()), 1e-8)
    # v[0] is predetermined. The last shock updates the forecast, not this likelihood.
    forcing = omega + alpha * squared[:-1] + gamma * negative[:-1]
    v = lfilter([1.0], [1.0, -beta], np.r_[initial, forcing])
    # D[t+1] = (1, x[t]^2, min(x[t],0)^2, v[t]) + beta * D[t]. D[0] = 0.
    inputs = np.stack((np.ones(len(x) - 1), squared[:-1], negative[:-1], v[:-1]))
    z = lfilter([1.0], [1.0, -beta], inputs, axis=1) / v[1:]
    gradient = z @ (1 - squared[1:] / v[1:]) / len(x)
    scale = np.sqrt((z * z).sum(axis=1) / len(x))
    # With no negative shocks, gamma has zero sensitivity and zero score.
    return gradient, np.where(scale > 0, scale, 1.0)


def _residual(theta: np.ndarray, gradient: np.ndarray, scale: np.ndarray) -> float:
    """Distance of the gradient to the cone allowed by active constraints."""
    normals = list(np.eye(4)[theta - _LOWER <= _ACTIVE])
    if _CAP - _RHO @ theta <= _ACTIVE:
        normals.append(-_RHO)
    if not normals:
        return float(np.linalg.norm(gradient / scale))
    # Nonnegative multipliers allow a positive gradient at a lower bound
    # and a negative multiple of the persistence gradient at the upper cap.
    _, distance = nnls(np.array(normals).T / scale[:, None], gradient / scale)
    return float(distance)


def audit_gjr_fit(returns: np.ndarray, coefficients: tuple[float, ...]) -> None:
    """Reject infeasible dynamics and large violations of necessary first-order conditions."""
    variance = float(np.mean(returns**2))
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("invalid GJR training variance")
    theta = np.array(coefficients, dtype=float)
    theta[0] /= variance
    if (
        not np.isfinite(theta).all()
        or theta[0] < _LOWER[0] * (1 - 1e-8)
        or (theta[1:] < 0).any()
        or _RHO @ theta > _CAP + _ACTIVE
    ):
        raise ValueError("infeasible GJR coefficients")
    gradient, scale = _forward_score(theta, returns / np.sqrt(variance))
    if not np.isfinite(gradient).all() or not np.isfinite(scale).all():
        raise ValueError("non-finite GJR training score")
    distance = _residual(theta, gradient, scale)
    if not np.isfinite(distance) or distance > _SCORE_LIMIT:
        raise ValueError(f"GJR optimality check failed (scaled residual {distance:.3g})")
