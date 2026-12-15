"""Zero-mean GJR-GARCH(1,1) comparator for the ticker holdout and industry study.

One Gaussian quasi-likelihood fit serves every forecast horizon. Innovations
are assumed symmetric only for projecting future negative squared shocks.
The data are rescaled to unit RMS for optimisation and restored on output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from src.config import TRADING_DAYS

_MAX_PERSISTENCE = 0.999
_PERSISTENCE = np.array([0.0, 1.0, 0.5, 1.0])


def conditional_variance(theta: np.ndarray, returns: np.ndarray, initial: float) -> np.ndarray:
    """Return v[0..n]. v[i] precedes return i and v[n] is the next-day forecast."""
    omega, alpha, gamma, beta = theta
    shocks = omega + alpha * returns**2 + gamma * np.minimum(returns, 0) ** 2
    out = np.empty(len(returns) + 1)
    out[0] = initial
    if len(returns):
        out[1:] = lfilter([1.0], [1.0, -beta], shocks, zi=[beta * initial])[0]
    return out


def objective(theta: np.ndarray, returns: np.ndarray, initial: float) -> tuple[float, np.ndarray]:
    """Mean negative twice Gaussian log likelihood (up to a constant) and exact gradient."""
    v = conditional_variance(theta, returns, initial)[:-1]
    squared = returns**2
    ratio = squared / v
    loss = np.mean(np.log(v) + ratio)
    # Adjoint of the variance recursion. Each v[t] affects all future
    # losses through beta. A single reversed filter accounts for them all.
    local = (1 - ratio) / v
    weights = lfilter([1.0], [1.0, -theta[3]], local[:0:-1])[::-1] / len(v)
    score = np.array(
        [
            weights.sum(),
            weights @ squared[:-1],
            weights @ (np.minimum(returns[:-1], 0) ** 2),
            weights @ v[:-1],
        ]
    )
    return float(loss), score


@dataclass(frozen=True)
class GjrFit:
    omega: float
    alpha: float
    gamma: float
    beta: float
    next_var: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.gamma / 2 + self.beta

    def forecast(self, subsequent_returns: np.ndarray, horizon: int) -> np.ndarray:
        """Annualised volatility at the refit close and each subsequent close.

        Only filter observations *after* the refit. For each origin average
        h conditional daily variances before taking the square root.
        """
        updates = np.asarray(subsequent_returns, dtype=float)
        if updates.ndim != 1 or not np.isfinite(updates).all():
            raise ValueError("expected a vector of finite updates")
        if not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        rho = self.persistence
        if not (0 <= rho < 1 and self.omega > 0 and self.next_var > 0):
            raise ValueError("GJR dynamics must be positive and stationary")
        theta = np.array([self.omega, self.alpha, self.gamma, self.beta])
        one = conditional_variance(theta, updates, self.next_var)
        weight = (1 - rho**horizon) / (horizon * (1 - rho))
        long_run = self.omega / (1 - rho)
        return np.sqrt(TRADING_DAYS * (weight * one + (1 - weight) * long_run))


def fit_gjr(returns: np.ndarray) -> GjrFit:
    """Constrained QMLE with two deterministic starts. Never drop a failed window."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 63 or not np.isfinite(r).all():
        raise ValueError("GJR needs at least 63 finite daily returns")
    scale2 = float(np.mean(r**2))
    if scale2 <= 0:
        raise ValueError("a flat return history cannot identify GJR dynamics")
    x = r / np.sqrt(scale2)
    initial = max(float(np.mean(x[:63] ** 2)), 1e-8)
    constraint = {
        "type": "ineq",
        "fun": lambda t: _MAX_PERSISTENCE - _PERSISTENCE @ t,
        "jac": lambda t: -_PERSISTENCE,
    }
    candidates = []
    for start in ([0.03, 0.04, 0.10, 0.88], [0.1, 0.1, 0.0, 0.8]):
        result = minimize(
            objective,
            start,
            args=(x, initial),
            method="SLSQP",
            jac=True,
            bounds=[(1e-8, None), (0, 1), (0, 2), (0, 1)],
            constraints=constraint,
            options={"ftol": 1e-10, "maxiter": 200},
        )
        if (
            result.success
            and np.isfinite(result.fun)
            and np.min(result.x) >= 0
            and _PERSISTENCE @ result.x <= _MAX_PERSISTENCE + 1e-8
        ):
            candidates.append(result)
    if not candidates:
        raise RuntimeError("GJR fit did not find a converged stationary solution")
    theta = min(candidates, key=lambda result: result.fun).x
    next_var = conditional_variance(theta, x, initial)[-1] * scale2
    return GjrFit(float(theta[0] * scale2), *map(float, theta[1:]), float(next_var))
