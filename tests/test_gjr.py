"""Checks against scalar recursions, finite differences and scale invariance."""

import numpy as np
import pytest
from scipy.optimize import check_grad

from src.models.gjr import GjrFit, conditional_variance, fit_gjr, objective


def test_recursion_and_likelihood_match_direct_loop() -> None:
    r = np.array([0.03, -0.02, 0.01, -0.08, 0.05, 0.01])
    theta = np.array([2e-6, 0.04, 0.13, 0.86])
    initial = 1.1e-4
    v = [initial]
    for ret in r:
        v.append(2e-6 + 0.04 * ret**2 + 0.13 * min(ret, 0)**2 + 0.86 * v[-1])
    np.testing.assert_allclose(conditional_variance(theta, r, initial), v, rtol=1e-14)
    loss, _ = objective(theta, r, initial)
    assert loss == pytest.approx(np.mean(np.log(v[:-1]) + r**2 / v[:-1]))


@pytest.mark.parametrize("seed", [3, 49, 1001])
def test_analytic_score_is_derivative_of_objective(seed: int) -> None:
    r = np.random.default_rng(seed).normal(size=320)
    theta = np.array([0.05, 0.1, 0.1, 0.8])
    error = check_grad(lambda t: objective(t, r, 1)[0], lambda t: objective(t, r, 1)[1], theta)
    assert error < 2e-6


def test_each_origin_uses_the_just_observed_return_and_averages_variance() -> None:
    fitted = GjrFit(omega=2e-6, alpha=0.04, gamma=0.13, beta=0.86, next_var=1e-4)
    r = np.array([-0.02, 0.03, 0.01])
    one = fitted.forecast(r, 1)
    expected = [1e-4]
    for x in r:
        expected.append(2e-6 + (0.04 + 0.13 * (x < 0)) * x*x + 0.86 * expected[-1])
    np.testing.assert_allclose(one**2 / 252, expected)
    twenty = []
    for v in expected:
        path = [v]
        for _ in range(19):
            path.append(2e-6 + (0.04 + 0.13 / 2 + 0.86) * path[-1])
        twenty.append(np.sqrt(252 * np.mean(path)))
    np.testing.assert_allclose(fitted.forecast(r, 20), twenty)
    assert fitted.forecast([], 20)[0] == pytest.approx(twenty[0])
    assert fitted.forecast([-0.05], 5)[1] > fitted.forecast([0.05], 5)[1]


def test_fit_is_stationary_and_equivariant_in_units() -> None:
    rng = np.random.default_rng(100)
    r = np.zeros(2520)
    v = 1e-4
    for i in range(len(r)):
        r[i] = rng.normal() * np.sqrt(v)
        v = 3e-6 + (0.04 + 0.12 * (r[i] < 0)) * r[i] ** 2 + 0.87 * v
    fitted = fit_gjr(r)
    assert 0.80 < fitted.persistence <= 0.999001
    assert min(fitted.omega, fitted.alpha, fitted.gamma, fitted.beta) >= 0
    assert fitted.gamma > 0.05
    np.testing.assert_allclose(fit_gjr(100*r).forecast([0.8], 20),
                               100*fitted.forecast([0.008], 20), rtol=2e-5)


@pytest.mark.parametrize("r", [np.zeros(500), np.ones(4), np.full(70, np.nan), np.ones((100, 2))])
def test_invalid_input_rejected(r: np.ndarray) -> None:
    with pytest.raises(ValueError):
        fit_gjr(r)


def test_fail_closed_on_optimizer_failure(monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr("src.models.gjr.minimize",
                        lambda *a, **kw: SimpleNamespace(success=False, message="forced failure"))
    with pytest.raises(RuntimeError, match="GJR"):
        fit_gjr(np.arange(101) * 0.01)
    fit = GjrFit(omega=0.01, alpha=0.1, gamma=0.2, beta=0.7, next_var=0.5)
    with pytest.raises(ValueError):
        fit.forecast([], 0)
    with pytest.raises(ValueError):
        fit.forecast([1, np.nan], 5)
