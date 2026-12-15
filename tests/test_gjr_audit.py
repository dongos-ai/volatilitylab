"""Check the independent GJR fit diagnostic, including active constraints."""

import numpy as np
import pytest

from src.industry.gjr_audit import _forward_score, _residual, audit_gjr_fit


def test_forward_score_matches_scalar_likelihood_differences():
    x = np.random.default_rng(231).standard_normal(241)
    theta = np.array([0.13, 0.07, 0.15, 0.71])

    def loss(parameters):
        omega, alpha, gamma, beta = parameters
        variance = np.mean(x[:63] ** 2)
        total = 0
        for r in x:
            total += np.log(variance) + r**2 / variance
            variance = omega + (alpha + gamma * (r < 0)) * r**2 + beta * variance
        return total / len(x)

    epsilon = 1e-6
    expected = [(loss(theta + d) - loss(theta - d)) / (2 * epsilon) for d in epsilon * np.eye(4)]
    gradient, scale = _forward_score(theta, x)
    np.testing.assert_allclose(gradient, expected, rtol=1e-7, atol=1e-9)
    assert np.all(scale > 0)


def test_fit_conditions_distinguish_allowed_and_forbidden_directions():
    scale = np.array([2.0, 3.0, 4.0, 5.0])
    # Alpha is at its lower bound and expected persistence is at the upper cap.
    theta = np.array([0.15, 0, 0.1, 0.949])
    alpha = np.array([0, 1, 0, 0])
    rho = np.array([0, 1, 0.5, 1])
    assert _residual(theta, alpha - 2 * rho, scale) < 1e-12
    assert _residual(theta, -alpha - 2 * rho, scale) > 0.1
    assert _residual(theta, alpha + 2 * rho, scale) > 0.1
    interior = np.array([0.15, 0.05, 0.1, 0.8])
    assert _residual(interior, alpha, scale) == pytest.approx(1 / 3)


@pytest.mark.parametrize("magnitude", [0.001, 1.0, 1000.0])
def test_zero_sensitivity_and_a_correct_constant_fit_are_valid(magnitude):
    # There are no negative shocks. The gamma derivative is identically zero.
    returns = np.full(170, magnitude)
    audit_gjr_fit(returns, (magnitude**2, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="optimality"):
        audit_gjr_fit(returns, (2 * magnitude**2, 0.0, 0.0, 0.0))


@pytest.mark.parametrize(
    "theta", [(0, 0.0, 0.0, 0.0), (0.1, -0.1, 0.4, 0.8), (0.1, 0, 0.1, 0.95), (0.1, np.nan, 0, 0)]
)
def test_fit_diagnostic_rejects_infeasible_coefficients(theta):
    with pytest.raises(ValueError, match="infeasible"):
        audit_gjr_fit(np.ones(170), theta)


def test_fit_diagnostic_rejects_unidentified_history():
    with pytest.raises(ValueError, match="training variance"):
        audit_gjr_fit(np.zeros(230), (1.0, 0.0, 0.0, 0.0))
