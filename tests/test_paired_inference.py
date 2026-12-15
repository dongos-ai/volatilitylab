"""Exercise the exact finite-sample resampling scheme, including a partial last block."""

import numpy as np
import pytest

from src.evaluation.paired import block_comparisons, circular_means, holm


@pytest.mark.parametrize("block", [1, 3, 5, 10])
def test_vectorised_block_means_match_explicit_circular_indices(block: int) -> None:
    values = np.arange(30, dtype=float).reshape(10, 3) ** 2
    rng = np.random.default_rng(19)
    starts = rng.integers(10, size=(151, -(-10 // block)))
    expected = []
    for row in starts:
        idx = np.concatenate([(np.arange(block) + start) % 10 for start in row])[:10]
        expected.append(values[idx].mean(axis=0))
    actual = circular_means(values, block, 151, seed=19)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_paired_draws_preserve_dependence_and_direction() -> None:
    rng = np.random.default_rng(17)
    x = rng.normal(0.08, 0.2, size=287)
    data = np.column_stack([x, -x, x * 2, np.zeros(len(x))])
    draws = circular_means(data, 19, 999, seed=10)
    a, b, c, tie = block_comparisons(data, 19, 999, seed=10)
    assert a["delta"] == pytest.approx(np.mean(x))
    assert a["lo"] == pytest.approx(2 * np.mean(x) - np.quantile(draws[:, 0], 0.975))
    assert a["hi"] == pytest.approx(-b["lo"])
    assert c["lo"] == pytest.approx(2 * a["lo"])
    assert a["p"] == b["p"] == c["p"] == 0.001
    assert tie["lo"] == tie["hi"] == 0 and tie["p"] == 1
    assert a["se"] == pytest.approx(np.std(draws[:, 0], ddof=1))


def test_bootstrap_pvalue_centres_under_the_null() -> None:
    x = np.random.default_rng(51).normal(0.05, 1, size=(100, 1))
    draws = circular_means(x, 7, 400, seed=6)
    count = np.sum(np.abs(draws[:, 0] - x.mean()) >= abs(x.mean()))
    (result,) = block_comparisons(x, 7, 400, seed=6)
    assert result["p"] == pytest.approx((1 + count) / 401)


def test_adjustment_respects_original_order_ties_and_stepdown() -> None:
    np.testing.assert_allclose(holm([0.08, 0.011, 0.9, 0.012]), [0.16, 0.044, 0.9, 0.044])
    np.testing.assert_allclose(holm([0.03, 0.03, 0.03, 0.99]), [0.12, 0.12, 0.12, 0.99])
    np.testing.assert_allclose(holm([0.8, 0.96]), [1, 1])
    for values in [[], [0.3, np.nan], [-0.1], [1.01]]:
        with pytest.raises(ValueError):
            holm(values)


@pytest.mark.parametrize(
    "x,b,n",
    [
        (np.ones((3, 2)), 0, 20),
        (np.ones(10), 2, 20),
        (np.ones((0, 2)), 3, 2),
        (np.ones((30, 2)), 1, 1),
        (np.ones((10, 2)), 11, 100),
        (np.full((30, 1), np.inf), 2, 20),
    ],
)
def test_invalid_inputs_fail_explicitly(x, b, n) -> None:
    with pytest.raises(ValueError):
        circular_means(x, b, n, seed=0)


def test_a_column_has_the_same_draws_when_scored_alone_or_with_another_model():
    x = np.random.default_rng(173).normal(size=(5013, 2))
    paired = circular_means(x, 63, 999, 77)
    for j in range(2):
        separate = circular_means(x[:, j : j + 1], 63, 999, 77)
        np.testing.assert_array_equal(paired[:, j], separate[:, 0])
