"""Check every offset on small clocks, independently of the jump sweep and kernel integral."""

import numpy as np
import pytest

from src.intraday.phase import Distribution, distribution
from src.intraday.phase_check import mean_square


def brute(t, p, prior, *, step, span):
    """At integer clocks, evaluating at the right endpoint covers the preceding unit."""
    levels = np.r_[prior, p]
    out = []
    for u in range(step + 1):
        cuts = np.r_[0, np.arange(u or step, span, step), span]
        marks = levels[np.searchsorted(t, cuts)]
        out.append(np.sum(np.diff(np.log(marks)) ** 2))
    assert out[0] == out[-1]
    return np.asarray(out[1:])


def test_step_at_an_exact_clock_and_in_the_final_interval():
    # Log price 0 -> 1 at offset 1 -> 0 at offset 3. Only 20% of
    # starts can see the excursion. A cut exactly at the second trade sees 1.
    law = distribution([1, 3], [np.e, 1], 1, step=10, span=10)
    np.testing.assert_array_equal(law.end, [1, 3, 10])
    np.testing.assert_allclose(law.rv, [0, 2, 0], atol=1e-14)
    assert law.mean == pytest.approx(0.4)
    np.testing.assert_allclose(law.percentiles(), [0] * 81 + [2] * 20, atol=1e-14)


def test_percentile_for_integer_ties_near_clock_limit():
    # Exact inverse, no interpolation or integer overflow even for 2**63-sized products.
    unit = 9_000_000_000_000_000
    law = Distribution(np.array([95 * unit, 100 * unit]), np.array([0.1, 0.2]))
    assert law.percentiles()[95] == 0.1
    assert law.percentiles()[96] == 0.2


@pytest.mark.parametrize("step,span", [(1, 14), (3, 30), (8, 12), (17, 13), (9, 9), (31, 100)])
def test_all_small_offsets_match_direct_cuts(step, span):
    r = np.random.default_rng(9875)
    for n in (0, 1, 5, 20, 80, 130):
        for _ in range(8):
            t = np.sort(r.integers(0, span, n))
            p = np.exp(r.normal(size=n))
            law = distribution(t, p, 2, step=step, span=span)
            expected = brute(t, p, 2, step=step, span=span)
            actual = np.repeat(law.rv, law.widths)
            assert (law.widths > 0).all()
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(
                law.percentiles(),
                np.quantile(expected, np.arange(101) / 100, method="inverted_cdf"),
                rtol=1e-10,
                atol=1e-12,
            )
            assert law.mean == pytest.approx(mean_square(t, p, 2, step=step, span=span), rel=1e-11, abs=1e-12)


def test_multi_cut_ties_first_print_and_zero_duration_neighbour():
    t = [0, 0, 3, 5, 5, 5, 6, 8, 10, 15, 19]
    p = [200, 4, 2, 8, 2, 4, 4, 1, 8, 16, 8]
    law = distribution(t, p, 2, step=5, span=20)
    direct = brute(t, p, 2, step=5, span=20)
    np.testing.assert_allclose(np.repeat(law.rv, law.widths), direct)
    np.testing.assert_allclose(law.rv[-1], direct[-1])


def test_measurements_are_invariant_to_price_units_and_clock_resolution():
    t = np.array([1, 2, 6, 6, 7, 10])
    p = np.array([35.0, 40, 38, 35, 25, 39])
    first = distribution(t, p, 37, step=5, span=11)
    scale = 10**16
    second = distribution(t * scale, p * 9, 37 * 9, step=5 * scale, span=11 * scale)
    np.testing.assert_array_equal(second.end, first.end * scale)
    np.testing.assert_allclose(second.rv, first.rv, rtol=1e-13)
    np.testing.assert_allclose(second.percentiles(), first.percentiles(), rtol=1e-13)


@pytest.mark.parametrize(
    "override",
    [
        {"step": True},
        {"step": 0},
        {"span": 0.5},
        {"prices": [0]},
        {"prices": [np.inf]},
        {"prior": np.nan},
        {"prior": [1]},
        {"times": [0.0]},
        {"times": [-1]},
        {"times": [10]},
        {"times": [3, 2], "prices": [1, 3]},
        {"times": [1, 3]},
        {"prices": ["1"]},
        {"times": [[1]]},
    ],
)
def test_reject_malformed_clock_or_prices(override):
    args = {"times": [0], "prices": [1.0], "prior": 1, "step": 2, "span": 10}
    with pytest.raises(ValueError):
        distribution(**(args | override))
