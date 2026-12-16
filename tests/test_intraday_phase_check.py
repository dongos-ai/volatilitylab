"""Independent phase averages against raw cuts and analytic return paths."""

from bisect import bisect_left
from itertools import pairwise
from math import fsum, log, log1p

import numpy as np
import pytest

from src.intraday.phase_check import mean_square


def direct(times, prices, prior, *, step, span):
    # Integer clocks make RV constant on (u-1, u]. Sample strict predecessors at u.
    levels = [prior, *prices]
    values = []
    for u in range(1, step + 1):
        cuts = [0, *range(u, span, step), span]
        path = [levels[bisect_left(times, t)] for t in cuts]
        values.append(fsum(log(b / a) ** 2 for a, b in pairwise(path)))
    return fsum(values) / step


@pytest.mark.parametrize("step", [1, 2, 4, 7, 16, 27])
def test_every_phase_against_raw_trades(step):
    rng = np.random.default_rng(314)
    for n in (0, 1, 3, 8, 40, 100):
        t = np.sort(rng.integers(16, size=n))
        p = rng.lognormal(size=n)
        expected = direct(t, p, 1.5, step=step, span=16)
        assert mean_square(t, p, 1.5, step=step, span=16) == pytest.approx(expected, rel=2e-14, abs=0)


def test_ties_keep_last_print_at_both_ends_and_ignore_instant_reversals():
    t = [0, 0, 4, 4, 11, 11]
    p = [10.0, 4.0, 1e100, 4.0, 0.25, 8.0]
    assert mean_square(t, p, 2.0, step=4, span=12) == pytest.approx(2 * log(2) ** 2)
    assert mean_square([0, 0], [1e100, 2.0], 2.0, step=4, span=12) == 0
    assert mean_square([], [], 1.0, step=4, span=12) == 0


def test_two_jumps_share_a_bin_with_triangular_probability():
    # Three of eight offsets split the two jumps. Others see a single fourfold change.
    expected = (3 * 2 * log(2) ** 2 + 5 * log(4) ** 2) / 8
    assert mean_square([1, 4], [2, 4], 1, step=8, span=6) == pytest.approx(expected)


def test_periodic_one_microsecond_excursions_do_not_cancel_numerically():
    # One microsecond out of five minutes exposes a spike at every interior cut.
    # All intermediate sampled returns are then zero, leaving just the two ends.
    step = 300_000_000
    n = 12
    ends = step * np.arange(1, n + 1)
    t = np.column_stack((ends - 2, ends - 1)).ravel()
    p = np.tile([1e300, 1e-300], n)
    expected = 2 * (log(1e300) - log(1e-300)) ** 2 / step
    assert mean_square(t, p, 1e-300, step=step, span=n * step) == pytest.approx(expected, rel=1e-14, abs=0)


def test_single_tick_smaller_than_one_ulp_of_log_price():
    a = 1e200
    b = np.nextafter(a, np.inf)
    expected = log1p((b - a) / a) ** 2
    assert mean_square([3], [b], a, step=7, span=9) == pytest.approx(expected, rel=1e-14, abs=0)


def test_long_monotone_path_matches_triangular_lag_sum():
    n, step = 50_000, 173
    t = np.arange(n)
    p = np.exp((t + 1) / n)
    pairs = fsum((n - k) * (1 - k / step) for k in range(1, step))
    expected = (n + 2 * pairs) / n**2
    assert mean_square(t, p, 1.0, step=step, span=n) == pytest.approx(expected, rel=2e-14, abs=0)


@pytest.mark.parametrize(
    "times, prices, prior, step, span",
    [
        ([0], [], 1, 1, 5),
        ([[0]], [[1]], 1, 1, 5),
        ([0.5], [1], 1, 1, 5),
        ([-1], [1], 1, 1, 5),
        ([5], [1], 1, 1, 5),
        ([3, 2], [1, 1], 1, 1, 5),
        ([2, 2], [np.nan, 1], 1, 1, 5),
        ([2], [0], 1, 1, 5),
        ([], [], np.inf, 1, 5),
        ([], [], -1, 1, 5),
        ([], [], 1, 0, 5),
        ([], [], 1, True, 5),
        ([], [], 1, 1, 0),
        ([], [], 1, 1, 5.0),
    ],
)
def test_invalid_inputs(times, prices, prior, step, span):
    with pytest.raises(ValueError):
        mean_square(times, prices, prior, step=step, span=span)
