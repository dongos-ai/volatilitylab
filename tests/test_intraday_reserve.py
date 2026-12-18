"""Synthetic UTC hours. Reconstruct admissible offers from prior QLIKE gaps, one lane at a time."""

from decimal import Decimal as D
from decimal import localcontext
from math import inf, nextafter

import numpy as np
import pytest

from src.intraday.reserve import protect


def _audit(c, t, alert, y, delay=7):
    """Check the largest affordable offer using realised past losses, before scoring this hour."""
    saved = [x.copy() for x in (c, t, alert, y)]
    g = protect(c, t, alert, y, delay=delay)
    assert isinstance(g, np.ndarray) and g.shape == c.shape
    for x, old in zip((c, t, alert, y), saved, strict=True):
        np.testing.assert_array_equal(x, old)
    active = alert & (t > c)
    np.testing.assert_array_equal(g[~active], c[~active])
    assert np.all((c[active] <= g[active]) & (g[active] <= t[active]))

    with localcontext() as ctx:
        ctx.prec = 80
        limit = D(2).ln() / delay
        for lane in range(delay):
            regret = D(0)
            for i in range(lane, len(c), delay):
                if not active[i]:
                    continue
                base, high, got = (D(float(x[i])) for x in (c, t, g))
                # Either the full request was met or even one more float is unaffordable.
                if got < high:
                    larger = D(nextafter(float(got), inf))
                    assert regret + (larger / base).ln() > limit, (i, got, larger)
                # Even an arbitrarily small next outcome cannot break the prefix bound.
                regret += (got / base).ln()
                assert regret <= limit + D("1e-60"), (i, regret - limit)
                if np.isfinite(y[i]):
                    observed = D(float(y[i]))
                    regret += observed / got - observed / base
    return g


def _grid(n):
    return np.ones(n), np.full(n, 4.0), np.ones(n, bool), np.full(n, np.nan)


def test_worst_case_is_tight_and_missing_outcomes_do_not_return_the_debit():
    for level in (np.nan, 1e-30):
        c, t, a, y = _grid(91)
        c, t = c.astype(np.uint32), t.astype(np.int32)
        y.fill(level)
        g = _audit(c, t, a, y)
        np.testing.assert_allclose(g[:7], 2 ** (1 / 7), rtol=1e-14)
        np.testing.assert_allclose(g[7:], 1, rtol=1e-14)
        assert abs(np.log(g).sum() - np.log(2)) < 1e-13


def test_exact_delay_slot_isolation_and_restart():
    c, t, a, y = _grid(36)
    a[10] = False
    before = _audit(c, t, a, y)
    y[10] = 100  # No uplift at 10, hence no credit at 17.
    np.testing.assert_array_equal(protect(c, t, a, y), before)
    y[4] = 100
    after = _audit(c, t, a, y)
    changed = np.flatnonzero(after != before)
    np.testing.assert_array_equal(changed, np.arange(11, len(c), 7))
    assert after[11] == t[11]
    y.fill(np.nan)
    np.testing.assert_array_equal(protect(c, t, a, y), before)


def test_missing_grid_slots_and_partial_spending():
    c, t, a, y = _grid(24)
    c[[1, 7]] = t[[1, 7]] = np.nan
    a[[1, 5, 7]] = False
    t[2:5] = [1.03, 1.0, 0.8]
    y[[0, 1]] = [0.5, 1e8]
    g = _audit(c, t, a, y)
    assert g[2] == t[2]
    np.testing.assert_allclose(g[[8, 10, 11, 12]], 2 ** (1 / 7), rtol=1e-14)
    assert g[9] == pytest.approx(2 ** (1 / 7) / 1.03, rel=1e-14)
    # Missing index 7 must not swallow the matured credit from index 0.
    assert g[14] == pytest.approx(np.exp(0.5 * (1 - 1 / g[0])), rel=1e-14)


@pytest.mark.parametrize("seed, delay", [(0, 7), (1, 8), (7, 7), (8, 8)])
def test_prefix_budget_causality_and_change_of_units(seed, delay):
    rng = np.random.default_rng(seed)
    c = rng.lognormal(-4, 3, 317)
    t = c * rng.uniform(0.8, 1.8, c.size)
    y = c * rng.lognormal(-1, 1.5, c.size)
    c[3::17] = t[3::17] = np.nan
    y[6::13] = np.nan
    a = np.isfinite(c) & (rng.random(c.size) < 0.8)
    g = _audit(c, t, a, y, delay)
    # Variance units may even differ by hour if all three values use the same unit.
    scale = np.exp2(rng.integers(-350, 351, c.size))
    scaled = _audit(c * scale, t * scale, a, y * scale, delay)
    np.testing.assert_allclose(scaled / scale, g, rtol=1e-11, atol=0)
    for end in (1, 6, 7, 8, 9, 33, 314):
        past = y[:end].copy()
        past[max(end - delay, 0) :] = np.nan
        prefix = protect(c[:end], t[:end], a[:end], past, delay=delay)
        np.testing.assert_array_equal(prefix, g[:end])


def test_finite_inputs_can_overflow_a_ratio_or_an_intermediate_exponential():
    c, t, a, y = _grid(12)
    c[:], t[:] = 1e-200, 1e200
    y[:2] = c[:2] * np.array([800, 1000]) / (1 - 2 ** (-1 / 7))
    c[2], y[2] = 1e150, 1e166
    t[2] = nextafter(c[2], inf)
    c[9], t[9] = 1.0, 4.0
    c[4], y[4] = nextafter(0, inf), 1e300
    g = _audit(c, t, a, y)
    assert 1e147 < g[7] < 1e148
    assert g[8] == t[8]
    assert g[2] == t[2] and g[9] == t[9]  # One ULP can earn real credit.
    assert g[4] == c[4]  # No representable uplift fits.
    assert g[10] == pytest.approx(c[10], rel=1e-14, abs=0)


@pytest.mark.parametrize("delay", [7, 8])
def test_next_offer_increases_with_matured_variance_or_current_request(delay):
    c, t, a, y = _grid(delay + 1)
    for field, pos in ((y, 0), (t, delay)):
        offers = []
        for value in (0.1, 1, 1.01, 1.2, 2, 4, 100):
            field[pos] = value
            offers.append(_audit(c, t, a, y, delay)[-1])
        assert offers[0] < offers[-1] and offers == sorted(offers)


def test_malformed_inputs_fail_closed():
    c, t, a, y = _grid(8)
    gap, off = np.full(8, np.nan), np.zeros(8, bool)
    for pos in (0, 1, 3):
        for value in (0, -1, np.inf, -np.inf, 1 + 4j, True, "1.2"):
            args = [c, t, a, y]
            args[pos] = np.full(8, value)
            with pytest.raises((TypeError, ValueError)):
                protect(*args)
    for args in (
        (c[:-1], t, a, y),
        (c, t, a, y[:, None]),
        (c, t, a.astype(int), y),
        (c, gap, off, y),
        (gap, t, off, y),
        (gap, gap, a, y),
    ):
        with pytest.raises((TypeError, ValueError)):
            protect(*args)
    for delay in (0, 6, 9, 7.0, True):
        with pytest.raises((TypeError, ValueError)):
            protect(c, t, a, y, delay=delay)
