"""Limit cumulative additional QLIKE when a warning proposes a higher variance.

The guarantee compares against the original forecast on the entire sequence of
settled issues from inception. It does not bound the absolute loss of either model.
"""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from math import nextafter

import numpy as np


def _charge(upper: Context, baseline: Decimal, issued: Decimal) -> Decimal:
    # Decimal.ln rounds to nearest, regardless of the division rounding mode.
    return upper.next_plus(upper.ln(upper.divide(issued, baseline)))


def _offer(
    baseline: float, proposed: float, balance: Decimal, lower: Context, upper: Context
) -> tuple[float, Decimal]:
    """Never spend more than the available balance, even after conversion to binary64."""
    base = Decimal.from_float(baseline)
    offer = Decimal.from_float(proposed)
    debit = _charge(upper, base, offer)
    if debit <= balance:
        return proposed, lower.subtract(balance, debit)

    # exp, like ln, rounds to nearest. Convert the lower cap to a float, then
    # re-price the actual returned forecast. A tiny balance may fund no change.
    cap = lower.multiply(base, lower.next_minus(lower.exp(balance)))
    candidate = min(proposed, float(cap))
    while candidate > baseline:
        debit = _charge(upper, base, Decimal.from_float(candidate))
        if debit <= balance:
            return candidate, lower.subtract(balance, debit)
        candidate = nextafter(candidate, baseline)
    return baseline, balance


def protect(controls, trailing, alert, actual, *, delay: int = 7) -> np.ndarray:
    """Issue one market's six-hour forecasts on an uncompressed hourly UTC grid.

    The previous outcome first becomes eligible seven hours later (one hour
    of embargo and six hours of measurement). Use delay=8 to wait an extra
    hour. NaN denotes a missing pair of forecasts or a missing outcome.
    """
    if type(delay) is not int or delay not in (7, 8):
        raise ValueError("expected a seven- or eight-hour settlement delay")
    raw = tuple(np.asarray(a) for a in (controls, trailing, actual))
    if any(a.dtype.kind not in "fiu" for a in raw):
        raise ValueError("expected real numeric variance inputs")
    c, t, y = (a.astype(np.float64, copy=False) for a in raw)
    flag = np.asarray(alert)
    if c.ndim != 1 or not (c.shape == t.shape == y.shape == flag.shape) or flag.dtype.kind != "b":
        raise ValueError("expected aligned one-dimensional inputs and boolean warnings")
    if any((np.isinf(a) | (a <= 0)).any() for a in (c, t, y)):
        raise ValueError("variances must be positive finite values or missing")
    if not np.array_equal(np.isnan(c), np.isnan(t)) or (np.isnan(c) & flag).any():
        raise ValueError("forecasts must be missing together without a warning")

    # Fixed local contexts. Round charges up and credits and available balances
    # down. Only the sparse interventions need high-precision arithmetic.
    lower = Context(prec=50, rounding=ROUND_FLOOR)
    upper = Context(prec=50, rounding=ROUND_CEILING)
    initial = lower.divide(lower.next_minus(lower.ln(Decimal(2))), Decimal(delay))
    funds = [initial] * delay
    issued = c.copy()
    requested = flag & (t > c)
    for i in range(len(c)):
        slot = i % delay
        prior = i - delay
        if prior >= 0 and issued[prior] > c[prior] and not np.isnan(y[prior]):
            base, output, observed = (Decimal.from_float(float(a[prior])) for a in (c, issued, y))
            # y/C × (G−C)/G. Use the emitted value, never an unrounded intention.
            fraction = lower.divide(lower.subtract(output, base), output)
            credit = lower.multiply(lower.divide(observed, base), fraction)
            funds[slot] = lower.add(funds[slot], credit)
        if requested[i]:
            issued[i], funds[slot] = _offer(float(c[i]), float(t[i]), funds[slot], lower, upper)
    return issued
