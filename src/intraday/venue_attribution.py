"""Signed Shapley changes in matched mean loss from Binance to Bybit."""

from fractions import Fraction
from itertools import permutations
from numbers import Real
from sys import float_info

_CORNERS = {"BBB", "BBY", "BYB", "BYY", "YBB", "YBY", "YYB", "YYY"}
_CHANNELS = ("fit", "features", "target")


def decompose(losses: dict[str, float]) -> dict[str, dict[str, float]]:
    """Average the six switching orders. Negative increments reduce loss."""
    if not isinstance(losses, dict) or losses.keys() != _CORNERS:
        raise ValueError("expected exactly eight B/Y venue corners")
    if any(
        isinstance(v, bool) or not isinstance(v, Real) or not 0 <= v <= float_info.max
        for v in losses.values()
    ):
        raise ValueError("venue losses must be finite nonnegative numbers")

    # Eight values are cheap to keep exact through cancellation and summation.
    loss = {k: Fraction(float(v)) for k, v in losses.items()}
    steps = {name: [] for name in _CHANNELS}
    for order in permutations(range(3)):
        before = "BBB"
        for i in order:
            after = before[:i] + "Y" + before[i + 1 :]
            steps[_CHANNELS[i]].append(loss[after] - loss[before])
            before = after

    # Independent expansion of the first, middle and last edge weights (2,1,1,2).
    # If d_i is the i-only corner minus its opposite, 6 phi_i = 2 change + 3 d_i - sum(d).
    change = loss["YYY"] - loss["BBB"]
    d = {
        "fit": loss["YBB"] - loss["BYY"],
        "features": loss["BYB"] - loss["YBY"],
        "target": loss["BBY"] - loss["YYB"],
    }
    means = {k: sum(values) / 6 for k, values in steps.items()}
    if sum(means.values()) != change or any(
        6 * means[k] != 2 * change + 3 * d[k] - sum(d.values()) for k in d
    ):
        raise ArithmeticError("venue loss attribution failed the corner identity")
    return {
        k: {"mean": float(means[k]), "min": float(min(v)), "max": float(max(v))}
        for k, v in steps.items()
    }
