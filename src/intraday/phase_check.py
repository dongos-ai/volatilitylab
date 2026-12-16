"""Independent phase-mean check from the triangular kernel on trade returns."""

import numpy as np


def mean_square(times: np.ndarray, prices: np.ndarray, prior: float, *, step: int, span: int) -> float:
    """Mean realized variance over continuous offsets of a grid with fixed endpoints.

    Two log jumps d_i, d_j share an interval with probability
    K_ij = max(1 - |t_i - t_j| / step, 0). Thus the mean is d.T @ K @ d.
    Each K_ij is the overlap of [t_i-step, t_i) and [t_j-step, t_j), divided
    by step. Sum the active jumps *before* squaring to avoid cancellation.
    They telescope to log P(x+step) - log P(x) with the prior and last price
    extended outside [0, span). Boundary ties have zero measure.
    """
    for length in (step, span):
        if (
            isinstance(length, bool)
            or not isinstance(length, (int, np.integer))
            or not 0 < int(length) <= np.iinfo(np.int64).max
        ):
            raise ValueError("step and span must be positive int64 durations")
    clock = np.asarray(times)
    price = np.asarray(prices)
    if clock.ndim != 1 or clock.shape != price.shape or (clock.size and clock.dtype.kind not in "iu"):
        raise ValueError("expected matching vectors of integer clocks and prices")
    clock = clock.astype(np.int64, copy=False)
    if np.any(clock < 0) or np.any(clock >= int(span)) or np.any(clock[1:] < clock[:-1]):
        raise ValueError("trade clocks must be nondecreasing in [0, span)")
    if price.dtype.kind not in "iuf" or np.ndim(prior) or np.asarray(prior).dtype.kind not in "iuf":
        raise ValueError("expected real prices and a scalar prior")
    price = price.astype(np.float64, copy=False)
    if not (np.isfinite(prior) and prior > 0 and np.all(np.isfinite(price) & (price > 0))):
        raise ValueError("prices and prior must be positive and finite")
    if not clock.size:
        return 0.0

    # Keep the final exchange print at each microsecond.
    last = np.r_[clock[1:] != clock[:-1], True]
    levels = np.r_[float(prior), price[last]]
    t = clock[last]
    shifted = t - int(step)
    edges = np.sort(np.r_[shifted, t])
    # Values just after each edge apply to its entire open interval.
    old = levels[np.searchsorted(t, edges[:-1], side="right")]
    new = levels[np.searchsorted(shifted, edges[:-1], side="right")]

    # Preserve tiny relative moves while avoiding overflow on extreme ratios.
    jump = np.log(new) - np.log(old)
    close = np.abs(new - old) < np.minimum(new, old)
    jump[close] = np.log1p((new[close] - old[close]) / old[close])
    return float(np.sum(np.diff(edges) * jump**2) / int(step))
