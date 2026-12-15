"""Paired loss inference with synchronized circular date blocks and Holm adjustment."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def circular_means(values: np.ndarray, block: int, draws: int, seed: int) -> np.ndarray:
    """Bootstrap the row mean of each column with identical sampled dates.

    Each row must be one chronological observation, e.g. a vector of
    cross-sectional mean loss differences. Draw ceil(n / block) independent
    starting dates per replicate, wrap at n and truncate the final block.
    Prefix sums avoid materialising a draws x dates x columns tensor.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all() or not 1 <= block <= len(x) or draws < 2:
        raise ValueError("need finite observations, 1 <= block <= dates and at least two draws")
    n, columns = x.shape
    whole, tail = divmod(n, block)
    rng = np.random.default_rng(seed)
    prefix = np.empty((n + block, columns))
    prefix[0] = 0
    np.cumsum(np.concatenate((x, x[: block - 1])), axis=0, out=prefix[1:])
    sums = prefix[block:] - prefix[:-block]
    out = np.empty((draws, columns))
    for offset in range(0, draws, 128):
        batch = out[offset : offset + 128]
        starts = rng.integers(n, size=(len(batch), whole + bool(tail)))
        # Gather one column at a time. The contiguous reduction both saves
        # memory and makes each draw invariant to the other columns present.
        for j in range(columns):
            batch[:, j] = sums[:, j][starts[:, :whole]].sum(axis=1)
        if tail:
            final = starts[:, -1]
            batch += prefix[final + tail] - prefix[final]
    return out / n


def block_comparisons(differences: np.ndarray, block: int, draws: int, seed: int) -> list[dict]:
    """Pointwise 95% basic intervals and centred, two-sided plus-one p-values.

    Inputs are ordered as comparator loss minus candidate loss. Positive
    differences favour the candidate. A zero differential is a tie.
    """
    samples = circular_means(differences, block, draws, seed)
    means = np.mean(differences, axis=0)
    errors = samples - means
    lo, hi = np.quantile(errors, [0.025, 0.975], axis=0)
    se = np.std(samples, axis=0, ddof=1)
    counts = np.sum(np.abs(errors) >= np.abs(means), axis=0)
    return [
        {
            "block": block,
            "delta": float(mean),
            "lo": float(mean - hi[i]),
            "hi": float(mean - lo[i]),
            "se": float(se[i]),
            "p": float((counts[i] + 1) / (draws + 1)),
        }
        for i, mean in enumerate(means)
    ]


def holm(pvalues: ArrayLike) -> np.ndarray:
    """Step-down family-wise adjustment in input order, including ties."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("expected a nonempty vector of p-values in [0, 1]")
    order = np.argsort(p, kind="stable")
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out
