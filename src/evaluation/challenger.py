"""Independent holdout comparison. No model decisions or position sizes consume this result."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.evaluation.losses import qlike_losses
from src.evaluation.paired import block_comparisons
from src.models.gjr import fit_gjr

MAX_RETURNS = 2520
BLOCK = 63
DRAWS = 9999
SEED = 94107


@dataclass
class GjrComparison:
    summary: dict
    rows: pd.DataFrame

    @property
    def reason(self) -> str | None:
        return self.summary["reason"]


def _unavailable(reason: str) -> GjrComparison:
    return GjrComparison({"reason": reason, "n": 0}, pd.DataFrame())


def compare_gjr(
    returns: pd.Series,
    predictions: pd.DataFrame,
    horizon: int,
    max_train_size: int | None,
) -> GjrComparison:
    """Refit GJR on the selected model's clock and score the entire holdout or none of it.

    A refit may precede the holdout. In that case filter through all the
    intervening returns before the first scored forecast. Never estimate
    using returns from the prediction block. The 95% basic interval is
    descriptive and suppressed with fewer than four 63-session blocks.
    """
    p = predictions.loc[predictions.segment == "holdout"]
    dates = returns.index
    if (
        p.empty
        or not p.index.is_monotonic_increasing
        or not p.index.is_unique
        or not dates.is_monotonic_increasing
        or not dates.is_unique
        or not p.refit_date.is_monotonic_increasing
    ):
        return _unavailable("The final test needs a complete chronological forecast history.")
    pos = dates.get_indexer(p.index)
    refits = dates.get_indexer(p.refit_date)
    if (
        (pos < 0).any()
        or (np.diff(pos) != 1).any()
        or (refits < 0).any()
        or (refits > pos).any()
        or not np.array_equal(dates.get_indexer(p.label_date), pos + horizon)
    ):
        return _unavailable("Forecast, refit and outcome dates could not be matched to the return history.")
    actual = p.y_true.to_numpy(dtype=float)
    ml = p.pred_ml.to_numpy(dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(ml).all() or (actual < 0).any() or (ml <= 0).any():
        return _unavailable("Some outcomes or model forecasts are missing from the final test.")

    values = returns.to_numpy(dtype=float)
    limit = MAX_RETURNS if max_train_size is None else min(MAX_RETURNS, max_train_size)
    first = int(pd.isna(values[0]))
    starts = np.maximum(first, refits + 1 - limit)
    counts = refits - starts + 1
    if counts.min() < 63:
        return _unavailable("GJR-GARCH requires at least 63 observed returns at every refit.")
    gjr = np.empty(len(p))
    boundaries = np.r_[0, np.flatnonzero(np.diff(refits)) + 1, len(p)]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        t = refits[left]
        train = values[starts[left] : t + 1]
        updates = values[t + 1 : pos[right - 1] + 1]
        try:
            fit = fit_gjr(train)
            gjr[left:right] = fit.forecast(updates, horizon)[pos[left:right] - t]
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            return _unavailable(
                f"GJR-GARCH could not fit or update the block starting {dates[t].date()}. "
                "The comparison requires every holdout date."
            )
    if not np.isfinite(gjr).all() or (gjr <= 0).any():
        return _unavailable("GJR-GARCH failed to produce a positive finite forecast for every date.")
    model_loss = qlike_losses(actual, ml)
    gjr_loss = qlike_losses(actual, gjr)
    difference = gjr_loss - model_loss
    delta = float(difference.mean())
    base = float(gjr_loss.mean())
    test = block_comparisons(difference[:, None], BLOCK, DRAWS, SEED)[0] if len(p) >= 4 * BLOCK else None
    summary = {
        "reason": None,
        "n": len(p),
        "refits": len(boundaries) - 1,
        "min_returns": int(counts.min()),
        "max_returns": int(counts.max()),
        "start": p.index[0].date().isoformat(),
        "end": p.index[-1].date().isoformat(),
        "ml_qlike": float(model_loss.mean()),
        "gjr_qlike": base,
        "delta": delta,
        "improvement_pct": 100 * delta / base if base > 0 else None,
        "lo": test["lo"] if test else None,
        "hi": test["hi"] if test else None,
        "block": BLOCK,
        "draws": DRAWS if test else 0,
        "seed": SEED,
    }
    rows = pd.DataFrame(
        {
            "date": p.index,
            "horizon": horizon,
            "label_date": pd.DatetimeIndex(p.label_date),
            "train_start": dates[starts],
            "refit_date": dates[refits],
            "n_returns": counts,
            "y_true": actual,
            "pred_ml": ml,
            "pred_gjr": gjr,
            "qlike_ml": model_loss,
            "qlike_gjr": gjr_loss,
            "difference": difference,
        }
    )
    return GjrComparison(summary, rows)
