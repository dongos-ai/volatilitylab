"""Held-out, time-series-aware (block) permutation importance for the ML volatility model.

Procedure (docs/architecture.md §5)
-----------------------------------
1. Evaluation rows ``E`` = walk-forward OOS rows of one segment (default "holdout") with a
   finite target ``y_true``, a finite stored forecast ``pred_ml`` and a ``refit_date``; sorted
   by date, ``n = |E|``.
2. Every row ``t`` in ``E`` is re-predicted by the **same** fitted walk-forward model that
   produced its OOS forecast: ``wf.models[predictions.refit_date[t]]``, fitted only on labels
   observable before ``t``. No model is refitted, and neither a model from a later refit nor the
   full-history (latest-forecast) model is ever used for a row. The un-permuted re-prediction
   gives the reference loss ``baseline_qlike = QLIKE(y, p)`` (and is checked against the stored
   ``pred_ml``). The permuted *feature values* moved into row ``t`` may come from any row of the
   segment, earlier or later; that is inherent to permutation importance and harmless here
   because the models are fixed and the procedure is an audit, not a forecast.
3. For repeat ``r = 1..R`` one block permutation ``pi_r`` of ``0..n-1`` is drawn
   (``block_permutation_indices``: contiguous blocks of ``block_length`` rows, shuffled as
   whole blocks). For a feature (or a whole feature group, permuted *jointly* with the same
   ``pi_r``) the column values of row ``i`` are replaced by those of row ``pi_r[i]``; all other
   columns keep their original values. Values only move *within* the evaluation segment.
4. ``increase_{r} = QLIKE(y, p_permuted_r) - baseline_qlike``. Reported: ``mean_increase``
   (over repeats), ``std_increase`` (ddof=1; NaN when R = 1),
   ``rel_increase_pct = 100 * mean_increase / baseline_qlike`` and ``rank`` (1 = largest mean
   increase). The same ``pi_r`` is shared by every feature and group within a repeat (common
   random numbers), which makes comparisons between features less noisy; a singleton group
   therefore has exactly the importance of its feature.

QLIKE is the variance-scale loss of ``src.evaluation.losses`` (the metric the models are
selected on). Everything is deterministic given ``ImportanceConfig.random_seed``.
Predictions are batched: each walk-forward model is called once per chunk of repeats on a
stacked matrix of all its permuted variants.

See ``IMPORTANCE_CAVEATS`` for the interpretation limits shown to the user.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.evaluation.losses import qlike, qlike_losses

if TYPE_CHECKING:  # pragma: no cover - import only for type checkers
    from src.config import ImportanceConfig
    from src.models.walkforward import WalkForwardResult

logger = logging.getLogger(__name__)

_CAVEAT_BLOCKS = (
    "Block permutation: each feature is shuffled in contiguous blocks of consecutive sessions "
    "inside the evaluation period. This keeps short-range time dependence within a block but "
    "breaks the feature's alignment with the target. It assumes dependence longer than the block "
    "length is weak and that blocks are roughly exchangeable; results vary with the block length "
    "and the random block orders. With few blocks some blocks can stay in their original "
    "position, which dilutes the measured importance."
)
_CAVEAT_CORRELATED = (
    "Correlated features share or split importance: when several features carry similar "
    "information (for example several realised-volatility windows and EWMA volatility), "
    "permuting one leaves the others intact, so each can look unimportant even if together they "
    "matter. Group importance permutes a whole feature group jointly to show this. Permutation "
    "also creates feature combinations that may never occur in real data."
)
_CAVEAT_CAUSAL = (
    "Importance is predictive, not causal: it measures how much the fitted models' out-of-sample "
    "QLIKE worsens when a feature's values are shuffled, i.e. how much these models rely on it in "
    "this period, not whether the feature drives volatility."
)
_CAVEAT_GLOBAL = (
    "Importance is global: it summarises the whole evaluation period and does not explain any "
    "single forecast."
)
_CAVEAT_HOLDOUT_AUDIT = (
    "Computed on the final holdout as an audit of an already-fixed model configuration (the "
    "walk-forward refits inside the holdout follow a preset schedule). It is not used, and must "
    "not be used, to select features or tune the model; doing so would turn the holdout into "
    "development data."
)
_CAVEAT_NOISE = (
    "The spread shown (standard deviation over repeats) reflects only the randomness of the block "
    "orders, not the sampling uncertainty of a finite evaluation period. Small values, especially "
    "those comparable to their spread, may be noise; a negative mean increase means the loss "
    "happened to be lower after shuffling."
)
IMPORTANCE_CAVEATS: tuple[str, ...] = (
    _CAVEAT_BLOCKS, _CAVEAT_CORRELATED, _CAVEAT_CAUSAL, _CAVEAT_GLOBAL, _CAVEAT_HOLDOUT_AUDIT, _CAVEAT_NOISE,
)
"""Caveats for the default (holdout) importance audit, in display order."""
IMPORTANCE_CAVEATS_MARKDOWN: str = "\n".join(f"- {c}" for c in IMPORTANCE_CAVEATS)


def importance_caveats(segment: str = "holdout") -> list[str]:
    """Caveats for an importance run on ``segment``.

    Identical to ``IMPORTANCE_CAVEATS`` for the holdout; for any other segment the audit caveat
    names that segment instead of claiming the result comes from the final holdout.
    """
    if segment == "holdout":
        return list(IMPORTANCE_CAVEATS)
    audit = (
        f"Computed on the {segment} rows, not on the final holdout. It describes already-fitted "
        "walk-forward models and is not used, and must not be used, to select features or tune "
        "the model."
    )
    return [audit if c == _CAVEAT_HOLDOUT_AUDIT else c for c in IMPORTANCE_CAVEATS]

OTHER_GROUP = "other"
MIN_RECOMMENDED_BLOCKS = 5
_MAX_ROWS_PER_PREDICT = 100_000  # caps one stacked predict matrix (~24 MB at 30 features)
_PRED_MISMATCH_RTOL = 1e-6

FEATURE_TABLE_COLUMNS: list[str] = ["feature", "group", "baseline_qlike", "mean_increase",
                                    "std_increase", "rel_increase_pct", "rank"]
GROUP_TABLE_COLUMNS: list[str] = ["group", "n_features", "features", "baseline_qlike", "mean_increase",
                                  "std_increase", "rel_increase_pct", "rank"]


@dataclass
class ImportanceResult:
    """Block permutation importance of one walk-forward run on one evaluation segment."""

    table: pd.DataFrame          # feature, group, baseline_qlike, mean_increase, std_increase, rel_increase_pct, rank
    group_table: pd.DataFrame    # group, n_features, features, + same metric columns (group permuted jointly)
    metric: str                  # "QLIKE"
    segment: str                 # "holdout"
    start: str
    end: str
    n_eval: int
    n_repeats: int
    block_length: int
    n_models: int = 0            # distinct walk-forward models used to re-predict the rows
    warnings: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=lambda: list(IMPORTANCE_CAVEATS))

    def to_dict(self) -> dict:
        """JSON-friendly scalar summary (tables excluded)."""
        return {
            "metric": self.metric, "segment": self.segment, "start": self.start, "end": self.end,
            "n_eval": self.n_eval, "n_repeats": self.n_repeats, "block_length": self.block_length,
            "n_models": self.n_models, "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------------------
# Block permutation
# --------------------------------------------------------------------------------------
def block_permutation_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Row order made of contiguous blocks in random block order.

    The positions ``0..n-1`` are cut into consecutive blocks ``[0, L), [L, 2L), ...`` of length
    ``L = block_length`` (the last block may be shorter); the blocks are shuffled with
    ``rng.permutation`` and concatenated. The result is a permutation of ``range(n)`` (int64).
    With ``L >= n`` there is a single block and the result is the identity.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if block_length < 1:
        raise ValueError(f"block_length must be >= 1, got {block_length}")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    starts = np.arange(0, n, block_length)
    order = rng.permutation(starts.size)
    return np.concatenate([np.arange(s, min(s + block_length, n), dtype=np.int64) for s in starts[order]])


# --------------------------------------------------------------------------------------
# Feature groups
# --------------------------------------------------------------------------------------
def _load_feature_groups() -> dict[str, list[str]] | None:
    """``FEATURE_GROUPS`` from the feature layer, or None if it cannot be imported."""
    try:
        from src.features.engineering import FEATURE_GROUPS  # lazy: optional dependency
    except Exception as exc:  # noqa: BLE001 - any import failure means "no groups available"
        logger.info("importance: FEATURE_GROUPS unavailable (%s); each feature is its own group", exc)
        return None
    return dict(FEATURE_GROUPS)


def assign_groups(feature_names: list[str], groups: dict[str, list[str]] | None) -> dict[str, str]:
    """Map each feature to its group.

    ``groups=None`` (no group definition available): each feature is its own group. Otherwise a
    feature takes the first group listing it; features in no group go to ``"other"``.
    """
    if groups is None:
        return {f: f for f in feature_names}
    mapping: dict[str, str] = {}
    for group, members in groups.items():
        for f in members:
            if f in feature_names and f not in mapping:
                mapping[f] = str(group)
    return {f: mapping.get(f, OTHER_GROUP) for f in feature_names}


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _evaluation_rows(pred: pd.DataFrame, segment: str) -> pd.DataFrame:
    for col in ("y_true", "pred_ml", "refit_date", "segment"):
        if col not in pred.columns:
            raise ValueError(f"block_permutation_importance: predictions frame lacks column {col!r}")
    if not pred.index.is_monotonic_increasing:
        pred = pred.sort_index()
    keep = (
        (pred["segment"].astype(str).to_numpy() == segment)
        & np.isfinite(pred["y_true"].to_numpy(dtype=float))
        & np.isfinite(pred["pred_ml"].to_numpy(dtype=float))
        & pred["refit_date"].notna().to_numpy()
    )
    return pred.loc[keep]


def _model_positions(refit_dates: pd.Series, models: dict) -> tuple[list[Any], list[np.ndarray]]:
    """Fitted model and evaluation-row positions for every distinct refit date."""
    lookup = {pd.Timestamp(k): v for k, v in models.items()}
    codes, uniques = pd.factorize(refit_dates, sort=True)
    fitted: list[Any] = []
    positions: list[np.ndarray] = []
    for code, refit in enumerate(uniques):
        key = pd.Timestamp(refit)
        if key not in lookup or lookup[key] is None:
            raise ValueError(f"block_permutation_importance: no fitted model stored for refit date {_iso(key)}")
        fitted.append(lookup[key])
        positions.append(np.flatnonzero(codes == code))
    return fitted, positions


def _predict(model: Any, block: np.ndarray, columns: list[str]) -> np.ndarray:
    out = np.asarray(model.predict(pd.DataFrame(block, columns=columns)), dtype=float).ravel()
    if out.shape[0] != block.shape[0]:
        raise ValueError(f"model returned {out.shape[0]} predictions for {block.shape[0]} rows")
    return out


def _permuted_predictions(fitted: list[Any], positions: list[np.ndarray], X: np.ndarray,
                          columns: list[str], perms: list[np.ndarray],
                          col_sets: list[np.ndarray]) -> np.ndarray:
    """Array (R, S, n) of predictions with column set ``s`` permuted by ``perms[r]``.

    Each row position is predicted only by the model that owns it; each model sees one stacked
    matrix per chunk of repeats (batching keeps the number of ``predict`` calls small).
    """
    n_rep, n_sets, n = len(perms), len(col_sets), X.shape[0]
    out = np.full((n_rep, n_sets, n), np.nan)
    for model, pos in zip(fitted, positions, strict=True):
        rows_per_repeat = n_sets * pos.size
        chunk = max(1, _MAX_ROWS_PER_PREDICT // max(rows_per_repeat, 1))
        original = X[pos]
        for r0 in range(0, n_rep, chunk):
            r1 = min(r0 + chunk, n_rep)
            blocks = []
            for r in range(r0, r1):
                donor = X[perms[r][pos]]  # values moved into these rows by the permutation
                for cols in col_sets:
                    blk = original.copy()
                    blk[:, cols] = donor[:, cols]
                    blocks.append(blk)
            preds = _predict(model, np.vstack(blocks), columns)
            out[r0:r1, :, pos] = preds.reshape(r1 - r0, n_sets, pos.size)
    return out


def _summarise(increases: np.ndarray, baseline: float) -> pd.DataFrame:
    """mean/std/rel of increases (R, S) and rank (1 = largest mean increase, stable ties)."""
    n_rep = increases.shape[0]
    mean = increases.mean(axis=0)
    std = increases.std(axis=0, ddof=1) if n_rep > 1 else np.full(increases.shape[1], np.nan)
    rel = 100.0 * mean / baseline if baseline > 0 else np.full_like(mean, np.nan)
    frame = pd.DataFrame({"baseline_qlike": baseline, "mean_increase": mean, "std_increase": std,
                          "rel_increase_pct": rel})
    order = frame["mean_increase"].sort_values(ascending=False, kind="stable", na_position="last").index
    frame["rank"] = 0
    frame.loc[order, "rank"] = np.arange(1, len(order) + 1)
    return frame


# --------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------
def block_permutation_importance(wf: "WalkForwardResult", features: pd.DataFrame, cfg: "ImportanceConfig",
                                 segment: str = "holdout",
                                 groups: dict[str, list[str]] | None = None) -> ImportanceResult:
    """Block permutation importance (QLIKE increase) of ``wf``'s ML model on one segment.

    Parameters
    ----------
    wf:
        Walk-forward result: uses ``predictions`` (``y_true, pred_ml, refit_date, segment``),
        ``models`` (refit_date -> fitted model) and ``feature_names`` (model input columns).
    features:
        Modelling feature frame indexed by date containing every ``wf.feature_names`` column
        for every evaluation date (the same frame the walk-forward was run on).
    cfg:
        ``ImportanceConfig`` (``n_repeats``, ``block_length``, ``random_seed``).
    segment:
        Evaluation segment, "holdout" by default (an audit, not a tuning input).
    groups:
        Optional ``group -> features`` mapping; by default ``FEATURE_GROUPS`` from
        ``src.features.engineering`` when importable, otherwise every feature is its own group.
        Features not listed in any group are assigned to ``"other"``.
    """
    n_repeats, block_length = int(cfg.n_repeats), int(cfg.block_length)
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")
    if block_length < 1:
        raise ValueError(f"block_length must be >= 1, got {block_length}")

    rows = _evaluation_rows(wf.predictions, segment)
    n = int(len(rows))
    if n < 2:
        raise ValueError(f"block_permutation_importance: need at least 2 labelled rows in segment "
                         f"{segment!r}, found {n}")
    feature_names = [str(f) for f in wf.feature_names]
    missing_cols = [f for f in feature_names if f not in features.columns]
    if missing_cols:
        raise ValueError(f"block_permutation_importance: feature frame lacks columns {missing_cols}")
    missing_rows = rows.index.difference(features.index)
    if len(missing_rows):
        raise ValueError(f"block_permutation_importance: feature frame lacks {len(missing_rows)} "
                         f"evaluation date(s), first {_iso(missing_rows[0])}")
    X = features.loc[rows.index, feature_names].to_numpy(dtype=float)
    y = rows["y_true"].to_numpy(dtype=float)

    fitted, positions = _model_positions(rows["refit_date"], wf.models)
    warnings: list[str] = []

    # Reference: un-permuted re-prediction by each row's own walk-forward model.
    base_pred = np.full(n, np.nan)
    for model, pos in zip(fitted, positions, strict=True):
        base_pred[pos] = _predict(model, X[pos], feature_names)
    stored = rows["pred_ml"].to_numpy(dtype=float)
    if not np.allclose(base_pred, stored, rtol=_PRED_MISMATCH_RTOL, atol=1e-12):
        worst = float(np.nanmax(np.abs(base_pred - stored) / np.abs(stored)))
        msg = (f"Re-predicted forecasts differ from the stored walk-forward forecasts (max relative "
               f"difference {worst:.2e}); importance is measured relative to the re-predicted values.")
        warnings.append(msg)
        logger.warning("importance: %s", msg)
    baseline = qlike(y, base_pred)

    # Feature sets: every feature alone, then every group jointly.
    group_of = assign_groups(feature_names, _load_feature_groups() if groups is None else groups)
    group_names = list(dict.fromkeys(group_of[f] for f in feature_names))
    members = {g: [f for f in feature_names if group_of[f] == g] for g in group_names}
    col_pos = {f: i for i, f in enumerate(feature_names)}
    col_sets = [np.array([col_pos[f]]) for f in feature_names]
    col_sets += [np.array([col_pos[f] for f in members[g]]) for g in group_names]

    rng = np.random.default_rng(int(cfg.random_seed))
    perms = [block_permutation_indices(n, block_length, rng) for _ in range(n_repeats)]
    perm_pred = _permuted_predictions(fitted, positions, X, feature_names, perms, col_sets)
    if not np.isfinite(perm_pred).all():
        warnings.append("Some permuted re-predictions were not finite; affected losses are NaN.")
    losses = qlike_losses(np.broadcast_to(y, perm_pred.shape), perm_pred).mean(axis=-1)  # (R, S)
    increases = losses - baseline

    n_blocks = -(-n // block_length)
    if n_blocks == 1:
        warnings.append(f"The block length ({block_length}) is at least the number of evaluation rows "
                        f"({n}); the permutation is the identity and every importance is zero by construction.")
    elif n_blocks < MIN_RECOMMENDED_BLOCKS:
        warnings.append(f"Only {n_blocks} blocks of {block_length} sessions in the evaluation period; "
                        "importance estimates are coarse and noisy.")
    if n_repeats == 1:
        warnings.append("Only one permutation repeat: the spread of the importance estimates is unavailable.")

    n_feat = len(feature_names)
    feat = _summarise(increases[:, :n_feat], baseline)
    feat.insert(0, "group", [group_of[f] for f in feature_names])
    feat.insert(0, "feature", feature_names)
    table = feat.sort_values("rank", kind="stable")[FEATURE_TABLE_COLUMNS].reset_index(drop=True)

    grp = _summarise(increases[:, n_feat:], baseline)
    grp.insert(0, "features", [", ".join(members[g]) for g in group_names])
    grp.insert(0, "n_features", [len(members[g]) for g in group_names])
    grp.insert(0, "group", group_names)
    group_table = grp.sort_values("rank", kind="stable")[GROUP_TABLE_COLUMNS].reset_index(drop=True)

    logger.info("importance: segment=%s n=%d models=%d features=%d groups=%d repeats=%d block=%d",
                segment, n, len(fitted), n_feat, len(group_names), n_repeats, block_length)
    return ImportanceResult(
        table=table,
        group_table=group_table,
        metric="QLIKE",
        segment=segment,
        start=_iso(rows.index[0]),
        end=_iso(rows.index[-1]),
        n_eval=n,
        n_repeats=n_repeats,
        block_length=block_length,
        n_models=len(fitted),
        warnings=warnings,
        caveats=importance_caveats(segment),
    )
