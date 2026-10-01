"""Out-of-sample forecast evaluation: losses, relative improvements, Diebold-Mariano tests,
per-fold / per-year breakdowns and the evaluation summary shown in the app.

Inputs
------
All functions take the walk-forward predictions frame (``WalkForwardResult.predictions``,
docs/architecture.md §4): index = forecast date ``t`` (features through the close of ``t``),
columns ``y_true`` (realised forward vol over sessions ``t+1..t+h``), ``pred_ml``,
``pred_hist``, ``pred_ewma`` (annualised decimal vol forecasts made at the close of ``t``),
``segment`` ("dev" | "gap" | "holdout" | "unlabeled"), ``fold`` ("D1".."Dk" | "H" | "") and
the interval columns ``lower``/``upper``.

Identical evaluation timestamps
-------------------------------
Every table compares models on exactly the same timestamps: a row enters a computation only
if ``y_true`` **and all three** predictions are finite (``common_mask``). A NaN in one model's
forecast therefore removes that row for every model.

Losses (see ``src.evaluation.losses``; re-exported here)
--------------------------------------------------------
* MAE  = mean |y - p|,  RMSE = sqrt(mean (y - p)^2)       (decimal vol units)
* QLIKE (variance scale, Patton 2011) = mean[ y^2/p^2 - ln(y^2/p^2) - 1 ]; 0 for a perfect
  forecast, asymmetric (under-prediction of variance costs more than over-prediction).

Relative improvement = ``100 * (baseline_loss - model_loss) / baseline_loss``: positive means
the ML model has the lower (better) loss.

Honesty conventions
-------------------
* The *development* rows were used to select hyper-parameters, so dev-period metrics of the
  selected model are optimistic. The *holdout* rows are the primary out-of-sample test.
* Verdicts need both a direction and an (approximate) Diebold-Mariano p-value below
  ``SIGNIFICANCE_LEVEL``; otherwise the verdict is "no clear difference". The test accounts
  for overlapping targets (see ``diebold_mariano``) but is approximate and has limited power
  at the 20-session horizon, so verdicts are evidence rather than proof. Raw losses,
  improvements and p-values always stay visible so a negative result is never hidden.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats

from src.evaluation.coverage import IntervalDiagnostics, interval_diagnostics
from src.evaluation.losses import mae, qlike, qlike_losses, rmse

if TYPE_CHECKING:  # pragma: no cover - import only for type checkers
    from src.models.walkforward import WalkForwardResult

logger = logging.getLogger(__name__)

__all__ = [
    "BASELINES",
    "DM_APPROXIMATION_NOTE",
    "DM_MIN_OBS",
    "EvaluationSummary",
    "MODEL_COLUMNS",
    "SIGNIFICANCE_LEVEL",
    "common_mask",
    "comparison_table",
    "diebold_mariano",
    "evaluate_forecasts",
    "loss_table",
    "mae",
    "per_fold_table",
    "per_year_table",
    "qlike",
    "qlike_losses",
    "relative_improvement",
    "rmse",
    "verdict",
]

MODEL_COLUMNS: dict[str, str] = {"ml": "pred_ml", "hist": "pred_hist", "ewma": "pred_ewma"}
BASELINES: tuple[str, ...] = ("hist", "ewma")
SIGNIFICANCE_LEVEL: float = 0.05
DM_MIN_OBS: int = 30
DEFAULT_NOMINAL_COVERAGE: float = 0.80  # ModelConfig.interval_coverage default; used only as a fallback
_ZERO_VARIANCE_RTOL: float = 1e-20  # lrv / mean(d^2) below this is "zero up to rounding" in diebold_mariano

_LOSS_FUNCS = {"MAE": mae, "RMSE": rmse, "QLIKE": qlike}
LOSS_TABLE_COLUMNS: list[str] = ["MAE", "RMSE", "QLIKE", "n", "start", "end"]
COMPARISON_COLUMNS: list[str] = [
    "mae_improvement_pct", "rmse_improvement_pct", "qlike_improvement_pct",
    "dm_stat_qlike", "dm_pvalue_qlike", "n", "verdict", "ml_qlike", "baseline_qlike",
]
PER_FOLD_COLUMNS: list[str] = (
    ["segment", "start", "end", "n"]
    + [f"{metric}_{model}" for metric in ("qlike", "mae", "rmse") for model in MODEL_COLUMNS]
    + [f"ml_vs_{base}_pct" for base in BASELINES]
)
PER_YEAR_COLUMNS: list[str] = (
    ["segment", "start", "end", "n"]
    + [f"qlike_{model}" for model in MODEL_COLUMNS]
    + ["best_baseline", "ml_vs_best_baseline_pct"]
)

DEV_OPTIMISM_NOTE = (
    "Development-period (dev) results are optimistic: the model's hyper-parameters were selected "
    "by their QLIKE on these rows, so although each dev forecast is itself out-of-sample, the "
    "selected configuration's dev score is biased in its favour. Judge the model on the holdout."
)
DEV_NO_TUNING_NOTE = (
    "No hyper-parameter search was run in this run (the default parameters were used), so the "
    "development rows were not used for model selection here. The holdout is still the "
    "designated final test; read dev results as supporting evidence only."
)
DM_APPROXIMATION_NOTE = (
    "Diebold-Mariano p-values use the original Diebold-Mariano long-run variance (equal weights "
    "on horizon-1 autocovariances, the dependence created by overlapping multi-session targets), "
    "the Harvey-Leybourne-Newbold small-sample correction, and Student-t critical values with "
    "one degree of freedom per non-overlapping target window (n/h - 1). In simulations of "
    "overlapping, volatility-clustered forecast errors with no true difference this test "
    "rejected at close to its nominal 5% rate (about 4-6%), but it remains an approximation: "
    "a 'better' or 'worse' verdict is evidence, not proof. 'No clear difference' means the data "
    "cannot distinguish the models, not that they are equally good."
)


# --------------------------------------------------------------------------------------
# Scalar statistics
# --------------------------------------------------------------------------------------
def relative_improvement(model_loss: float, baseline_loss: float) -> float:
    """``100 * (baseline_loss - model_loss) / |baseline_loss|``; positive = model better.

    Returns NaN when either loss is not finite or the baseline loss is zero (undefined ratio).
    For the non-negative losses used here (MAE, RMSE, QLIKE) ``|baseline_loss| == baseline_loss``.
    """
    m, b = float(model_loss), float(baseline_loss)
    if not (np.isfinite(m) and np.isfinite(b)) or b == 0.0:
        return float("nan")
    return 100.0 * (b - m) / abs(b)


def newey_west_variance(d: np.ndarray, lag: int) -> float:
    """Bartlett-kernel (Newey-West) long-run variance of the series ``d``.

    ``gamma_k = (1/n) * sum_{t=k}^{n-1} (d_t - dbar)(d_{t-k} - dbar)`` and
    ``LRV = gamma_0 + 2 * sum_{k=1}^{lag} (1 - k/(lag+1)) * gamma_k``.
    The Bartlett weights guarantee ``LRV >= 0``. Used as the fallback in
    :func:`diebold_mariano` when the rectangular estimate is not positive.
    """
    x = np.asarray(d, dtype=float)
    n = x.size
    e = x - x.mean()
    lrv = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - k / (lag + 1.0)
        lrv += 2.0 * weight * float(e[k:] @ e[:-k]) / n
    return lrv


def rectangular_variance(d: np.ndarray, lag: int) -> float:
    """Truncated (rectangular-kernel) long-run variance, the original Diebold-Mariano choice.

    ``LRV = gamma_0 + 2 * sum_{k=1}^{lag} gamma_k`` with the same ``gamma_k`` as
    :func:`newey_west_variance`. It is unbiased (up to demeaning) for an MA(lag) differential
    but can be negative in small samples.
    """
    x = np.asarray(d, dtype=float)
    n = x.size
    e = x - x.mean()
    lrv = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        lrv += 2.0 * float(e[k:] @ e[:-k]) / n
    return lrv


def diebold_mariano(loss_model: ArrayLike, loss_base: ArrayLike, horizon: int) -> tuple[float, float]:
    """Diebold-Mariano test of equal expected loss for overlapping h-session forecasts.

    ``d_t = loss_model_t - loss_base_t`` (chronological order). Under H0: E[d_t] = 0.

    * ``DM = dbar / sqrt(LRV / n)`` where LRV is the rectangular-kernel long-run variance of
      ``d`` with ``lag = h - 1`` (Diebold & Mariano, 1995), falling back to the Bartlett
      (Newey-West) estimate with the same lag if the rectangular estimate is not positive.
    * Harvey, Leybourne & Newbold (1997): ``DM* = DM * sqrt((n + 1 - 2h + h(h-1)/n) / n)``.
    * Two-sided p-value from Student t with ``max(floor(n/h) - 1, 1)`` degrees of freedom, i.e.
      one per non-overlapping target window (``n - 1`` when ``h = 1``).

    A **negative** statistic means the model's mean loss is lower than the baseline's.

    Why this construction: the targets are h-session forward realised volatilities, so targets
    of rows ``t`` and ``t+k`` share ``h-k`` daily returns for ``k < h`` and the loss
    differentials are serially correlated up to lag ``h-1`` even for an optimal forecast. An
    i.i.d. variance, or Bartlett weights ``1 - k/h`` that down-weight exactly those
    autocovariances, understate the uncertainty of ``dbar``: in a Monte Carlo with
    MA(h-1) overlapping-sum differentials, Student-t heavy tails and volatility clustering, and
    no true difference, Bartlett(h-1) + HLN + t(n-1) rejected 11-13% of the time at the nominal
    5% level, while this construction rejected 4.3-5.3% (h = 5 and 20, n = 250-1000; see
    tests/test_metrics.py). The degrees-of-freedom choice reflects that ``n`` overlapping
    h-session outcomes contain only about ``n/h`` independent ones. The test remains
    approximate (dependence beyond ``h-1`` lags is not modelled) and has modest power at h = 20.

    Pairs where either loss is not finite are dropped. Returns ``(nan, nan)`` when fewer than
    ``DM_MIN_OBS`` (30) pairs remain, when the long-run variance is not positive (identical
    losses, or a constant differential whose variance is zero up to floating-point rounding) or
    when the HLN factor is not defined (horizon too long for ``n``).
    """
    a = np.asarray(loss_model, dtype=float).ravel()
    b = np.asarray(loss_base, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"loss arrays must have the same length: {a.shape} vs {b.shape}")
    h = max(int(horizon), 1)
    keep = np.isfinite(a) & np.isfinite(b)
    if not keep.all():
        logger.debug("diebold_mariano: dropping %d non-finite loss pairs", int((~keep).sum()))
    d = a[keep] - b[keep]
    n = d.size
    nan = (float("nan"), float("nan"))
    if n < DM_MIN_OBS:
        return nan
    scale = float(np.mean(d * d))
    if scale == 0.0:
        return nan  # identical losses: no difference to test
    lrv = rectangular_variance(d, lag=h - 1)
    if not np.isfinite(lrv) or lrv <= _ZERO_VARIANCE_RTOL * scale:
        lrv = newey_west_variance(d, lag=h - 1)
    # Treat a variance that is zero up to floating-point rounding (a constant differential gives
    # lrv / mean(d^2) of order 1e-30) as zero rather than returning an astronomically large
    # statistic. The threshold is far below any genuine dispersion (coefficient of variation
    # 1e-10), so a real but very stable differential is still tested.
    if not np.isfinite(lrv) or lrv <= _ZERO_VARIANCE_RTOL * scale:
        return nan
    dm = float(np.mean(d)) / np.sqrt(lrv / n)
    hln_arg = (n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n
    if hln_arg <= 0.0:
        return nan
    stat = dm * np.sqrt(hln_arg)
    df = n - 1 if h == 1 else max(n // h - 1, 1)
    pvalue = float(2.0 * stats.t.sf(abs(stat), df=df))
    return float(stat), pvalue


def verdict(improvement_pct: float, pvalue: float, alpha: float = SIGNIFICANCE_LEVEL) -> str:
    """"better" / "worse" only when the direction is clear AND the DM p-value < ``alpha``."""
    if not (np.isfinite(improvement_pct) and np.isfinite(pvalue)) or pvalue >= alpha:
        return "no clear difference"
    if improvement_pct > 0:
        return "better"
    if improvement_pct < 0:
        return "worse"
    return "no clear difference"


# --------------------------------------------------------------------------------------
# Row selection helpers
# --------------------------------------------------------------------------------------
def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _require(pred: pd.DataFrame, columns: list[str], where: str) -> None:
    missing = [c for c in columns if c not in pred.columns]
    if missing:
        raise ValueError(f"{where}: predictions frame lacks column(s) {missing}")


def _bool_mask(mask: pd.Series | np.ndarray | None, index: pd.Index) -> np.ndarray:
    """Boolean array aligned to ``index``; a Series is aligned by label, NaN/missing -> False."""
    if mask is None:
        return np.ones(len(index), dtype=bool)
    if isinstance(mask, pd.Series):
        aligned = mask if mask.index.equals(index) else mask.reindex(index)
        return aligned.astype("boolean").fillna(False).to_numpy(dtype=bool)
    arr = np.asarray(mask)
    if arr.shape != (len(index),):
        raise ValueError(f"mask has shape {arr.shape}, expected ({len(index)},)")
    if arr.dtype == bool:
        return arr
    return pd.Series(arr, index=index).astype("boolean").fillna(False).to_numpy(dtype=bool)


def _sorted(pred: pd.DataFrame, mask: pd.Series | np.ndarray | None) -> tuple[pd.DataFrame, np.ndarray]:
    """Chronologically sorted frame and the matching boolean mask."""
    m = _bool_mask(mask, pred.index)
    if pred.index.is_monotonic_increasing:
        return pred, m
    order = np.argsort(pred.index.to_numpy(), kind="stable")
    return pred.iloc[order], m[order]


def common_mask(pred: pd.DataFrame, mask: pd.Series | np.ndarray | None = None) -> np.ndarray:
    """Rows where ``y_true`` and every model prediction are finite (and ``mask`` is True).

    Positional boolean array in the order of ``pred`` rows.
    """
    _require(pred, ["y_true", *MODEL_COLUMNS.values()], "common_mask")
    ok = _bool_mask(mask, pred.index).copy()
    for col in ["y_true", *MODEL_COLUMNS.values()]:
        ok &= np.isfinite(pred[col].to_numpy(dtype=float))
    return ok


def _losses_on(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """{model: {MAE, RMSE, QLIKE}} on rows already restricted to the common timestamps."""
    y = rows["y_true"].to_numpy(dtype=float)
    out: dict[str, dict[str, float]] = {}
    for model, col in MODEL_COLUMNS.items():
        p = rows[col].to_numpy(dtype=float)
        out[model] = {name: (fn(y, p) if y.size else float("nan")) for name, fn in _LOSS_FUNCS.items()}
    return out


def _span(rows: pd.DataFrame) -> tuple[str | None, str | None]:
    if rows.empty:
        return None, None
    return _iso(rows.index[0]), _iso(rows.index[-1])


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------
def loss_table(pred: pd.DataFrame, mask: pd.Series | np.ndarray | None = None) -> pd.DataFrame:
    """MAE, RMSE and QLIKE for ml/hist/ewma on identical timestamps.

    Rows ``["ml", "hist", "ewma"]`` (index name "model"); columns ``MAE, RMSE, QLIKE, n, start,
    end`` with ``start``/``end`` ISO dates of the first/last evaluated row. Only rows where
    ``y_true`` and all three predictions are finite (and ``mask`` is True) are used, so ``n``,
    ``start`` and ``end`` are identical for every model. Losses are NaN when ``n == 0``.
    """
    rows_all, m = _sorted(pred, mask)
    rows = rows_all.loc[common_mask(rows_all, m)]
    losses = _losses_on(rows)
    start, end = _span(rows)
    records = {
        model: {**losses[model], "n": int(len(rows)), "start": start, "end": end}
        for model in MODEL_COLUMNS
    }
    table = pd.DataFrame.from_dict(records, orient="index")[LOSS_TABLE_COLUMNS]
    table.index.name = "model"
    return table


def comparison_table(pred: pd.DataFrame, horizon: int, mask: pd.Series | np.ndarray | None = None) -> pd.DataFrame:
    """ML versus each baseline on identical timestamps.

    Rows ``"ml vs hist"``, ``"ml vs ewma"``; columns ``mae_improvement_pct``,
    ``rmse_improvement_pct``, ``qlike_improvement_pct`` (``relative_improvement``: positive = ML
    better), ``dm_stat_qlike`` / ``dm_pvalue_qlike`` (``diebold_mariano`` on per-row QLIKE with
    lag ``horizon - 1``; negative statistic = ML lower loss), ``n``, ``verdict`` and the raw
    ``ml_qlike`` / ``baseline_qlike`` values.

    verdict = "better" if qlike_improvement_pct > 0 and p < 0.05; "worse" if < 0 and p < 0.05;
    otherwise "no clear difference" (including when the DM test is unavailable).
    """
    rows_all, m = _sorted(pred, mask)
    rows = rows_all.loc[common_mask(rows_all, m)]
    losses = _losses_on(rows)
    y = rows["y_true"].to_numpy(dtype=float)
    ml_q = qlike_losses(y, rows[MODEL_COLUMNS["ml"]].to_numpy(dtype=float))
    records: dict[str, dict[str, Any]] = {}
    for base in BASELINES:
        base_q = qlike_losses(y, rows[MODEL_COLUMNS[base]].to_numpy(dtype=float))
        stat, pvalue = diebold_mariano(ml_q, base_q, horizon)
        q_impr = relative_improvement(losses["ml"]["QLIKE"], losses[base]["QLIKE"])
        records[f"ml vs {base}"] = {
            "mae_improvement_pct": relative_improvement(losses["ml"]["MAE"], losses[base]["MAE"]),
            "rmse_improvement_pct": relative_improvement(losses["ml"]["RMSE"], losses[base]["RMSE"]),
            "qlike_improvement_pct": q_impr,
            "dm_stat_qlike": stat,
            "dm_pvalue_qlike": pvalue,
            "n": int(len(rows)),
            "verdict": verdict(q_impr, pvalue),
            "ml_qlike": losses["ml"]["QLIKE"],
            "baseline_qlike": losses[base]["QLIKE"],
        }
    table = pd.DataFrame.from_dict(records, orient="index")[COMPARISON_COLUMNS]
    table.index.name = "comparison"
    return table


def _breakdown_row(rows: pd.DataFrame) -> dict[str, Any]:
    """Shared per-group statistics for per_fold_table / per_year_table (rows already common)."""
    losses = _losses_on(rows)
    start, end = _span(rows)
    rec: dict[str, Any] = {"start": start, "end": end, "n": int(len(rows))}
    for metric in ("QLIKE", "MAE", "RMSE"):
        for model in MODEL_COLUMNS:
            rec[f"{metric.lower()}_{model}"] = losses[model][metric]
    return rec


def _segment_label(segments: pd.Series) -> str:
    """The single segment of these rows, or "mixed" when they span several."""
    values = sorted(set(segments.fillna("").astype(str)))
    return values[0] if len(values) == 1 else "mixed"


def _fold_order(labels: list[str]) -> list[str]:
    def key(label: str) -> tuple[int, int, str]:
        if label.startswith("D") and label[1:].isdigit():
            return (0, int(label[1:]), label)
        if label == "H":
            return (1, 0, label)
        return (2, 0, label)

    return sorted(labels, key=key)


def per_fold_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Losses per validation fold, D1..Dk (chronological) then the holdout fold H.

    Index "fold"; columns ``segment, start, end, n``, ``{qlike,mae,rmse}_{ml,hist,ewma}`` and
    ``ml_vs_hist_pct`` / ``ml_vs_ewma_pct`` (QLIKE ``relative_improvement`` of the ML model
    versus each baseline; positive = ML better). Within each fold only rows where ``y_true`` and
    all predictions are finite are used. Rows with an empty fold label (gap, unlabeled) are
    excluded. Folds with no evaluable rows are kept with ``n = 0`` and NaN losses.
    """
    _require(pred, ["fold"], "per_fold_table")
    rows_all, _ = _sorted(pred, None)
    ok = common_mask(rows_all)
    folds = rows_all["fold"].fillna("").astype(str).to_numpy()
    labels = _fold_order([f for f in pd.unique(folds) if f and f.lower() != "nan"])
    records: dict[str, dict[str, Any]] = {}
    for label in labels:
        in_fold = folds == label
        rows = rows_all.loc[in_fold & ok]
        rec = _breakdown_row(rows)
        seg_source = rows_all.loc[in_fold, "segment"] if "segment" in rows_all.columns else pd.Series(dtype=str)
        rec["segment"] = _segment_label(seg_source) if len(seg_source) else ""
        for base in BASELINES:
            rec[f"ml_vs_{base}_pct"] = relative_improvement(rec["qlike_ml"], rec[f"qlike_{base}"])
        records[label] = rec
    if not records:
        return pd.DataFrame(columns=PER_FOLD_COLUMNS, index=pd.Index([], name="fold"))
    table = pd.DataFrame.from_dict(records, orient="index")[PER_FOLD_COLUMNS]
    table.index.name = "fold"
    return table


def per_year_table(pred: pd.DataFrame) -> pd.DataFrame:
    """QLIKE per calendar year of the forecast date, over labelled dev + holdout rows.

    Gap and unlabeled rows are excluded; within each year only rows where ``y_true`` and all
    predictions are finite are used. Index "year" (int); columns ``segment`` ("dev", "holdout"
    or "mixed" when the year straddles the holdout start), ``start, end, n``,
    ``qlike_{ml,hist,ewma}``, ``best_baseline`` (baseline with the lower QLIKE that year) and
    ``ml_vs_best_baseline_pct`` = ``relative_improvement(qlike_ml, min(qlike_hist, qlike_ewma))``.

    Note: choosing the better baseline *ex post* per year is a deliberately demanding
    comparison; small years (few rows) are noisy.
    """
    _require(pred, ["segment"], "per_year_table")
    rows_all, _ = _sorted(pred, None)
    seg = rows_all["segment"].astype(str).to_numpy()
    keep = common_mask(rows_all) & np.isin(seg, ["dev", "holdout"])
    rows = rows_all.loc[keep]
    if rows.empty:
        return pd.DataFrame(columns=PER_YEAR_COLUMNS, index=pd.Index([], name="year", dtype=int))
    years = pd.DatetimeIndex(rows.index).year.to_numpy()
    records: dict[int, dict[str, Any]] = {}
    for year in np.unique(years):
        sub = rows.loc[years == year]
        rec = _breakdown_row(sub)
        rec["segment"] = _segment_label(sub["segment"])
        best = min(BASELINES, key=lambda b: rec[f"qlike_{b}"])
        rec["best_baseline"] = best
        rec["ml_vs_best_baseline_pct"] = relative_improvement(rec["qlike_ml"], rec[f"qlike_{best}"])
        records[int(year)] = rec
    table = pd.DataFrame.from_dict(records, orient="index")[PER_YEAR_COLUMNS]
    table.index.name = "year"
    return table


# --------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------
@dataclass
class EvaluationSummary:
    """Everything the Forecasts view and the report need about one horizon's OOS evaluation.

    ``dev_*`` tables are optimistic (dev rows were used for model selection); see ``notes``.
    ``headline`` keys: horizon, model_name, beats_hist, beats_ewma (holdout QLIKE point
    estimates, ML strictly lower), verdict_vs_hist/ewma (DM-based), holdout_qlike_{ml,hist,ewma},
    holdout_qlike_improvement_vs_{hist,ewma}_pct, dm_stat_vs_*/dm_pvalue_vs_*, n_holdout,
    holdout_start, holdout_end, n_dev, dev_start, dev_end, dev_note, significance_level,
    holdout_coverage, nominal_coverage, summary (plain-language sentence).
    """

    horizon: int
    dev_losses: pd.DataFrame
    holdout_losses: pd.DataFrame
    dev_comparison: pd.DataFrame
    holdout_comparison: pd.DataFrame
    per_fold: pd.DataFrame
    per_year: pd.DataFrame
    dev_intervals: IntervalDiagnostics
    holdout_intervals: IntervalDiagnostics
    headline: dict
    notes: list[str] = field(default_factory=list)


def _segment_mask(pred: pd.DataFrame, segment: str) -> np.ndarray:
    return pred["segment"].astype(str).to_numpy() == segment


def _nominal_from(wf: Any, nominal: float | None) -> float:
    if nominal is not None:
        return float(nominal)
    latest = getattr(wf, "latest", None)
    cov = getattr(latest, "coverage", None)
    if cov is not None and np.isfinite(cov) and 0.0 < float(cov) < 1.0:
        return float(cov)
    logger.warning("evaluate_forecasts: nominal coverage unavailable on the walk-forward result; "
                   "falling back to %.2f", DEFAULT_NOMINAL_COVERAGE)
    return DEFAULT_NOMINAL_COVERAGE


def _fmt_pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{abs(x):.1f}%"


def _comparison_sentence(name: str, improvement: float, pvalue: float, verdict_text: str, n: int) -> str:
    """E.g. "3.2% lower (better) than the EWMA baseline (approximate Diebold-Mariano p = 0.120;
    verdict: no clear difference)"."""
    if not np.isfinite(improvement):
        return f"not comparable with the {name} baseline"
    if improvement > 0:
        rel = f"{_fmt_pct(improvement)} lower (better) than"
    elif improvement < 0:
        rel = f"{_fmt_pct(improvement)} higher (worse) than"
    else:
        rel = "equal to"
    if np.isfinite(pvalue):
        dp = 3  # near the 0.05 threshold show enough decimals to reveal its side (0.0497, not 0.050)
        while dp < 6 and round(pvalue, dp) == 0.05 and pvalue != 0.05:
            dp += 1
        p_text = f"p = {pvalue:.{dp}f}"
    elif n < DM_MIN_OBS:
        p_text = f"p unavailable with fewer than {DM_MIN_OBS} forecasts"
    else:
        p_text = "p unavailable"
    return f"{rel} the {name} baseline (approximate Diebold-Mariano {p_text}; verdict: {verdict_text})"


def _headline(wf: Any, holdout_losses: pd.DataFrame, holdout_cmp: pd.DataFrame,
              dev_losses: pd.DataFrame, holdout_int: IntervalDiagnostics, dev_note: str) -> dict:
    q = {m: float(holdout_losses.loc[m, "QLIKE"]) for m in MODEL_COLUMNS}
    n_holdout = int(holdout_losses.loc["ml", "n"])
    head: dict[str, Any] = {
        "horizon": int(wf.horizon),
        "model_name": getattr(wf, "model_name", None),
        "significance_level": SIGNIFICANCE_LEVEL,
        "n_holdout": n_holdout,
        "holdout_start": holdout_losses.loc["ml", "start"],
        "holdout_end": holdout_losses.loc["ml", "end"],
        "n_dev": int(dev_losses.loc["ml", "n"]),
        "dev_start": dev_losses.loc["ml", "start"],
        "dev_end": dev_losses.loc["ml", "end"],
        "dev_note": dev_note,
        "holdout_coverage": holdout_int.realized_coverage,
        "nominal_coverage": holdout_int.nominal,
    }
    for m in MODEL_COLUMNS:
        head[f"holdout_qlike_{m}"] = q[m]
    for base in BASELINES:
        row = holdout_cmp.loc[f"ml vs {base}"]
        head[f"beats_{base}"] = bool(np.isfinite(q["ml"]) and np.isfinite(q[base]) and q["ml"] < q[base])
        head[f"holdout_qlike_improvement_vs_{base}_pct"] = float(row["qlike_improvement_pct"])
        head[f"dm_stat_vs_{base}"] = float(row["dm_stat_qlike"])
        head[f"dm_pvalue_vs_{base}"] = float(row["dm_pvalue_qlike"])
        head[f"verdict_vs_{base}"] = str(row["verdict"])

    if n_holdout == 0:
        head["summary"] = (
            "No holdout rows have both an observed target and all three forecasts (ML, historical "
            "volatility, EWMA), so no out-of-sample comparison can be made."
        )
    else:
        parts = [
            _comparison_sentence("historical-volatility", head["holdout_qlike_improvement_vs_hist_pct"],
                                 head["dm_pvalue_vs_hist"], head["verdict_vs_hist"], n_holdout),
            _comparison_sentence("EWMA", head["holdout_qlike_improvement_vs_ewma_pct"],
                                 head["dm_pvalue_vs_ewma"], head["verdict_vs_ewma"], n_holdout),
        ]
        head["summary"] = (
            f"On the holdout ({n_holdout} forecasts, {head['holdout_start']} to {head['holdout_end']}, "
            f"{int(wf.horizon)}-session horizon), the ML model's mean QLIKE was {parts[0]}, and "
            f"{parts[1]}. Overlapping targets make these observations far from independent (about "
            f"{max(n_holdout // int(wf.horizon), 1)} non-overlapping {int(wf.horizon)}-session windows), "
            "which the test accounts for only approximately, so verdicts are evidence rather than proof."
        )
    return head


def evaluate_forecasts(wf: "WalkForwardResult", nominal: float | None = None) -> EvaluationSummary:
    """Full OOS evaluation of one walk-forward run (one horizon).

    dev / holdout tables use the rows whose ``segment`` is "dev" / "holdout" (gap and unlabeled
    rows are never scored). ``nominal`` interval coverage defaults to ``wf.latest.coverage``.
    ``headline["beats_*"]`` compares holdout QLIKE point estimates only; the DM-based
    ``verdict_vs_*`` states whether the difference is statistically clear (approximate test).
    """
    pred = wf.predictions
    _require(pred, ["y_true", "segment", "fold", *MODEL_COLUMNS.values()], "evaluate_forecasts")
    if not pred.index.is_monotonic_increasing:
        pred = pred.sort_index()
    horizon = int(wf.horizon)
    dev_mask = _segment_mask(pred, "dev")
    hold_mask = _segment_mask(pred, "holdout")
    cov_nominal = _nominal_from(wf, nominal)

    tuning = getattr(wf, "tuning", None)
    tuned = tuning is not None and len(tuning) > 1
    dev_note = DEV_OPTIMISM_NOTE if tuned else DEV_NO_TUNING_NOTE

    dev_losses = loss_table(pred, dev_mask)
    holdout_losses = loss_table(pred, hold_mask)
    dev_cmp = comparison_table(pred, horizon, dev_mask)
    holdout_cmp = comparison_table(pred, horizon, hold_mask)
    dev_int = interval_diagnostics(pred, cov_nominal, segment="dev")
    holdout_int = interval_diagnostics(pred, cov_nominal, segment="holdout")

    notes = [
        dev_note,
        "All models are scored on identical timestamps (rows where the target and every forecast exist).",
        DM_APPROXIMATION_NOTE,
    ]
    headline = _headline(wf, holdout_losses, holdout_cmp, dev_losses, holdout_int, dev_note)
    logger.info("evaluate_forecasts: h=%d n_dev=%d n_holdout=%d", horizon, headline["n_dev"], headline["n_holdout"])
    return EvaluationSummary(
        horizon=horizon,
        dev_losses=dev_losses,
        holdout_losses=holdout_losses,
        dev_comparison=dev_cmp,
        holdout_comparison=holdout_cmp,
        per_fold=per_fold_table(pred),
        per_year=per_year_table(pred),
        dev_intervals=dev_int,
        holdout_intervals=holdout_int,
        headline=headline,
        notes=notes,
    )
