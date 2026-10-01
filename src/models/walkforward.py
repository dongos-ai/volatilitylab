"""Purged walk-forward forecasting with calibrated intervals (docs/architecture.md §0, §4).

Protocol for one horizon ``h`` on a modelling frame of ``N`` rows (positions ``0..N-1``)
------------------------------------------------------------------------------------------
1. **Calibration size.** ``cfg.calibration_size`` rows if the history allows it; otherwise
   the largest size ``>= cfg.min_calibration_size`` that still leaves the required number
   of labelled out-of-sample rows (a warning is issued); otherwise
   :class:`InsufficientHistoryError`. The same size is used for every refit.
2. **Segments.** The first refit is ``T0 = min_train + C + 2h - 2`` (see
   ``src.models.splits``). Out-of-sample rows ``T0..N-1`` are labelled ``dev`` / ``gap`` /
   ``holdout`` / ``unlabeled`` by :func:`assign_segments`.
3. **Tuning (optional, dev rows only).** Every candidate in ``PARAM_GRIDS[cfg.model]`` is
   run through a walk-forward with the coarser ``cfg.tuning_refit_every`` schedule whose
   predictions stop at the last dev row. All labels used (training rows and the scored dev
   rows) are observable before the holdout begins; the ``gap`` rows guarantee it. The
   candidate with the lowest mean dev QLIKE is selected (ties -> earliest candidate). With
   ``cfg.tune=False`` or a single candidate, the first grid entry is used and ``tuning`` is
   ``None``. Dev metrics of the selected configuration are therefore optimistic.
4. **Walk-forward.** Refits at ``T0, T0 + refit_every, ...``. Each window fits a
   *calibration (companion) model* on its purged training rows (before the calibration
   segment), predicts the calibration rows and calibrates ``(q_lo, q_hi)`` from the log
   residuals (``src.models.intervals``). The *point model* then predicts rows
   ``T .. min(T + refit_every, N) - 1`` and the interval ``point * exp(q)`` is attached.
   With ``cfg.point_model_training == "all_observable"`` (default) the point model is a second
   fit of the same specification on every row whose label is observable at ``T``
   (``p <= T - h``), so it is not handicapped by the calibration hold-back; the companion
   model's errors -- from an older fit -- act as a (typically conservative) proxy for the point
   model's errors, and realised out-of-sample coverage is always reported as the check. With
   ``"before_calibration"`` the point model is the companion model (strict split layout).
5. **Latest forecast.** The same construction at ``T = N - 1``; stored in
   ``WalkForwardResult.latest`` and never appended to the historical predictions.

Every refit window is independent given the schedule, so fits run in parallel with joblib.
The default backend is ``loky`` (processes; at most 8 workers, one per physical core, which
exit after 60 s idle): scikit-learn's histogram gradient boosting is largely GIL-bound on data
this small, so threads give little speed-up (measured). The job count can be overridden with
the environment variable ``AQRT_N_JOBS`` (``1`` = serial, in-process, one thread per fit;
``-1`` = all CPUs; ``0`` or non-integers are ignored) and the backend with
``AQRT_PARALLEL_BACKEND`` (``loky`` | ``threading``). Results are bit-identical for any job count or backend:
each fit is a pure function of its rows, its parameters and ``cfg.random_seed``, and results
are assembled in schedule order.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from joblib import cpu_count as joblib_cpu_count
from threadpoolctl import threadpool_limits

from src.config import ModelConfig
from src.data.errors import InsufficientHistoryError
from src.evaluation.losses import qlike_losses
from src.models.intervals import apply_interval, calibrate_log_residual_interval, log_residuals
from src.models.ml import PARAM_GRIDS, VolatilityModel, feature_columns_for, make_model
from src.models.splits import (
    RefitWindow,
    assert_no_overlap,
    assign_segments,
    first_refit_position,
    holdout_size,
    insufficient_history_message,
    make_refit_window,
    make_walkforward_schedule,
    minimum_rows_required,
)

logger = logging.getLogger(__name__)

MIN_DEV_ROWS_PER_FOLD: int = 21          # ~one month of dev rows per fold, the tuning minimum
DEFAULT_MAX_JOBS: int = 8               # each loky worker holds ~170 MB (numpy/pandas/sklearn)
LOKY_IDLE_TIMEOUT_S: int = 60           # idle workers exit after this (joblib default: 300 s)
N_JOBS_ENV: str = "AQRT_N_JOBS"
BACKEND_ENV: str = "AQRT_PARALLEL_BACKEND"
PREDICTION_COLUMNS: list[str] = ["y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper",
                                 "refit_date", "label_date", "segment", "fold", "in_interval"]
REFIT_COLUMNS: list[str] = ["refit_date", "train_start", "train_end", "n_train",
                            "cal_model_train_start", "cal_model_train_end", "n_cal_model_train",
                            "cal_start", "cal_end", "n_cal", "q_lo", "q_hi", "predict_start", "predict_end"]


# ---------------------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------------------
@dataclass
class LatestForecast:
    """Forecast made at the close of the last session from a fit at ``T = N - 1``."""

    date: pd.Timestamp
    horizon: int
    model_name: str
    point: float
    lower: float
    upper: float
    coverage: float
    hist_vol: float
    ewma_vol: float
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    train_end_label_date: pd.Timestamp
    cal_start: pd.Timestamp
    cal_end: pd.Timestamp
    n_train: int
    n_cal: int
    q_lo: float
    q_hi: float
    warnings: list[str]
    recent_error_ratio: float | None = None   # recent OOS mean |ln(y/pred)| / calibration mean |e|
    point_model_training: str = "all_observable"
    cal_model_train_end: pd.Timestamp | None = None   # last training row of the companion model


@dataclass
class WalkForwardResult:
    horizon: int
    model_name: str
    params: dict
    feature_names: list[str]
    predictions: pd.DataFrame
    refits: pd.DataFrame
    tuning: pd.DataFrame | None
    models: dict[pd.Timestamp, VolatilityModel]
    latest: LatestForecast
    oos_start: pd.Timestamp
    holdout_start: pd.Timestamp
    dev_end: pd.Timestamp | None
    warnings: list[str]
    latest_model: VolatilityModel | None = None
    calibration_size: int = 0
    timings: dict[str, float] = field(default_factory=dict)
    point_model_training: str = "all_observable"


# ---------------------------------------------------------------------------------------
# History requirements
# ---------------------------------------------------------------------------------------
def required_evaluation_rows(horizon: int, cfg: ModelConfig) -> int:
    """Smallest number ``n`` of labelled OOS rows giving a holdout, a gap and enough dev rows.

    Needs ``n - max(ceil(holdout_fraction*n), min_holdout_size) - horizon >=
    n_dev_folds * MIN_DEV_ROWS_PER_FOLD`` (the left side is non-decreasing in ``n``).
    """
    min_dev = max(int(cfg.n_dev_folds), 1) * MIN_DEV_ROWS_PER_FOLD
    n = int(cfg.min_holdout_size) + horizon + min_dev
    while n - holdout_size(n, cfg.holdout_fraction, cfg.min_holdout_size) - horizon < min_dev:
        n += 1
    return n


def minimum_history_rows(horizon: int, cfg: ModelConfig) -> int:
    """Absolute minimum modelling rows (with the minimum calibration size) for :func:`run_walkforward`."""
    return minimum_rows_required(horizon, cfg.min_train_size, cfg.min_calibration_size,
                                 required_evaluation_rows(horizon, cfg))


def plan_calibration_size(n_rows: int, horizon: int, cfg: ModelConfig) -> tuple[int, list[str]]:
    """Calibration size used by every refit, plus warnings if it had to be shortened.

    Raises :class:`InsufficientHistoryError` (rows available vs needed, with the components
    and remedies) if even ``cfg.min_calibration_size`` does not fit.
    """
    min_eval = required_evaluation_rows(horizon, cfg)
    full_need = minimum_rows_required(horizon, cfg.min_train_size, cfg.calibration_size, min_eval)
    if n_rows >= full_need:
        return int(cfg.calibration_size), []
    cal = int(cfg.calibration_size) - (full_need - n_rows)
    if cal < cfg.min_calibration_size:
        min_dev = max(int(cfg.n_dev_folds), 1) * MIN_DEV_ROWS_PER_FOLD
        raise InsufficientHistoryError(
            insufficient_history_message(n_rows, horizon, cfg.min_train_size, cfg.min_calibration_size, min_eval)
            + f" The {min_eval} evaluation rows are the smallest count giving a holdout of at least "
              f"{cfg.min_holdout_size} rows ({cfg.holdout_fraction:.0%} of the evaluation rows if larger), "
              f"a {horizon}-row gap and at least {min_dev} development rows for model selection.")
    msg = (f"Calibration history is short at the {horizon}-session horizon: intervals are "
           f"calibrated on {cal} rows instead of the configured {cfg.calibration_size} "
           f"(minimum {cfg.min_calibration_size}). Interval quantiles are therefore noisier; "
           "more price history would allow the full calibration window.")
    return cal, [msg]


# ---------------------------------------------------------------------------------------
# Parallel execution
# ---------------------------------------------------------------------------------------
@dataclass
class _FitOutput:
    model: VolatilityModel | None
    pred_cal: np.ndarray
    pred_predict: np.ndarray


def _fit_predict(model_name: str, params: dict, seed: int, X_train: pd.DataFrame, y_train: pd.Series,
                 X_cal: pd.DataFrame, X_pred: pd.DataFrame, keep_model: bool,
                 inner_threads: int | None) -> _FitOutput:
    """Fit one model on training rows and predict calibration + prediction rows (pure)."""
    def run() -> _FitOutput:
        model = make_model(model_name, params, random_seed=seed)
        model.fit(X_train, y_train)
        pred_cal = model.predict(X_cal) if len(X_cal) else np.empty(0)
        pred_pred = model.predict(X_pred) if len(X_pred) else np.empty(0)
        return _FitOutput(model if keep_model else None, np.asarray(pred_cal, dtype=float),
                          np.asarray(pred_pred, dtype=float))

    if inner_threads is None:
        return run()
    with threadpool_limits(limits=inner_threads):
        return run()


@dataclass(frozen=True)
class _ExecPlan:
    n_jobs: int
    backend: str   # "serial" | "loky" | "threading"


def resolve_execution(n_tasks: int) -> _ExecPlan:
    """Job count / backend from ``AQRT_N_JOBS`` / ``AQRT_PARALLEL_BACKEND``.

    Default: one loky worker per *physical* core (capped at ``DEFAULT_MAX_JOBS``). Measured on
    a 16-logical / 8-physical-core machine (2,268 rows x 30 features, h=20, gbm_qlike with
    tuning, 120 fits): serial 4.4 s, 16 threads 5.8 s, 8 loky workers 2.8 s cold / 1.2 s warm,
    16 loky workers 3.1 s cold / 0.7 s warm. Capping at 8 keeps memory modest (~170 MB per
    worker, released ``LOKY_IDLE_TIMEOUT_S`` seconds after the last use) at similar speed.
    """
    cpu = os.cpu_count() or 1
    n_jobs = min(max(1, int(joblib_cpu_count(only_physical_cores=True))), DEFAULT_MAX_JOBS)
    raw = os.environ.get(N_JOBS_ENV, "").strip()
    if raw:
        try:
            requested = int(raw)
        except ValueError:
            requested = 0
        if requested == 0:   # joblib semantics: 0 is not a valid job count
            logger.warning("ignoring invalid %s=%r (expected a non-zero integer)", N_JOBS_ENV, raw)
        else:
            n_jobs = requested if requested > 0 else max(1, cpu + 1 + requested)
    n_jobs = max(1, min(n_jobs, max(n_tasks, 1)))
    backend = os.environ.get(BACKEND_ENV, "loky").strip().lower() or "loky"
    if backend not in {"loky", "threading"}:
        logger.warning("ignoring invalid %s=%r; using loky", BACKEND_ENV, backend)
        backend = "loky"
    return _ExecPlan(n_jobs=n_jobs, backend="serial" if n_jobs == 1 else backend)


def _run_fits(calls: Sequence[tuple], plan: _ExecPlan,
              on_done: Callable[[int], None] | None = None) -> list[_FitOutput]:
    """Run ``_fit_predict(*call)`` for every call, in order, honouring the execution plan.

    Serial execution runs each fit with ONE OpenMP/BLAS thread: on a few thousand rows the
    thread start-up of histogram boosting costs more than it saves (measured: 3.6 s vs 5.1 s
    for gbm_qlike with tuning, 2,300 rows x 30 features, h=20), and it keeps
    ``AQRT_N_JOBS=1`` a genuinely single-core mode for constrained deployments. Results do
    not depend on the thread count (scikit-learn's histogram boosting builds each histogram
    sequentially per feature and partitions samples stably), which the tests check.
    """
    outputs: list[_FitOutput] = []
    reported = 0

    def consume(iterator: Any) -> None:
        nonlocal reported
        for out in iterator:
            outputs.append(out)
            if on_done is not None and len(outputs) > reported:   # monotonic even after a fallback
                reported = len(outputs)
                on_done(reported)

    def run_serial() -> None:
        with threadpool_limits(limits=1):
            consume(_fit_predict(*c, None) for c in calls)

    if plan.backend == "serial":
        run_serial()
        return outputs
    inner = max(1, (os.cpu_count() or 1) // plan.n_jobs)
    backend_cfg = (parallel_config(backend="loky", idle_worker_timeout=LOKY_IDLE_TIMEOUT_S)
                   if plan.backend == "loky" else parallel_config(backend="threading"))
    try:
        with backend_cfg, threadpool_limits(limits=inner if plan.backend == "threading" else None):
            consume(Parallel(n_jobs=plan.n_jobs, return_as="generator")(
                delayed(_fit_predict)(*c, inner) for c in calls))
    except (BrokenProcessPool, OSError, EOFError, ImportError) as exc:   # worker start-up / IPC failures only
        logger.warning("parallel backend %s failed (%s); falling back to serial execution",
                       plan.backend, exc)
        outputs.clear()
        run_serial()
    return outputs


# ---------------------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------------------
def run_walkforward(features: pd.DataFrame, target: pd.Series, baselines: pd.DataFrame, horizon: int,
                    cfg: ModelConfig, progress: Callable[[float, str], None] | None = None) -> WalkForwardResult:
    """Purged walk-forward forecasts, calibrated intervals and the latest forecast (module doc).

    ``features``: modelling frame (all ML features, rows from the modelling start onward).
    ``target``: ``forward_realized_vol`` aligned to ``features.index`` (NaN for the last
    ``horizon`` rows). ``baselines``: ``baseline_forecasts`` on the full return history
    (columns ``hist``, ``ewma``), aligned to ``features.index``.
    """
    t_start = time.perf_counter()
    horizon = _check_horizon(horizon)
    dates, y_arr, base, input_warnings = _validate_inputs(features, target, baselines, horizon)
    n_rows = len(dates)
    cols = feature_columns_for(cfg.model, [str(c) for c in features.columns])
    X = features.loc[:, cols]
    notify = _progress(progress)

    cal_size, warnings = plan_calibration_size(n_rows, horizon, cfg)
    warnings = input_warnings + warnings
    t0 = first_refit_position(horizon, cfg.min_train_size, cal_size)
    segments = assign_segments(n_rows, t0, horizon, cfg.holdout_fraction, cfg.min_holdout_size, cfg.n_dev_folds)
    dev_pos = segments.index[segments["segment"] == "dev"].to_numpy()
    hold_pos = segments.index[segments["segment"] == "holdout"].to_numpy()
    if hold_pos.size == 0:  # pragma: no cover - guaranteed by plan_calibration_size
        raise InsufficientHistoryError(insufficient_history_message(
            n_rows, horizon, cfg.min_train_size, cal_size, required_evaluation_rows(horizon, cfg)))

    # ---- tuning on dev rows only -------------------------------------------------------
    grid = PARAM_GRIDS[cfg.model]
    tuning: pd.DataFrame | None = None
    params = dict(grid[0])
    t_tune = time.perf_counter()
    n_tuning_fits = 0
    if cfg.tune and len(grid) > 1 and dev_pos.size:
        tuning, params, n_tuning_fits, tune_warnings = _tune(
            X, y_arr, n_rows, horizon, cfg, cal_size, dev_pos, grid, notify)
        warnings += tune_warnings
    tuning_s = time.perf_counter() - t_tune

    # ---- full walk-forward -------------------------------------------------------------
    t_wf = time.perf_counter()
    windows = make_walkforward_schedule(n_rows, horizon, cfg.min_train_size, cal_size, cfg.refit_every,
                                        max_train_size=cfg.max_train_size)
    latest_window = make_refit_window(n_rows - 1, horizon, cal_size, max_train_size=cfg.max_train_size,
                                      predict_until=n_rows)
    assert_no_overlap(latest_window, horizon)
    all_windows = windows + [latest_window]
    separate_point = cfg.point_model_training == "all_observable"
    empty = X.iloc[0:0]
    calls, used, fits = [], [], []
    for w in all_windows:
        train_use, cal_use = _labelled(w.train_idx, y_arr), _labelled(w.cal_idx, y_arr)
        point_use = _labelled(w.point_train_idx, y_arr) if separate_point else train_use
        if train_use.size == 0 or point_use.size == 0:
            raise InsufficientHistoryError(
                f"No labelled training rows for the refit at {dates[w.refit_pos].date()} (h={horizon}).")
        used.append(_WindowRows(point_use, train_use, cal_use))
        if separate_point:
            # companion (calibration) model: predicts the calibration rows only
            calls.append((cfg.model, params, cfg.random_seed, X.iloc[train_use], _series(y_arr, dates, train_use),
                          X.iloc[cal_use], empty, False))
            # point model: every observable label, predicts the forecast rows
            calls.append((cfg.model, params, cfg.random_seed, X.iloc[point_use], _series(y_arr, dates, point_use),
                          empty, X.iloc[w.predict_idx], True))
            fits.append((len(calls) - 2, len(calls) - 1))
        else:
            calls.append((cfg.model, params, cfg.random_seed, X.iloc[train_use], _series(y_arr, dates, train_use),
                          X.iloc[cal_use], X.iloc[w.predict_idx], True))
            fits.append((len(calls) - 1, len(calls) - 1))
    plan = resolve_execution(len(calls))
    base_frac = 0.4 if tuning is not None else 0.0
    raw_outputs = _run_fits(calls, plan, on_done=lambda k: notify(
        base_frac + (1 - base_frac) * k / len(calls), f"h={horizon}: walk-forward fit {k}/{len(calls)}"))
    # (calibration output, point output) per window
    outputs = [(raw_outputs[ci], raw_outputs[pi]) for ci, pi in fits]
    wf_s = time.perf_counter() - t_wf

    # ---- assemble ----------------------------------------------------------------------
    predictions, refits, models, cal_short = _assemble(
        windows, used[:-1], outputs[:-1], y_arr, dates, base, segments, horizon, cfg)
    if cal_short:
        warnings.append(f"{cal_short} refit(s) had fewer than {cfg.min_calibration_size} calibration rows "
                        "with observable labels; their intervals are less reliable.")
    latest = _latest_forecast(latest_window, used[-1], outputs[-1], y_arr, dates, base, predictions,
                              horizon, cfg, cal_size)
    total_s = time.perf_counter() - t_start
    timings = {"tuning_s": tuning_s, "walkforward_s": wf_s, "total_s": total_s,
               "n_tuning_fits": float(n_tuning_fits), "n_walkforward_fits": float(len(calls)),
               "n_jobs": float(plan.n_jobs)}
    logger.info("walk-forward h=%d model=%s: %d refits + latest, %d tuning fits, backend=%s n_jobs=%d, %.2fs",
                horizon, cfg.model, len(windows), n_tuning_fits, plan.backend, plan.n_jobs, total_s)
    notify(1.0, f"h={horizon}: walk-forward complete")
    dev_end = dates[int(dev_pos.max())] if dev_pos.size else None
    return WalkForwardResult(
        horizon=horizon, model_name=cfg.model, params=params, feature_names=cols,
        predictions=predictions, refits=refits, tuning=tuning, models=models, latest=latest,
        oos_start=dates[t0], holdout_start=dates[int(hold_pos.min())], dev_end=dev_end,
        warnings=warnings, latest_model=outputs[-1][1].model, calibration_size=cal_size, timings=timings,
        point_model_training=cfg.point_model_training,
    )


@dataclass(frozen=True)
class _WindowRows:
    """Labelled rows actually used by one refit window."""

    point: np.ndarray       # point-model training rows
    cal_train: np.ndarray   # companion (calibration) model training rows
    cal: np.ndarray         # calibration rows


# ---------------------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------------------
def _tune(X: pd.DataFrame, y_arr: np.ndarray, n_rows: int, horizon: int, cfg: ModelConfig, cal_size: int,
          dev_pos: np.ndarray, grid: list[dict], notify: Callable[[float, str], None]
          ) -> tuple[pd.DataFrame, dict, int, list[str]]:
    """Mean dev QLIKE per candidate with the ``tuning_refit_every`` schedule (dev labels only)."""
    dev_end = int(dev_pos.max())
    dates = X.index
    windows = make_walkforward_schedule(n_rows, horizon, cfg.min_train_size, cal_size, cfg.tuning_refit_every,
                                        max_train_size=cfg.max_train_size, end_pos=dev_end + 1)
    empty = X.iloc[0:0]
    calls, meta = [], []
    separate_point = cfg.point_model_training == "all_observable"
    for ci, cand in enumerate(grid):
        for w in windows:
            # tune exactly the model that is deployed: the point model's training rows
            train_use = _labelled(w.point_train_idx if separate_point else w.train_idx, y_arr)
            if train_use.size == 0:
                continue
            calls.append((cfg.model, cand, cfg.random_seed, X.iloc[train_use], _series(y_arr, dates, train_use),
                          empty, X.iloc[w.predict_idx], False))
            meta.append((ci, w.predict_idx))
    plan = resolve_execution(len(calls))
    outputs = _run_fits(calls, plan, on_done=lambda k: notify(
        0.4 * k / len(calls), f"h={horizon}: tuning fit {k}/{len(calls)}"))
    preds = np.full((len(grid), n_rows), np.nan)
    for (ci, idx), out in zip(meta, outputs):
        preds[ci, idx] = out.pred_predict
    y_dev = y_arr[dev_pos]
    rows, scores = [], []
    for ci, cand in enumerate(grid):
        p_dev = preds[ci, dev_pos]
        ok = np.isfinite(y_dev) & np.isfinite(p_dev)
        score = float(np.mean(qlike_losses(y_dev[ok], p_dev[ok]))) if ok.any() else float("nan")
        scores.append(score)
        rows.append({"candidate": ci, "params": json.dumps(cand, sort_keys=True), "dev_qlike": score,
                     "dev_n": int(ok.sum())})
    finite = [i for i, s in enumerate(scores) if math.isfinite(s)]
    warnings: list[str] = []
    if finite:
        best = min(finite, key=lambda i: (scores[i], i))
    else:
        best = 0
        warnings.append("Tuning produced no finite dev QLIKE; the default parameters were used.")
    table = pd.DataFrame(rows)
    table["selected"] = table["candidate"] == best
    logger.info("tuning h=%d %s: dev QLIKE %s -> candidate %d", horizon, cfg.model,
                [round(s, 5) for s in scores], best)
    return table, dict(grid[best]), len(calls), warnings


def _assemble(windows: list[RefitWindow], used: list[_WindowRows],
              outputs: list[tuple[_FitOutput, _FitOutput]],
              y_arr: np.ndarray, dates: pd.DatetimeIndex, base: pd.DataFrame, segments: pd.DataFrame,
              horizon: int, cfg: ModelConfig
              ) -> tuple[pd.DataFrame, pd.DataFrame, dict[pd.Timestamp, VolatilityModel], int]:
    """Stitch window outputs into the predictions / refits tables (schedule order).

    ``outputs`` holds ``(calibration_output, point_output)`` per window (the same object twice
    under the strict ``before_calibration`` layout).
    """
    n_rows = len(dates)
    t0 = int(segments.index.min())
    pred = np.full(n_rows, np.nan)
    lower = np.full(n_rows, np.nan)
    upper = np.full(n_rows, np.nan)
    refit_of = np.full(n_rows, -1, dtype=np.int64)
    refit_rows, models, cal_short = [], {}, 0
    for w, rows, (cal_out, point_out) in zip(windows, used, outputs):
        q_lo, q_hi = calibrate_log_residual_interval(y_arr[rows.cal], cal_out.pred_cal, cfg.interval_coverage)
        n_cal = int(log_residuals(y_arr[rows.cal], cal_out.pred_cal).size)
        cal_short += int(n_cal < cfg.min_calibration_size)
        lo, hi = apply_interval(point_out.pred_predict, q_lo, q_hi)
        pred[w.predict_idx], lower[w.predict_idx], upper[w.predict_idx] = point_out.pred_predict, lo, hi
        refit_of[w.predict_idx] = w.refit_pos
        refit_date = dates[w.refit_pos]
        models[refit_date] = point_out.model
        refit_rows.append({
            "refit_date": refit_date,
            "train_start": dates[rows.point[0]], "train_end": dates[rows.point[-1]], "n_train": int(rows.point.size),
            "cal_model_train_start": dates[rows.cal_train[0]], "cal_model_train_end": dates[rows.cal_train[-1]],
            "n_cal_model_train": int(rows.cal_train.size),
            "cal_start": dates[w.cal_idx[0]], "cal_end": dates[w.cal_idx[-1]],
            "n_cal": n_cal, "q_lo": q_lo, "q_hi": q_hi,
            "predict_start": dates[w.predict_idx[0]], "predict_end": dates[w.predict_idx[-1]],
        })
    pos = np.arange(t0, n_rows)
    last_labelled = n_rows - 1 - horizon
    y_true = np.where(pos <= last_labelled, y_arr[pos], np.nan)
    label_pos = pos + horizon          # label of row p is observable at the close of p + h
    label_date = pd.DatetimeIndex(dates.values[np.minimum(label_pos, n_rows - 1)])
    label_date = label_date.where(label_pos <= n_rows - 1)       # NaT for the last h rows
    finite = np.isfinite(y_true) & np.isfinite(lower[pos]) & np.isfinite(pred[pos])
    in_interval = np.full(pos.size, np.nan)
    in_interval[finite] = ((lower[pos][finite] <= y_true[finite]) & (y_true[finite] <= upper[pos][finite])).astype(float)
    if np.any(refit_of[pos] < 0):  # pragma: no cover - the schedule tiles [t0, N)
        raise AssertionError("prediction blocks do not tile the out-of-sample rows")
    predictions = pd.DataFrame({
        "y_true": y_true,
        "pred_ml": pred[pos],
        "pred_hist": base["hist"].to_numpy(dtype=float)[pos],
        "pred_ewma": base["ewma"].to_numpy(dtype=float)[pos],
        "lower": lower[pos],
        "upper": upper[pos],
        "refit_date": dates.values[refit_of[pos]],
        "label_date": label_date,
        "segment": segments["segment"].to_numpy(),
        "fold": segments["fold"].to_numpy(),
        "in_interval": in_interval,
    }, index=dates[pos])
    predictions.index.name = dates.name or "date"
    refits = pd.DataFrame(refit_rows, columns=REFIT_COLUMNS)
    return predictions, refits, models, cal_short


def _latest_forecast(window: RefitWindow, rows: _WindowRows, out: tuple[_FitOutput, _FitOutput],
                     y_arr: np.ndarray, dates: pd.DatetimeIndex, base: pd.DataFrame, predictions: pd.DataFrame,
                     horizon: int, cfg: ModelConfig, cal_size: int) -> LatestForecast:
    """Forecast at ``T = N - 1`` with its own calibration and the latest-forecast warnings."""
    cal_out, point_out = out
    train_use, cal_use = rows.point, rows.cal
    n_rows = len(dates)
    q_lo, q_hi = calibrate_log_residual_interval(y_arr[cal_use], cal_out.pred_cal, cfg.interval_coverage)
    resid = log_residuals(y_arr[cal_use], cal_out.pred_cal)
    point = float(point_out.pred_predict[-1])
    lo, hi = apply_interval(np.array([point]), q_lo, q_hi)
    warnings: list[str] = []
    if cal_size < cfg.calibration_size:
        warnings.append(f"Interval calibrated on {cal_size} rows (configured {cfg.calibration_size}); "
                        "treat the interval width with extra caution.")
    if resid.size < cfg.min_calibration_size:
        warnings.append(f"Only {resid.size} calibration rows have observable labels "
                        f"(minimum {cfg.min_calibration_size}).")
    ratio = _recent_error_ratio(predictions, resid, cfg.recent_error_window)
    if ratio is not None and ratio > cfg.recent_error_ratio_warning:
        # consecutive h-session targets overlap, so the window holds only ~window/h independent
        # outcomes; on stationary simulated data the ratio ranged 0.4-1.7 at h=20 (measured)
        n_indep = max(1, cfg.recent_error_window // horizon)
        warnings.append(
            f"Recent forecast errors are materially worse than in the calibration period: the mean "
            f"absolute log error over the last {cfg.recent_error_window} labelled out-of-sample rows is "
            f"{ratio:.2f}x the calibration-period level (warning threshold "
            f"{cfg.recent_error_ratio_warning:.2f}x). The interval may under-cover. Those rows contain "
            f"only about {n_indep} non-overlapping {horizon}-session outcomes, so this check is a noisy "
            "early-warning signal, not a test.")
    if not (lo[0] <= point <= hi[0]):
        warnings.append("The point forecast lies outside its calibrated interval: the calibration model was "
                        "systematically biased on the calibration rows (most residuals share one sign).")
    train_end_pos = int(train_use[-1])
    return LatestForecast(
        date=dates[n_rows - 1], horizon=horizon, model_name=cfg.model, point=point,
        lower=float(lo[0]), upper=float(hi[0]), coverage=float(cfg.interval_coverage),
        hist_vol=float(base["hist"].iloc[n_rows - 1]), ewma_vol=float(base["ewma"].iloc[n_rows - 1]),
        train_start=dates[int(train_use[0])], train_end=dates[train_end_pos],
        train_end_label_date=dates[train_end_pos + horizon],
        cal_start=dates[int(window.cal_idx[0])], cal_end=dates[int(window.cal_idx[-1])],
        n_train=int(train_use.size), n_cal=int(resid.size), q_lo=q_lo, q_hi=q_hi,
        warnings=warnings, recent_error_ratio=ratio,
        point_model_training=cfg.point_model_training,
        cal_model_train_end=dates[int(rows.cal_train[-1])],
    )


def _recent_error_ratio(predictions: pd.DataFrame, cal_resid: np.ndarray, window: int) -> float | None:
    """mean |ln(y/pred)| over the last ``window`` labelled OOS rows / mean |e| on calibration rows."""
    lab = predictions[np.isfinite(predictions["y_true"]) & np.isfinite(predictions["pred_ml"])]
    if lab.empty or cal_resid.size == 0 or window < 1:
        return None
    recent = lab.iloc[-window:]
    recent_err = float(np.mean(np.abs(log_residuals(recent["y_true"], recent["pred_ml"]))))
    cal_err = float(np.mean(np.abs(cal_resid)))
    if not (math.isfinite(recent_err) and cal_err > 0):
        return None
    return recent_err / cal_err


# ---------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------
def _check_horizon(horizon: int) -> int:
    if int(horizon) != horizon or horizon < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}")
    return int(horizon)


def _labelled(idx: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
    """Positions in ``idx`` whose target is finite (rows without an observable label dropped)."""
    return idx[np.isfinite(y_arr[idx])]


def _series(y_arr: np.ndarray, dates: pd.DatetimeIndex, idx: np.ndarray) -> pd.Series:
    return pd.Series(y_arr[idx], index=dates[idx], name="y_vol")


def _progress(progress: Callable[[float, str], None] | None) -> Callable[[float, str], None]:
    def notify(frac: float, msg: str) -> None:
        if progress is not None:
            progress(min(max(float(frac), 0.0), 1.0), msg)
    return notify


def _align(obj: pd.Series | pd.DataFrame, dates: pd.DatetimeIndex, name: str) -> pd.Series | pd.DataFrame:
    """Same index as ``dates``; a superset index is sub-selected (no filling), else ValueError."""
    if obj.index.equals(dates):
        return obj
    missing = dates.difference(obj.index)
    if len(missing):
        raise ValueError(f"{name} is missing {len(missing)} modelling dates (first: {missing[0]})")
    return obj.reindex(dates)


def _validate_inputs(features: pd.DataFrame, target: pd.Series, baselines: pd.DataFrame, horizon: int
                     ) -> tuple[pd.DatetimeIndex, np.ndarray, pd.DataFrame, list[str]]:
    if not isinstance(features.index, pd.DatetimeIndex):
        raise ValueError("features must have a DatetimeIndex")
    dates = features.index
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("features index must be strictly increasing and unique")
    if features.shape[1] == 0 or len(dates) == 0:
        raise ValueError("features frame is empty")
    missing_cols = {"hist", "ewma"} - set(baselines.columns)
    if missing_cols:
        raise ValueError(f"baselines must contain columns 'hist' and 'ewma' (missing {sorted(missing_cols)})")
    y = _align(target, dates, "target")
    base = _align(baselines, dates, "baselines")
    y_arr = np.asarray(y, dtype=float).copy()
    warnings: list[str] = []
    tail = y_arr[len(dates) - horizon:]
    if np.isfinite(tail).any():
        msg = (f"The target has values on the last {horizon} rows, whose {horizon}-session outcomes "
               "cannot be observable yet; those values were ignored (check target alignment).")
        logger.warning(msg)
        warnings.append(msg)
        y_arr[len(dates) - horizon:] = np.nan
    if np.any(y_arr[np.isfinite(y_arr)] < 0):
        raise ValueError("target volatility must be non-negative")
    return dates, y_arr, base, warnings
