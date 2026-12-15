"""Downloadable exports (CSV / JSON / Markdown / ZIP) built from a ResearchResult.

Every function returns ``bytes`` (UTF-8) ready for ``st.download_button`` or for writing to
disk; file names come from :func:`export_filename`.

Labelling rules (spec section 3: synthetic data must be labelled "throughout, including exports")
------------------------------------------------------------------------------------------------
* File names of synthetic runs start with ``SYNTHETIC_DEMO_DATA_`` and every file name
  contains the run id.
* CSV files start with comment lines: for synthetic runs the first line is
  ``# SYNTHETIC DEMO DATA — simulated prices, not real market data``; a ``# run_id=...`` line
  is always present, followed by a one-line description and the unit convention. Read them
  with :func:`read_export_csv` (or ``pandas.read_csv(..., skiprows=<number of '#' lines>)``).
* JSON files carry a top-level ``"data_mode"`` key (``"SYNTHETIC DEMO DATA"`` or ``"market"``).
* The ZIP bundle contains every file plus a ``README.txt`` describing each file and the data mode.

Analysis tiers
--------------
Every CSV header names the tier (``analysis_tier=full|short|basic``) and the listing currency,
short-history files add a "less reliable: fewer test points" line, and JSON files carry an
``analysis_tier`` object (``AnalysisTierInfo``). Only what exists is exported:

* **full**: the files below, unchanged.
* **short**: the same files; the backtest files are left out when the short history did not allow
  a backtest. ``config.json`` also carries the short-history profile the models used
  (``effective_config``).
* **basic** (no model): ``basic_analysis.csv`` (daily prices, returns, trailing volatilities and the
  simple EWMA / historical estimates, plus the implied typical moves), ``basic_summary.json`` (the
  latest values), ``price_summary.csv``, ``config.json``, ``manifest.json`` and ``report.md``.

The README lists what is included and, for everything left out, why
(:func:`unavailable_exports`). Asking for an export the run does not have raises
:class:`ExportUnavailableError` with the plain reason.

Values are written in internal units: volatility as annualised decimals (0.20 = 20%), returns
and weights as decimals, dates as ISO ``YYYY-MM-DD``. Floats are written with full precision
so a CSV round-trip reproduces the stored frames exactly.
"""

from __future__ import annotations

import io
import json
import logging
import re
import zipfile
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS
from src.reporting.manifest import SYNTHETIC_MODE_LABEL, _jsonable, build_manifest
from src.reporting.summary import (
    SHORT_CAVEAT,
    SIMPLE_ESTIMATE_LABEL,
    basic_reason,
    currency_text,
    is_basic,
    is_short,
    listing_currency,
    tier_info_of,
    tier_label_of,
    tier_of,
)

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

logger = logging.getLogger(__name__)

SYNTHETIC_PREFIX = "SYNTHETIC_DEMO_DATA_"
SYNTHETIC_CSV_LINE = "# SYNTHETIC DEMO DATA — simulated prices, not real market data"
UNITS_LINE = ("# units: volatility = annualised decimal (0.20 = 20%); returns/weights = decimals; "
              "dates = YYYY-MM-DD; losses: MAE/RMSE in decimal vol units, QLIKE on the variance scale")
PREDICTION_COLUMNS: list[str] = ["y_true", "pred_ml", "pred_hist", "pred_ewma", "lower", "upper", "segment", "fold",
                                 "refit_date", "label_date", "in_interval"]
STRATEGIES: tuple[str, ...] = ("buy_hold", "vt_hist", "vt_ml")
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")

FILE_DESCRIPTIONS: dict[str, str] = {
    "predictions": "Historical out-of-sample walk-forward forecasts and realised targets, one row per forecast date "
                   "(segment dev/gap/holdout/unlabeled; unlabeled rows have no target yet).",
    "latest_forecast": "The LATEST forecast(s) made at the close of the last session by a separate fit; not part of "
                       "the historical out-of-sample evaluation or the backtest.",
    "gjr_holdout": "Paired holdout forecasts and QLIKE losses for the selected model and GJR-GARCH. "
                   "Positive differences favour the selected model. Only complete comparisons are included.",
    "metrics": "Model-comparison metrics in long format: loss rows (MAE, RMSE, QLIKE, n, dates) per horizon, "
               "segment and model, and ML-versus-baseline comparison rows (improvements, Diebold-Mariano test, verdict).",
    "per_fold": "Losses and interval coverage per validation fold (D1..Dk development folds, H holdout).",
    "per_year": "QLIKE per calendar year of the forecast date (development + holdout rows).",
    "backtest_trades": "Simulated trades of every strategy (net of costs), including the final forced exit.",
    "backtest_equity": "Simulated daily equity (net and gross), exposure and net daily return per strategy.",
    "backtest_metrics": "Simulated backtest metrics (net, gross, holdout sub-period), cost sensitivity and calendar-year "
                        "returns in long format.",
    "config": "Complete research configuration and its hash (reusable with scripts/run_research.py --config).",
    "manifest": "Experiment manifest: data provenance and snapshot hash, configuration, dates, metrics, "
                "dependency versions and code version.",
    "report": "Markdown research report generated from the measured results.",
    "basic_analysis": "Basic analysis (no model): daily adjusted and reported closes, daily log and simple returns, "
                      "trailing realised volatility over 5/10/20/60 sessions, the simple historical-volatility and "
                      "EWMA estimates and the typical move they imply per horizon (EWMA * sqrt(h/252)). Simple "
                      "estimates, not forecasts from a tested model; the last row has the latest values.",
    "basic_summary": "Basic analysis (no model): the latest values - close in the listing currency, latest return, "
                     "trailing volatilities, simple estimates, typical moves and the comparison with the security's "
                     "own short volatility history.",
    "price_summary": "Summary of the price history used: sessions, first and last session, first, last, lowest and "
                     "highest reported close (listing currency) and the change of the adjusted close.",
}


class ExportUnavailableError(LookupError):
    """The run has no such export (e.g. forecasts of a basic analysis); the message says why."""


# ---------------------------------------------------------------------------------------
# Naming and headers
# ---------------------------------------------------------------------------------------
def data_mode_value(result: "ResearchResult") -> str:
    """``"SYNTHETIC DEMO DATA"`` for synthetic runs, else ``"market"`` (as in the manifest)."""
    return SYNTHETIC_MODE_LABEL if result.is_synthetic else "market"


def export_filename(result: "ResearchResult", base: str, ext: str) -> str:
    """``[SYNTHETIC_DEMO_DATA_]<base>_<run_id>.<ext>`` with unsafe characters replaced by ``_``."""
    stem = _SAFE.sub("_", f"{base}_{result.run_id}").strip("_")
    ext = ext.lstrip(".")
    prefix = SYNTHETIC_PREFIX if result.is_synthetic else ""
    return f"{prefix}{stem}.{ext}"


def csv_header_lines(result: "ResearchResult", description: str) -> list[str]:
    """Comment lines written before the CSV table (synthetic banner first, then the run id).

    The third line also names the analysis tier and the listing currency; short-history and basic
    analyses get one more line with their caveat.
    """
    lines = []
    if result.is_synthetic:
        lines.append(SYNTHETIC_CSV_LINE)
    lines.append(f"# run_id={result.run_id}")
    currency = "simulated price units" if result.is_synthetic else (listing_currency(result) or "not reported")
    lines.append(f"# ticker={result.ticker}; data_mode={data_mode_value(result)}; created_at={result.created_at}; "
                 f"analysis_tier={tier_of(result)}; currency={currency}")
    if is_short(result):
        lines.append(f"# SHORT-HISTORY ANALYSIS — {SHORT_CAVEAT.lower()}: smaller windows and no tuning, so results "
                     "are less reliable than a full analysis")
    elif is_basic(result):
        lines.append("# BASIC ANALYSIS — no machine-learning model: simple estimates, not forecasts from a tested "
                     "model")
    lines.append("# " + description.replace("\n", " "))
    lines.append(UNITS_LINE)
    return lines


def _csv_bytes(result: "ResearchResult", frame: pd.DataFrame, description: str, index: bool = False) -> bytes:
    body = frame.to_csv(index=index, date_format="%Y-%m-%d", lineterminator="\n")
    return ("\n".join(csv_header_lines(result, description)) + "\n" + body).encode("utf-8")


def read_export_csv(data: bytes | str) -> pd.DataFrame:
    """Read a CSV written by this module, skipping the leading ``#`` comment lines.

    Uses ``float_precision="round_trip"`` so floats come back bit-identical (pandas' default
    fast parser can differ in the last bit).
    """
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    lines = text.split("\n")
    skip = 0
    while skip < len(lines) and lines[skip].startswith("#"):
        skip += 1
    return pd.read_csv(io.StringIO("\n".join(lines[skip:])), float_precision="round_trip")


def _json_bytes(result: "ResearchResult", payload: dict[str, Any]) -> bytes:
    body = {"data_mode": data_mode_value(result), "run_id": result.run_id, "analysis_tier": tier_info_of(result),
            **payload}
    if result.is_synthetic:
        body.setdefault("warning", "SYNTHETIC DEMO DATA — simulated prices, not real market data")
    return json.dumps(_jsonable(body), indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")


# ---------------------------------------------------------------------------------------
# Frames (public so the UI can show the same tables it exports)
# ---------------------------------------------------------------------------------------
def _no_model_reason(result: "ResearchResult") -> str:
    reason = basic_reason(result)
    return f"a basic analysis has no model ({reason[:1].lower() + reason[1:]})"


def _require_model(result: "ResearchResult", what: str) -> None:
    if is_basic(result):
        raise ExportUnavailableError(f"{what} is not available: {_no_model_reason(result)}.")


def _require_backtest(result: "ResearchResult", what: str) -> None:
    _require_model(result, what)
    if result.backtest is None:
        raise ExportUnavailableError(f"{what} is not available: this {tier_label_of(result).lower()} has no backtest "
                                     "(too few out-of-sample forecasts).")


def _require_basic(result: "ResearchResult", what: str) -> None:
    if not is_basic(result) or getattr(result, "basic", None) is None:
        raise ExportUnavailableError(f"{what} exists only for a basic analysis; this run is a "
                                     f"{tier_label_of(result).lower()}.")


def _horizons(result: "ResearchResult", horizon: int | None) -> list[int]:
    _require_model(result, "The latest forecast")
    if horizon is None:
        return sorted(result.forecasts)
    if horizon not in result.forecasts:
        raise KeyError(f"horizon {horizon} was not computed (available: {sorted(result.forecasts)})")
    return [int(horizon)]


def predictions_frame(result: "ResearchResult", horizon: int | None = None) -> pd.DataFrame:
    """All out-of-sample rows of one horizon (default: the selected one), index ``date``."""
    _require_model(result, "The out-of-sample predictions")
    h = int(result.config.horizon if horizon is None else horizon)
    pred = result.forecasts[h].predictions
    cols = [c for c in PREDICTION_COLUMNS if c in pred.columns]
    out = pred.loc[:, cols].copy()
    out.index.name = "date"
    return out


def metrics_frame(result: "ResearchResult") -> pd.DataFrame:
    """Long-format model-comparison table (loss rows and comparison rows) for every horizon."""
    _require_model(result, "The model-comparison metrics")
    rows: list[dict[str, Any]] = []
    for h in sorted(result.evaluations):
        ev = result.evaluations[h]
        for seg, losses, cmp in (("dev", ev.dev_losses, ev.dev_comparison),
                                 ("holdout", ev.holdout_losses, ev.holdout_comparison)):
            for model, r in losses.iterrows():
                rows.append({"horizon": h, "segment": seg, "row_type": "loss", "model": str(model), "baseline": "",
                             "MAE": r["MAE"], "RMSE": r["RMSE"], "QLIKE": r["QLIKE"], "n": int(r["n"]),
                             "start": r["start"], "end": r["end"]})
            start = losses.loc["ml", "start"] if "ml" in losses.index else None
            end = losses.loc["ml", "end"] if "ml" in losses.index else None
            for idx, r in cmp.iterrows():
                rows.append({"horizon": h, "segment": seg, "row_type": "comparison", "model": "ml",
                             "baseline": str(idx).replace("ml vs ", ""), "QLIKE": r.get("ml_qlike"),
                             "baseline_QLIKE": r.get("baseline_qlike"), "n": int(r["n"]), "start": start, "end": end,
                             "mae_improvement_pct": r["mae_improvement_pct"],
                             "rmse_improvement_pct": r["rmse_improvement_pct"],
                             "qlike_improvement_pct": r["qlike_improvement_pct"],
                             "dm_stat_qlike": r["dm_stat_qlike"], "dm_pvalue_qlike": r["dm_pvalue_qlike"],
                             "verdict": r["verdict"]})
    cols = ["horizon", "segment", "row_type", "model", "baseline", "MAE", "RMSE", "QLIKE", "baseline_QLIKE", "n",
            "start", "end", "mae_improvement_pct", "rmse_improvement_pct", "qlike_improvement_pct", "dm_stat_qlike",
            "dm_pvalue_qlike", "verdict"]
    return pd.DataFrame(rows, columns=cols)


def per_fold_frame(result: "ResearchResult") -> pd.DataFrame:
    """Per-fold losses plus realised interval coverage for every horizon."""
    _require_model(result, "The per-fold results")
    frames = []
    for h in sorted(result.evaluations):
        ev = result.evaluations[h]
        pf = ev.per_fold.copy()
        cov_parts = [d.by_fold for d in (ev.dev_intervals, ev.holdout_intervals)
                     if d.by_fold is not None and not d.by_fold.empty]
        if cov_parts:
            cov = pd.concat(cov_parts)[["realized_coverage", "avg_width", "nominal"]]
            cov = cov.rename(columns={"realized_coverage": "interval_coverage", "avg_width": "interval_avg_width",
                                      "nominal": "interval_nominal"})
            pf = pf.join(cov, how="left")
        pf.insert(0, "horizon", h)
        pf.index.name = "fold"
        frames.append(pf.reset_index())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def per_year_frame(result: "ResearchResult") -> pd.DataFrame:
    """Per-calendar-year QLIKE for every horizon."""
    _require_model(result, "The per-year results")
    frames = []
    for h in sorted(result.evaluations):
        py = result.evaluations[h].per_year.copy()
        py.insert(0, "horizon", h)
        py.index.name = "year"
        frames.append(py.reset_index())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def trades_frame(result: "ResearchResult") -> pd.DataFrame:
    """Every simulated trade of every strategy (net of costs), with strategy columns first."""
    _require_backtest(result, "The backtest trade log")
    frames = []
    for key in STRATEGIES:
        res = result.backtest.net.get(key)
        if res is None:
            continue
        t = res.trades.copy()
        t.insert(0, "strategy_label", result.backtest.labels.get(key, key))
        t.insert(0, "strategy", key)
        frames.append(t)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def equity_frame(result: "ResearchResult") -> pd.DataFrame:
    """Daily ``date x strategy`` table: net equity, gross equity, exposure and net daily return.

    ``exposure`` is the invested weight at the close before any end-of-backtest liquidation.
    ``in_forecast_holdout`` marks sessions on or after the backtest's holdout base date.
    """
    _require_backtest(result, "The backtest equity")
    bt = result.backtest
    cols: dict[str, pd.Series] = {}
    for key in STRATEGIES:
        net, gross = bt.net.get(key), bt.gross.get(key)
        if net is None:
            continue
        d = net.daily
        cols[f"{key}_equity_net"] = d["equity"]
        if gross is not None:
            cols[f"{key}_equity_gross"] = gross.daily["equity"]
        cols[f"{key}_exposure"] = d["exposure"] if "exposure" in d.columns else d["weight"]
        cols[f"{key}_daily_return_net"] = d["daily_return"]
    frame = pd.DataFrame(cols)
    frame.index.name = "date"
    if bt.holdout_start is not None:
        frame["in_forecast_holdout"] = frame.index >= pd.Timestamp(bt.holdout_start)
    else:
        frame["in_forecast_holdout"] = False
    return frame


def backtest_metrics_frame(result: "ResearchResult") -> pd.DataFrame:
    """Long-format backtest metrics: sections net / gross / holdout, cost_sensitivity, annual_return.

    The ``display`` of a money metric (:data:`src.reporting.report.MONEY_METRICS`, the total costs)
    is in the listing currency: the backtest's own "$" string for USD, else e.g. "881.00p" (GBp),
    "1,099.10 JPY" or the bare number for synthetic data (simulated price units, stated in the
    file header). ``value`` is never changed.
    """
    from src.backtesting.risk import METRIC_LABELS
    from src.reporting.narrative import money_metric
    from src.reporting.report import MONEY_METRICS

    _require_backtest(result, "The backtest metrics")
    bt = result.backtest
    rows: list[dict[str, Any]] = []
    sections = {"net": bt.metrics_net, "gross": bt.metrics_gross, "holdout": bt.metrics_holdout}
    for section, values in sections.items():
        if values is None or values.empty:
            continue
        disp = (bt.metrics_display or {}).get(section)
        notes = (bt.metrics_notes or {}).get(section)
        for strategy in values.index:
            for metric in values.columns:
                note = notes.loc[strategy, metric] if notes is not None and metric in notes.columns else None
                if metric in MONEY_METRICS and listing_currency(result) != "USD":
                    display = money_metric(result, section, strategy, metric, short=True)
                else:
                    display = disp.loc[strategy, metric] if disp is not None and metric in disp.columns else ""
                rows.append({
                    "section": section, "cost_bps": np.nan, "year": np.nan, "strategy": strategy,
                    "strategy_label": bt.labels.get(strategy, strategy), "metric": metric,
                    "metric_label": METRIC_LABELS.get(metric, metric), "value": values.loc[strategy, metric],
                    "display": display,
                    "note": "" if note is None or (isinstance(note, float) and np.isnan(note)) else str(note),
                })
    cs = bt.cost_sensitivity
    if cs is not None and not cs.empty:
        for (bps, strategy), r in cs.iterrows():
            for metric in cs.columns:
                rows.append({"section": "cost_sensitivity", "cost_bps": float(bps), "year": np.nan,
                             "strategy": strategy, "strategy_label": bt.labels.get(strategy, strategy),
                             "metric": metric, "metric_label": metric, "value": r[metric], "display": "", "note": ""})
    ann = bt.annual_returns
    if ann is not None and not ann.empty:
        for year in ann.index:
            for strategy in ann.columns:
                rows.append({"section": "annual_return", "cost_bps": np.nan, "year": int(year), "strategy": strategy,
                             "strategy_label": bt.labels.get(strategy, strategy), "metric": "annual_return",
                             "metric_label": "Calendar-year net return", "value": ann.loc[year, strategy],
                             "display": "", "note": ""})
    frame = pd.DataFrame(rows, columns=["section", "cost_bps", "year", "strategy", "strategy_label", "metric",
                                        "metric_label", "value", "display", "note"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["year"] = frame["year"].astype("Int64")
    return frame


# ---------------------------------------------------------------------------------------
# Byte exports
# ---------------------------------------------------------------------------------------
def predictions_csv(result: "ResearchResult", horizon: int | None = None) -> bytes:
    """Out-of-sample predictions of one horizon (default: the selected horizon) as CSV bytes."""
    _require_model(result, "The out-of-sample predictions")
    h = int(result.config.horizon if horizon is None else horizon)
    return _csv_bytes(result, predictions_frame(result, h),
                      f"h={h}: " + FILE_DESCRIPTIONS["predictions"], index=True)


def latest_forecast_json(result: "ResearchResult", horizon: int | None = None) -> bytes:
    """The latest forecast(s) (all horizons by default) as clearly labelled JSON bytes."""
    items = []
    for h in _horizons(result, horizon):
        lf = result.forecasts[h].latest
        items.append({
            "horizon_sessions": h,
            "forecast_made_at_close_of": lf.date,
            "model": lf.model_name,
            "point_forecast_vol": lf.point,
            "interval_lower_vol": lf.lower,
            "interval_upper_vol": lf.upper,
            "nominal_coverage": lf.coverage,
            "hist_vol_baseline": lf.hist_vol,
            "ewma_vol_baseline": lf.ewma_vol,
            "train_start": lf.train_start,
            "train_end": lf.train_end,
            "train_end_label_date": lf.train_end_label_date,
            "n_train": lf.n_train,
            "calibration_start": lf.cal_start,
            "calibration_end": lf.cal_end,
            "n_calibration": lf.n_cal,
            "calibration_model_train_end": getattr(lf, "cal_model_train_end", None),
            "point_model_training": getattr(lf, "point_model_training", None),
            "recent_error_ratio": getattr(lf, "recent_error_ratio", None),
            "warnings": list(lf.warnings),
        })
    return _json_bytes(result, {
        "kind": "LATEST FORECAST (not part of the historical out-of-sample evaluation or the backtest)",
        "ticker": result.ticker,
        "last_session": result.last_session,
        "units": "annualised decimal volatility (0.20 = 20%)",
        "description": FILE_DESCRIPTIONS["latest_forecast"],
        "latest_forecasts": items,
    })


def gjr_holdout_frame(result: "ResearchResult") -> pd.DataFrame:
    """Complete holdouts only. Never exclude single dates due to estimation problems."""
    _require_model(result, "The GJR-GARCH comparison")
    frames = [test.rows for _, test in sorted(result.gjr_holdout.items()) if test.reason is None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def gjr_holdout_csv(result: "ResearchResult") -> bytes:
    frame = gjr_holdout_frame(result)
    if frame.empty:
        raise ValueError("No complete holdout comparison with GJR-GARCH.")
    return _csv_bytes(result, frame, FILE_DESCRIPTIONS["gjr_holdout"])


def metrics_csv(result: "ResearchResult") -> bytes:
    return _csv_bytes(result, metrics_frame(result), FILE_DESCRIPTIONS["metrics"])


def per_fold_csv(result: "ResearchResult") -> bytes:
    return _csv_bytes(result, per_fold_frame(result), FILE_DESCRIPTIONS["per_fold"])


def per_year_csv(result: "ResearchResult") -> bytes:
    return _csv_bytes(result, per_year_frame(result), FILE_DESCRIPTIONS["per_year"])


def trades_csv(result: "ResearchResult") -> bytes:
    return _csv_bytes(result, trades_frame(result), "SIMULATED. " + FILE_DESCRIPTIONS["backtest_trades"])


def equity_csv(result: "ResearchResult") -> bytes:
    return _csv_bytes(result, equity_frame(result), "SIMULATED. " + FILE_DESCRIPTIONS["backtest_equity"], index=True)


def backtest_metrics_csv(result: "ResearchResult") -> bytes:
    return _csv_bytes(result, backtest_metrics_frame(result), "SIMULATED. " + FILE_DESCRIPTIONS["backtest_metrics"])


def config_json(result: "ResearchResult") -> bytes:
    """Configuration dict + hash; ``ResearchConfig.from_dict(obj["config"])`` rebuilds it.

    A short-history analysis also records the profile its models used (``effective_config``);
    rerunning ``config`` on the same data gives the same tier and the same profile.
    """
    payload: dict[str, Any] = {
        "config_hash": result.config.config_hash(),
        "config": result.config.to_dict(),
        "description": FILE_DESCRIPTIONS["config"],
    }
    eff = getattr(result, "effective_config", None)
    if is_short(result) and eff is not None and eff != result.config:
        payload["effective_config"] = eff.to_dict()
        payload["effective_config_hash"] = eff.config_hash()
        payload["effective_config_note"] = ("The short-history profile the models used, derived from `config` "
                                            "because the history was too short for the full protocol.")
    return _json_bytes(result, payload)


def manifest_json(result: "ResearchResult") -> bytes:
    """The experiment manifest (always contains ``data_mode``)."""
    manifest = dict(result.manifest) if result.manifest else build_manifest(result)
    manifest.setdefault("data_mode", data_mode_value(result))
    return json.dumps(_jsonable(manifest), indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")


def basic_analysis_frame(result: "ResearchResult") -> pd.DataFrame:
    """Daily values of a basic analysis (index ``date``): ``basic.estimates`` unchanged, the simple
    daily return and the typical move per horizon implied by the EWMA estimate on each day."""
    _require_basic(result, "The basic-analysis table")
    b = result.basic
    frame = b.estimates.copy()
    close = frame["close"].astype(float)
    frame.insert(frame.columns.get_loc("log_return") + 1, "simple_return", close / close.shift(1) - 1.0)
    for h in sorted(b.typical_moves):
        frame[f"typical_move_h{h}"] = frame["ewma_vol"] * float(np.sqrt(h / TRADING_DAYS))
    frame.index.name = "date"
    return frame


def basic_analysis_csv(result: "ResearchResult") -> bytes:
    """The basic analysis's daily values as CSV (the last row has the latest values)."""
    b = result.basic if is_basic(result) else None
    frame = basic_analysis_frame(result)
    return _csv_bytes(result, frame, FILE_DESCRIPTIONS["basic_analysis"] + _latest_line(result, b), index=True)


def _latest_line(result: "ResearchResult", b: Any) -> str:
    from src.reporting.markdown import fmt_date, fmt_money, fmt_vol

    if b is None:
        return ""
    move = b.typical_move_pct
    close = fmt_money(b.last_close, listing_currency(result), bool(result.is_synthetic))
    return (f" Latest ({fmt_date(b.last_session)}): close {close}; EWMA {fmt_vol(b.ewma_vol)}; historical volatility "
            f"{fmt_vol(b.hist_vol)}; typical {int(b.horizon)}-session move "
            + ("n/a" if move is None else f"+/-{abs(move) * 100:.1f}%") + ".")


def basic_summary_json(result: "ResearchResult") -> bytes:
    """The latest values of a basic analysis as clearly labelled JSON."""
    _require_basic(result, "The basic-analysis summary")
    b = result.basic
    history = b.vol_history
    return _json_bytes(result, {
        "kind": "BASIC ANALYSIS (no machine-learning model): simple estimates, not forecasts from a tested model",
        "source_label": SIMPLE_ESTIMATE_LABEL,
        "ticker": result.ticker,
        "reason": basic_reason(result) + ".",
        "last_session": b.last_session,
        "horizon_sessions": int(b.horizon),
        "currency": listing_currency(result),
        "currency_label": currency_text(result),
        "last_close": b.last_close,
        "latest_return": b.latest_return,
        "latest_log_return": b.latest_log_return,
        "realized_vol": {str(k): v for k, v in sorted(b.realized_vol.items())},
        "hist_vol": b.hist_vol,
        "hist_vol_window": int(b.hist_vol_window),
        "ewma_vol": b.ewma_vol,
        "ewma_lambda": float(b.ewma_lambda),
        "ewma_init_window": int(b.ewma_init_window),
        "typical_move_pct": b.typical_move_pct,
        "typical_move_price": b.typical_move_price,
        "typical_moves": {str(k): v for k, v in sorted(b.typical_moves.items())},
        "vol_history": {"column": "rv_20", "n": int(len(history)), "start": b.vol_history_start,
                        "end": history.index[-1] if len(history) else None, "note": b.vol_history_note},
        "rv20_percentile": b.rv20_percentile,
        "ewma_percentile": b.ewma_percentile,
        "median_vol": b.median_vol,
        "units": "volatility: annualised decimal (0.20 = 20%); returns and typical moves: decimals; "
                 "prices: listing currency (see currency)",
        "notes": list(b.notes),
        "description": FILE_DESCRIPTIONS["basic_summary"],
    })


def price_summary_frame(result: "ResearchResult") -> pd.DataFrame:
    """One row per measure of the price history (reported closes in the listing currency)."""
    prices = result.prices
    source = "raw_close" if "raw_close" in prices.columns else "close"
    reported = prices[source].astype(float)
    adjusted = prices["close"].astype(float)
    unit = "simulated price units" if result.is_synthetic else (listing_currency(result) or "not reported")

    def row(measure: str, value: Any, unit_: str, date: Any = None) -> dict[str, Any]:
        return {"measure": measure, "value": value, "unit": unit_,
                "date": None if date is None else pd.Timestamp(date).strftime("%Y-%m-%d")}

    rows = [
        row("sessions", int(len(prices)), "sessions"),
        row("first_session", prices.index[0].strftime("%Y-%m-%d"), "date"),
        row("last_session", prices.index[-1].strftime("%Y-%m-%d"), "date"),
        row("first_reported_close", float(reported.iloc[0]), unit, prices.index[0]),
        row("last_reported_close", float(reported.iloc[-1]), unit, prices.index[-1]),
        row("lowest_reported_close", float(reported.min()), unit, reported.idxmin()),
        row("highest_reported_close", float(reported.max()), unit, reported.idxmax()),
        row("adjusted_close_change", float(adjusted.iloc[-1] / adjusted.iloc[0] - 1.0), "decimal",
            prices.index[-1]),
    ]
    return pd.DataFrame(rows, columns=["measure", "value", "unit", "date"])


def price_summary_csv(result: "ResearchResult") -> bytes:
    return _csv_bytes(result, price_summary_frame(result), FILE_DESCRIPTIONS["price_summary"])


def report_md(result: "ResearchResult") -> bytes:
    from src.reporting.report import generate_markdown_report

    return generate_markdown_report(result).encode("utf-8")


def _export_specs(result: "ResearchResult") -> list[tuple[str, str, str, Callable[[], bytes]]]:
    """(base, ext, description, producer) for every exported file, in bundle order (only what exists)."""
    specs: list[tuple[str, str, str, Callable[[], bytes]]] = []
    if is_basic(result):
        return [
            ("basic_analysis", "csv", FILE_DESCRIPTIONS["basic_analysis"], lambda: basic_analysis_csv(result)),
            ("basic_summary", "json", FILE_DESCRIPTIONS["basic_summary"], lambda: basic_summary_json(result)),
            ("price_summary", "csv", FILE_DESCRIPTIONS["price_summary"], lambda: price_summary_csv(result)),
            ("config", "json", FILE_DESCRIPTIONS["config"], lambda: config_json(result)),
            ("manifest", "json", FILE_DESCRIPTIONS["manifest"], lambda: manifest_json(result)),
            ("report", "md", FILE_DESCRIPTIONS["report"], lambda: report_md(result)),
        ]
    for h in sorted(result.forecasts):
        specs.append((f"predictions_h{h}", "csv", f"h={h}: " + FILE_DESCRIPTIONS["predictions"],
                      lambda h=h: predictions_csv(result, h)))
    if any(test.reason is None for test in result.gjr_holdout.values()):
        specs.append(("gjr_holdout", "csv", FILE_DESCRIPTIONS["gjr_holdout"], lambda: gjr_holdout_csv(result)))
    specs += [
        ("latest_forecast", "json", FILE_DESCRIPTIONS["latest_forecast"], lambda: latest_forecast_json(result)),
        ("metrics", "csv", FILE_DESCRIPTIONS["metrics"], lambda: metrics_csv(result)),
        ("per_fold", "csv", FILE_DESCRIPTIONS["per_fold"], lambda: per_fold_csv(result)),
        ("per_year", "csv", FILE_DESCRIPTIONS["per_year"], lambda: per_year_csv(result)),
    ]
    if result.backtest is not None:
        specs += [
            ("backtest_trades", "csv", "SIMULATED. " + FILE_DESCRIPTIONS["backtest_trades"],
             lambda: trades_csv(result)),
            ("backtest_equity", "csv", "SIMULATED. " + FILE_DESCRIPTIONS["backtest_equity"],
             lambda: equity_csv(result)),
            ("backtest_metrics", "csv", "SIMULATED. " + FILE_DESCRIPTIONS["backtest_metrics"],
             lambda: backtest_metrics_csv(result)),
        ]
    specs += [
        ("config", "json", FILE_DESCRIPTIONS["config"], lambda: config_json(result)),
        ("manifest", "json", FILE_DESCRIPTIONS["manifest"], lambda: manifest_json(result)),
        ("report", "md", FILE_DESCRIPTIONS["report"], lambda: report_md(result)),
    ]
    return specs


MODEL_EXPORT_BASES: tuple[str, ...] = ("gjr_holdout", "latest_forecast", "metrics", "per_fold", "per_year")
BACKTEST_EXPORT_BASES: tuple[str, ...] = ("backtest_trades", "backtest_equity", "backtest_metrics")
BASIC_EXPORT_BASES: tuple[str, ...] = ("basic_analysis", "basic_summary", "price_summary")


def available_exports(result: "ResearchResult") -> list[tuple[str, str, str]]:
    """``(base, ext, description)`` of every export this run has, in bundle order."""
    return [(base, ext, desc) for base, ext, desc, _ in _export_specs(result)]


def unavailable_exports(result: "ResearchResult") -> dict[str, str]:
    """``{base: plain reason}`` for the standard exports this run does not have (empty for a full analysis).

    ``predictions`` stands for the per-horizon ``predictions_h{h}`` files.
    """
    out: dict[str, str] = {}
    if is_basic(result):
        why = _no_model_reason(result) + "."
        out["predictions"] = "Out-of-sample predictions, the latest model forecast, model-comparison metrics and " \
                             "per-fold and per-year results: " + why
        for base in MODEL_EXPORT_BASES:
            out[base] = out["predictions"]
        for base in BACKTEST_EXPORT_BASES:
            out[base] = "Backtest files: a basic analysis has no backtest (it needs out-of-sample forecasts from a " \
                        "tested model)."
        return out
    if not any(test.reason is None for test in result.gjr_holdout.values()):
        out["gjr_holdout"] = "No horizon had a complete GJR-GARCH comparison on the final test."
    for base in BASIC_EXPORT_BASES:
        out[base] = f"Basic-analysis files: this run is a {tier_label_of(result).lower()} with a tested model."
    if result.backtest is None:
        for base in BACKTEST_EXPORT_BASES:
            out[base] = (f"Backtest files: this {tier_label_of(result).lower()} has no backtest (too few "
                         "out-of-sample forecasts).")
    return out


def export_files(result: "ResearchResult") -> dict[str, bytes]:
    """``{file name: bytes}`` for every export (without the README), in bundle order."""
    return {export_filename(result, base, ext): fn() for base, ext, _, fn in _export_specs(result)}


def readme_text(result: "ResearchResult") -> str:
    """README.txt of the bundle: data mode, run, and one line per file."""
    lines = []
    if result.is_synthetic:
        lines += ["SYNTHETIC DEMO DATA — simulated prices, not real market data.",
                  "Every file in this bundle was produced from simulated prices. Nothing here describes a real "
                  "security or real market prices.", ""]
    lines += [
        "VolatilityLab - export bundle",
        f"Run ID: {result.run_id}",
        f"Created (UTC): {result.created_at}",
        f"Ticker: {result.ticker}",
        f"Data mode: {data_mode_value(result)}",
        f"Data: {result.data_meta.provider} ({result.data_meta.provider_version}), "
        f"{result.data_meta.first_date} to {result.data_meta.last_date}",
        f"Configuration hash: {result.config.config_hash()}",
        f"Analysis tier: {tier_label_of(result)}",
        f"Prices: {currency_text(result)}" if result.is_synthetic else f"Listing currency: {currency_text(result)}",
        "",
    ]
    explanation = str(tier_info_of(result).get("explanation") or "").strip()
    if explanation:
        lines += [explanation, ""]
    if is_short(result):
        lines += [f"SHORT-HISTORY ANALYSIS: {SHORT_CAVEAT.lower()}. Its results are less reliable than a full "
                  "analysis.", ""]
    elif is_basic(result):
        lines += ["BASIC ANALYSIS: no machine-learning model. The numbers are simple estimates (EWMA and historical "
                  "volatility), not forecasts from a tested model.", ""]
    lines += [
        "Educational research output; not investment advice."
        + (" Backtest files contain SIMULATED results." if result.backtest is not None else ""),
        "CSV files begin with comment lines starting with '#' (skip them when reading).",
        "Units: volatility as annualised decimals (0.20 = 20%); returns and weights as decimals; ISO dates.",
        "",
        "Files:",
    ]
    for base, ext, desc, _ in _export_specs(result):
        lines.append(f"- {export_filename(result, base, ext)}: {desc}")
    lines.append("- README.txt: this file.")
    missing = unavailable_exports(result)
    reasons = [r for base, r in missing.items() if base not in BASIC_EXPORT_BASES]
    if reasons:
        lines += ["", "Not included in this bundle, and why:"]
        for reason in dict.fromkeys(reasons):  # unique, in order
            lines.append(f"- {reason}")
    if result.is_synthetic:
        lines += ["", "SYNTHETIC DEMO DATA — simulated prices, not real market data."]
    return "\n".join(lines) + "\n"


def _zip_timestamp(result: "ResearchResult") -> tuple[int, int, int, int, int, int]:
    try:
        ts = pd.Timestamp(result.created_at)
        if ts.year >= 1980:
            return (ts.year, ts.month, ts.day, ts.hour, ts.minute, ts.second)
    except (ValueError, TypeError):
        pass
    return (1980, 1, 1, 0, 0, 0)


def bundle_filename(result: "ResearchResult") -> str:
    return export_filename(result, "research_bundle", "zip")


def bundle_zip(result: "ResearchResult") -> bytes:
    """ZIP of every export plus README.txt (deterministic: fixed member order and timestamps)."""
    buf = io.BytesIO()
    stamp = _zip_timestamp(result)
    files = {"README.txt": readme_text(result).encode("utf-8"), **export_files(result)}
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, date_time=stamp)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    return buf.getvalue()


__all__ = [
    "BACKTEST_EXPORT_BASES",
    "BASIC_EXPORT_BASES",
    "ExportUnavailableError",
    "FILE_DESCRIPTIONS",
    "MODEL_EXPORT_BASES",
    "available_exports",
    "basic_analysis_csv",
    "basic_analysis_frame",
    "basic_summary_json",
    "price_summary_csv",
    "price_summary_frame",
    "unavailable_exports",
    "SYNTHETIC_CSV_LINE",
    "SYNTHETIC_PREFIX",
    "backtest_metrics_csv",
    "backtest_metrics_frame",
    "bundle_filename",
    "bundle_zip",
    "config_json",
    "csv_header_lines",
    "data_mode_value",
    "equity_csv",
    "equity_frame",
    "export_filename",
    "export_files",
    "latest_forecast_json",
    "manifest_json",
    "gjr_holdout_csv",
    "gjr_holdout_frame",
    "metrics_csv",
    "metrics_frame",
    "per_fold_csv",
    "per_fold_frame",
    "per_year_csv",
    "per_year_frame",
    "predictions_csv",
    "predictions_frame",
    "read_export_csv",
    "readme_text",
    "report_md",
    "trades_csv",
    "trades_frame",
]
