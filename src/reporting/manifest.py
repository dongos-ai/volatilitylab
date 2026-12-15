"""Experiment manifest: everything needed to reproduce and audit one research run.

The manifest is a JSON-serialisable dict containing the data coverage and snapshot hash, the
full configuration and its hash, the selected model parameters and random seed, the exact
training / calibration / evaluation dates, the evaluation metrics, the backtest assumptions,
the tested dependency versions and the code version (git commit when available, plus a
SHA-256 of the ``src/`` sources, which works without git).

Analysis tiers (manifest version 1.1, additive to 1.0): ``tier`` and ``tier_info`` (the
``AnalysisTierInfo`` of the run), ``effective_config`` (the short-history profile the models
used; ``null`` when it is the user's configuration, which ``config`` always holds) with its hash,
and ``basic`` (the simple estimates of a basic analysis, ``null`` otherwise). ``forecasts`` is
empty and ``regimes`` / ``importance`` / ``backtest`` are ``null`` when the tier (or a short
history) did not allow them; ``not_included`` says why. ``data`` carries the provider's listing
metadata (``currency``, ``exchange``, ``instrument_type``, ``exchange_timezone``, trading period).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

MANIFEST_VERSION = "1.1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_MODE_LABEL = "SYNTHETIC DEMO DATA"
TRACKED_PACKAGES: tuple[str, ...] = (
    "fastapi", "uvicorn", "starlette", "pydantic", "plotly", "pandas", "numpy", "scikit-learn", "scipy",
    "pyarrow", "yfinance", "PyYAML", "joblib", "threadpoolctl",
)


# ---------------------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------------------
def dependency_versions() -> dict[str, str]:
    """Installed versions of the packages the research depends on, plus Python and the operating
    system's name ("Windows", "Linux", "Darwin"). The OS build is left out on purpose: manifests
    are public downloads, and the exact build would fingerprint the server."""
    out: dict[str, str] = {"python": platform.python_version(), "platform": platform.system() or "unknown"}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def source_tree_hash(root: Path | None = None) -> str:
    """SHA-256 over the relative paths and bytes of every ``src/**/*.py`` file (sorted)."""
    src = (root or PROJECT_ROOT) / "src"
    digest = hashlib.sha256()
    for path in sorted(src.rglob("*.py")):
        rel = path.relative_to(src).as_posix()
        digest.update(rel.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def code_version(root: Path | None = None) -> dict[str, Any]:
    """Git commit (if the project is a git work tree) and the source-tree hash."""
    root = root or PROJECT_ROOT
    info: dict[str, Any] = {"source_sha256": source_tree_hash(root), "git_commit": None, "git_dirty": None}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                                timeout=5, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
                                timeout=5, check=True).stdout
        info["git_commit"] = commit or None
        info["git_dirty"] = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        info["git_note"] = "not a git work tree (or git unavailable); use source_sha256 as the code version"
    return info


# ---------------------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------------------
def build_manifest(result: "ResearchResult") -> dict[str, Any]:
    """JSON-serialisable manifest for ``result`` (see module docstring)."""
    cfg = result.config
    meta = result.data_meta
    from src.features.engineering import FEATURE_SPECS  # local: avoid import cycles at module load
    from src.reporting.summary import (  # local: summary imports this module's helpers indirectly
        basic_reason,
        is_basic,
        not_included_notes,
        tier_info_of,
        tier_label_of,
        tier_of,
    )

    tier = tier_of(result)
    basic_run = is_basic(result)
    eff = getattr(result, "effective_config", None) or cfg
    feature_names = [] if basic_run else [str(c) for c in result.features.columns]
    forecasts: dict[str, Any] = {}
    for h, wf in sorted(result.forecasts.items()):
        ev = result.evaluations[h]
        forecasts[str(h)] = {
            "model": wf.model_name,
            "selected_params": wf.params,
            "point_model_training": getattr(wf, "point_model_training", cfg.model.point_model_training),
            "features_used": list(wf.feature_names),
            "calibration_size": wf.calibration_size,
            "oos_start": _iso(wf.oos_start),
            "dev_end": _iso(wf.dev_end),
            "holdout_start": _iso(wf.holdout_start),
            "last_labelled_forecast_date": _iso(_last_labelled(wf.predictions)),
            "segments": _segment_ranges(wf.predictions),
            "n_refits": int(len(wf.refits)),
            "first_refit": _iso(wf.refits["refit_date"].iloc[0]) if len(wf.refits) else None,
            "last_refit": _iso(wf.refits["refit_date"].iloc[-1]) if len(wf.refits) else None,
            "tuning": None if wf.tuning is None else _records(wf.tuning),
            "latest_forecast": _latest(wf.latest),
            "gjr_holdout": _jsonable(result.gjr_holdout[h].summary) if h in result.gjr_holdout else None,
            "metrics": {
                "holdout_losses": _records(ev.holdout_losses, index=True),
                "dev_losses": _records(ev.dev_losses, index=True),
                "holdout_comparison": _records(ev.holdout_comparison, index=True),
                "headline": _jsonable(ev.headline),
                "holdout_interval_coverage": _jsonable({
                    "nominal": ev.holdout_intervals.nominal,
                    "realized": ev.holdout_intervals.realized_coverage,
                    "n": ev.holdout_intervals.n,
                    "avg_width": ev.holdout_intervals.avg_width,
                }),
            },
            "timings": _jsonable(wf.timings),
        }

    bt = result.backtest
    regimes = result.regimes
    question = (
        # model-neutral wording: the selectable models include the log-linear har_ridge
        f"Can a machine-learning model ({cfg.model.model}) forecast the next "
        f"{cfg.horizon} sessions' realised volatility of {meta.ticker} more accurately, out of "
        "sample, than simple historical-volatility and EWMA baselines?"
    )
    if basic_run:
        question += (f" Not tested in this basic analysis: {basic_reason(result)}. The run describes recent "
                     "realised volatility with simple estimates (EWMA and historical volatility) instead.")
    elif tier == "short":
        question += (" Tested in a short-history analysis (smaller windows, no tuning, fewer test points), so the "
                     "answer is less reliable than a full analysis.")
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "run_id": result.run_id,
        "created_at": result.created_at,
        "data_mode": SYNTHETIC_MODE_LABEL if result.is_synthetic else "market",
        "tier": tier,
        "tier_label": tier_label_of(result),
        "tier_info": tier_info_of(result),
        "research_question": question,
        "target_definition": (
            "sigma_(t,h) = sqrt((252/h) * sum_{i=1..h} r_(t+i)^2), r_t = ln(P_t / P_(t-1)) on "
            "split- and dividend-adjusted closes; annualised with 252 sessions; decimal units."
        ),
        "data": {
            "ticker": meta.ticker,
            "provider": meta.provider,
            "provider_version": meta.provider_version,
            "is_synthetic": meta.is_synthetic,
            "retrieved_at": meta.retrieved_at,
            "requested_start": meta.requested_start,
            "requested_end": meta.requested_end,
            "first_date": meta.first_date,
            "last_date": meta.last_date,
            "n_sessions": meta.n_rows,
            "snapshot_sha256": meta.snapshot_hash,
            "from_cache": meta.from_cache,
            "adjustment": meta.adjustment,
            # provider listing metadata (null for synthetic data or when the provider gave none)
            "currency": getattr(meta, "currency", None),
            "exchange": getattr(meta, "exchange", None),
            "instrument_type": getattr(meta, "instrument_type", None),
            "exchange_timezone": getattr(meta, "exchange_timezone", None),
            "trading_period_start": getattr(meta, "trading_period_start", None),
            "trading_period_end": getattr(meta, "trading_period_end", None),
            "notes": list(meta.notes),
            "quality_issues": [
                {"severity": i.severity, "code": i.code, "count": i.count, "message": i.message}
                for i in result.quality.issues
            ],
            "benchmark": None if result.benchmark_meta is None else {
                "ticker": result.benchmark_meta.ticker,
                "first_date": result.benchmark_meta.first_date,
                "last_date": result.benchmark_meta.last_date,
                "snapshot_sha256": result.benchmark_meta.snapshot_hash,
                "retrieved_at": result.benchmark_meta.retrieved_at,
            },
            "benchmark_features_used": result.benchmark_features_used,
        },
        "features": _features_block(result, feature_names, eff, basic_run, FEATURE_SPECS),
        "config": cfg.to_dict(),
        "config_hash": cfg.config_hash(),
        # the configuration the models used: the short-history profile derived from `config`, or
        # null when it is `config` itself (full analysis) or no model was fitted (basic analysis)
        "effective_config": eff.to_dict() if (tier == "short" and eff != cfg) else None,
        "effective_config_hash": eff.config_hash(),
        "effective_config_note": _effective_note(tier, eff != cfg),
        "random_seeds": {
            "model": cfg.model.random_seed, "regime": cfg.regime.random_seed,
            "importance": cfg.importance.random_seed, "synthetic_data": cfg.data.synthetic_seed,
        },
        "forecasts": forecasts,
        "basic": _basic_block(result) if basic_run else None,
        "not_included": _not_included(result, basic_run, not_included_notes(result)),
        "regimes": None if regimes is None else {
            "n_states": regimes.n_states,
            "features": list(regimes.feature_names),
            "oos_start": _iso(regimes.oos_start),
            "labels": {str(k): v for k, v in regimes.labels.items()},
            # Numbers the labelling rule used for the final fit (training-row cut points, fixed
            # thresholds, standard deviations and the rules as sentences), so every state
            # description in the manifest can be audited. Non-finite values become null.
            "label_thresholds": _jsonable(getattr(regimes, "label_thresholds", None) or {}),
            "current": _jsonable(regimes.current),
            "n_refits": int(len(regimes.refits)),
            "relabel_warnings": int(regimes.refits["relabel_warning"].sum()) if "relabel_warning" in regimes.refits else 0,
        },
        "importance": None if result.importance is None else {
            "metric": result.importance.metric,
            "segment": result.importance.segment,
            "start": result.importance.start,
            "end": result.importance.end,
            "n_eval": result.importance.n_eval,
            "n_repeats": result.importance.n_repeats,
            "block_length": result.importance.block_length,
            "top_features": _records(result.importance.table.head(10)),
        },
        "backtest": None if bt is None else {
            "start": _iso(bt.start),
            "end": _iso(bt.end),
            "holdout_start": _iso(bt.holdout_start),
            "assumptions": _jsonable(bt.assumptions),
            "metrics_net": _records(bt.metrics_net, index=True),
            "metrics_gross": _records(bt.metrics_gross, index=True),
        },
        "warnings": list(result.warnings),
        "timings_s": _jsonable(result.timings),
        "environment": dependency_versions(),
        "code_version": code_version(),
    }
    return _jsonable(manifest)


def _features_block(result: "ResearchResult", names: list[str], eff: Any, basic_run: bool,
                    specs: dict[str, Any]) -> dict[str, Any]:
    """Modelling frame of the models (none in a basic analysis) and its warm-up.

    The warm-up is the one the models used (60 sessions in a short-history analysis).
    """
    frame = result.features
    if basic_run:
        return {
            "modelling_start": None, "modelling_end": None, "n_modelling_rows": 0, "warmup_sessions": None,
            "names": [], "specs": {},
            "note": "Basic analysis: no model, so no model inputs. The volatility-landscape frame starts at the "
                    "first session with 60-session realised volatility.",
            "landscape_start": _iso(frame.index[0]) if len(frame) else None,
            "landscape_end": _iso(frame.index[-1]) if len(frame) else None,
            "landscape_columns": [str(c) for c in frame.columns],
        }
    return {
        "modelling_start": _iso(frame.index[0]) if len(frame) else None,
        "modelling_end": _iso(frame.index[-1]) if len(frame) else None,
        "n_modelling_rows": int(len(frame)),
        "warmup_sessions": eff.features.warmup,
        "names": names,
        "specs": {n: {"group": specs[n].group, "formula": specs[n].formula, "lookback": specs[n].lookback}
                  for n in names if n in specs},
    }


def _effective_note(tier: str, differs: bool) -> str:
    if tier == "short" and differs:
        return ("Short-history profile derived from `config`: model.min_train_size = min(config, 252), "
                "calibration_size = min(config, 126), min_calibration_size = min(config, 63), "
                "min_holdout_size = min(config, 63), n_dev_folds = min(config, 2), tune = false, "
                "features.warmup = 60 (only inputs with a lookback of at most 60 sessions), "
                "regime.min_train_size = min(config, 252).")
    if tier == "basic":
        return "Basic analysis: no model was fitted; `config` contains the settings of the simple estimates."
    return "The models used `config` unchanged."


def _not_included(result: "ResearchResult", basic_run: bool, notes: list[str]) -> dict[str, str]:
    """Components that are not part of this run, with the plain reason."""
    out: dict[str, str] = {}
    if basic_run:
        from src.reporting.summary import basic_reason

        why = f"basic analysis: {basic_reason(result)}"
        for key in ("forecasts", "forecast_intervals", "out_of_sample_evaluation", "regimes", "importance",
                    "backtest"):
            out[key] = why
        return out
    if result.regimes is None:
        out["regimes"] = " ".join(n for n in notes if "regime" in n.lower()) or "the regime model was not fitted"
    if result.importance is None:
        out["importance"] = next((w for w in result.warnings if w.lower().startswith("feature importance")),
                                 "feature importance was not computed")
    if result.backtest is None:
        out["backtest"] = next((w for w in result.warnings if w.lower().startswith("backtest not available")),
                               "the backtest was not run")
    return out


def _basic_block(result: "ResearchResult") -> dict[str, Any]:
    """The simple estimates of a basic analysis (annualised decimal volatilities, listing currency)."""
    b = result.basic
    meta = result.data_meta
    history = b.vol_history
    return _jsonable({
        "label": "Simple estimates, not forecasts from a tested model",
        "horizon": int(b.horizon),
        "n_sessions": int(b.n_sessions),
        "first_session": b.first_session,
        "last_session": b.last_session,
        "last_close": b.last_close,
        "currency": None if result.is_synthetic else getattr(meta, "currency", None),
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
        "typical_move_definition": "ewma_vol * sqrt(h / 252): one standard deviation over h sessions, size only",
        "vol_history": {"column": "rv_20", "n": int(len(history)), "start": b.vol_history_start,
                        "end": history.index[-1] if len(history) else None, "note": b.vol_history_note},
        "rv20_percentile": b.rv20_percentile,
        "ewma_percentile": b.ewma_percentile,
        "median_vol": b.median_vol,
        "percentile_definition": "100 * mean(history < value), history = every finite rv_20 value",
        "notes": list(b.notes),
    })


# ---------------------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------------------
def _iso(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    ts = pd.Timestamp(value)
    return ts.date().isoformat() if ts == ts.normalize() else ts.isoformat()


def _last_labelled(pred: pd.DataFrame) -> pd.Timestamp | None:
    lab = pred.index[pred["y_true"].notna()]
    return lab[-1] if len(lab) else None


def _segment_ranges(pred: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for seg, block in pred.groupby("segment", sort=False):
        out[str(seg)] = {"start": _iso(block.index.min()), "end": _iso(block.index.max()), "n": int(len(block))}
    return out


def _latest(latest: Any) -> dict[str, Any]:
    fields = ["date", "horizon", "model_name", "point", "lower", "upper", "coverage", "hist_vol", "ewma_vol",
              "train_start", "train_end", "train_end_label_date", "cal_start", "cal_end", "n_train", "n_cal",
              "q_lo", "q_hi", "warnings", "recent_error_ratio", "point_model_training", "cal_model_train_end"]
    return _jsonable({f: getattr(latest, f, None) for f in fields})


def _records(frame: pd.DataFrame | None, index: bool = False) -> list[dict[str, Any]] | None:
    if frame is None:
        return None
    df = frame.reset_index() if index else frame
    return _jsonable(df.to_dict(orient="records"))


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas / dataclass values into JSON-compatible objects."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if obj is pd.NaT:  # must precede the isoformat branch: NaT.isoformat() returns the string "NaT"
        return None
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return _iso(obj)
    if hasattr(obj, "isoformat") and not isinstance(obj, str):
        try:
            return obj.isoformat()
        except TypeError:
            pass
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if obj is pd.NaT:
        return None
    if hasattr(obj, "__dataclass_fields__"):
        return _jsonable({k: getattr(obj, k) for k in obj.__dataclass_fields__})
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def manifest_json(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False)


if __name__ == "__main__":  # pragma: no cover
    json.dump(dependency_versions(), sys.stdout, indent=2)
