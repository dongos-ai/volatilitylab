"""Write the artifacts of one research run to ``<root>/<run_id>/``.

Layout (full analysis)::

    <root>/<run_id>/
        predictions_h{h}.parquet        # historical out-of-sample forecasts per computed horizon
        latest_forecasts.json           # the latest forecast(s), kept separate from history
        regime_probabilities.parquet    # causal walk-forward posteriors S1..Sk + assigned state
        backtest_equity.parquet         # SIMULATED daily equity / exposure / returns per strategy
        backtest_trades.parquet         # SIMULATED trades of every strategy (net)
        manifest.json                   # experiment manifest
        report.md                       # Markdown research report
        SYNTHETIC_DEMO_DATA.txt         # marker, synthetic runs only
        <bundle>.zip                    # optional: the full export bundle

Only what the run has is written. A short-history analysis leaves out
``regime_probabilities.parquet`` and the backtest files when its history did not allow them. A
basic analysis (no model) writes ``basic_analysis.parquet`` (the daily simple estimates),
``basic_summary.json`` (the latest values), ``manifest.json``, ``report.md`` and the marker /
bundle, and none of the model files.

Parquet frames carry ``data_mode``, ``run_id`` and ``analysis_tier`` in ``DataFrame.attrs``
(stored by pandas in the Parquet metadata) and JSON files a top-level ``data_mode`` key.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from src.reporting.exports import (
    basic_analysis_frame,
    basic_summary_json,
    bundle_filename,
    bundle_zip,
    data_mode_value,
    equity_frame,
    gjr_holdout_frame,
    latest_forecast_json,
    manifest_json,
    predictions_frame,
    report_md,
    trades_frame,
)
from src.reporting.summary import is_basic, tier_of

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

logger = logging.getLogger(__name__)

SYNTHETIC_MARKER = "SYNTHETIC_DEMO_DATA.txt"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def run_directory(result: "ResearchResult", root: str | Path) -> Path:
    """``<root>/<run_id>`` (unsafe characters in the run id replaced by ``_``)."""
    return Path(root) / _SAFE.sub("_", result.run_id)


def regime_probabilities_frame(result: "ResearchResult") -> pd.DataFrame:
    """Causal walk-forward posteriors (columns S1..Sk), the assigned state and the scoring fit's cutoff."""
    rg = result.regimes
    if rg is None:
        raise LookupError(f"run {result.run_id} has no market regimes ({tier_of(result)} analysis)")
    frame = rg.probabilities.copy()
    frame["state"] = rg.assignments.reindex(frame.index)
    fit_dates = getattr(rg, "fit_dates", None)
    if fit_dates is not None:
        frame["fit_train_end"] = pd.Series(fit_dates).reindex(frame.index)
    frame.index.name = "date"
    return frame


def _with_attrs(frame: pd.DataFrame, result: "ResearchResult", kind: str) -> pd.DataFrame:
    out = frame.copy()
    out.attrs = {"data_mode": data_mode_value(result), "run_id": result.run_id, "kind": kind,
                 "analysis_tier": tier_of(result)}
    return out


def save_run_artifacts(result: "ResearchResult", root: str | Path, include_bundle: bool = False) -> Path:
    """Write the run's artifacts under ``root/run_id`` (overwriting files of the same run) and
    return that directory. ``include_bundle`` also writes the ZIP export bundle there."""
    directory = run_directory(result, root)
    directory.mkdir(parents=True, exist_ok=True)
    if is_basic(result):
        _with_attrs(basic_analysis_frame(result), result, "basic analysis: simple estimates, no model").to_parquet(
            directory / "basic_analysis.parquet")
        (directory / "basic_summary.json").write_bytes(basic_summary_json(result))
    else:
        for h in sorted(result.forecasts):
            _with_attrs(predictions_frame(result, h), result, f"out-of-sample predictions h={h}").to_parquet(
                directory / f"predictions_h{h}.parquet")
        comparison = gjr_holdout_frame(result)
        if not comparison.empty:
            _with_attrs(comparison, result, "paired GJR-GARCH holdout scores").to_parquet(
                directory / "gjr_holdout.parquet")
        (directory / "latest_forecasts.json").write_bytes(latest_forecast_json(result))
        if result.regimes is not None:
            _with_attrs(regime_probabilities_frame(result), result, "causal regime posteriors").to_parquet(
                directory / "regime_probabilities.parquet")
        if result.backtest is not None:
            _with_attrs(equity_frame(result), result, "SIMULATED backtest equity").to_parquet(
                directory / "backtest_equity.parquet")
            _with_attrs(trades_frame(result), result, "SIMULATED backtest trades").to_parquet(
                directory / "backtest_trades.parquet")
    (directory / "manifest.json").write_bytes(manifest_json(result))
    (directory / "report.md").write_bytes(report_md(result))
    if result.is_synthetic:  # run ids encode the data mode (SYN/MKT), so a directory never mixes modes
        (directory / SYNTHETIC_MARKER).write_text(
            "SYNTHETIC DEMO DATA — simulated prices, not real market data.\n"
            f"Run {result.run_id}: every file in this directory was produced from simulated prices labelled "
            f"'{result.ticker}'. Nothing here describes a real security.\n", encoding="utf-8")
    if include_bundle:
        (directory / bundle_filename(result)).write_bytes(bundle_zip(result))
    logger.info("wrote artifacts of run %s (%s analysis) to %s", result.run_id, tier_of(result), directory)
    return directory


__all__ = ["SYNTHETIC_MARKER", "regime_probabilities_frame", "run_directory", "save_run_artifacts"]
