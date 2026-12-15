"""Export files served by ``GET /api/runs/{run_id}/exports/{name}``.

The bytes are produced by :mod:`src.reporting.exports` unchanged (identical to the former
download buttons of the former interface and to the CLI); file names come from ``exports.export_filename`` /
``exports.bundle_filename`` (synthetic runs keep the ``SYNTHETIC_DEMO_DATA_`` prefix).

Which files exist depends on the analysis tier and is decided by the reporting layer
(:func:`src.reporting.exports.available_exports`), so the list in the Notes view is exactly the
content of the ZIP bundle: a full analysis has every model and backtest file; a short-history
analysis the same, without the backtest files when its backtest could not run; a basic analysis
(no model) ``basic_analysis`` (CSV), ``basic_summary`` (JSON) and ``price_summary`` (CSV) plus the
configuration, the manifest and the report. Asking for a file the tier does not have is a 404
with the reporting layer's plain reason (:func:`unavailable_reason`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.api import tiers
from src.api.models import ExportFile
from src.reporting import exports

if TYPE_CHECKING:  # pragma: no cover
    from src.pipeline import ResearchResult

MEDIA_TYPES: dict[str, str] = {"csv": "text/csv", "json": "application/json", "md": "text/markdown",
                               "zip": "application/zip"}
BUNDLE = "bundle"
BUNDLE_DESCRIPTION = ("Every file listed here in one ZIP archive, plus a README.txt that states the data mode and "
                      "describes each file.")
#: Display label and producer of every export base (``predictions`` stands for ``predictions_h{h}``).
LABELS: dict[str, str] = {
    "latest_forecast": "Latest forecast (JSON)",
    "metrics": "Model metrics (CSV)",
    "gjr_holdout": "GJR-GARCH holdout comparison (CSV)",
    "per_fold": "Per-fold results (CSV)",
    "per_year": "Per-year results (CSV)",
    "backtest_trades": "Backtest trades (CSV)",
    "backtest_equity": "Backtest equity (CSV)",
    "backtest_metrics": "Backtest metrics (CSV)",
    "basic_analysis": "Basic analysis, daily values (CSV)",
    "basic_summary": "Basic analysis, latest values (JSON)",
    "price_summary": "Price history summary (CSV)",
    "config": "Configuration (JSON)",
    "manifest": "Experiment manifest (JSON)",
    "report": "Research report (Markdown)",
}
PRODUCERS: dict[str, Callable[["ResearchResult"], bytes]] = {
    "latest_forecast": exports.latest_forecast_json,
    "metrics": exports.metrics_csv,
    "gjr_holdout": exports.gjr_holdout_csv,
    "per_fold": exports.per_fold_csv,
    "per_year": exports.per_year_csv,
    "backtest_trades": exports.trades_csv,
    "backtest_equity": exports.equity_csv,
    "backtest_metrics": exports.backtest_metrics_csv,
    "basic_analysis": exports.basic_analysis_csv,
    "basic_summary": exports.basic_summary_json,
    "price_summary": exports.price_summary_csv,
    "config": exports.config_json,
    "manifest": exports.manifest_json,
    "report": exports.report_md,
}
#: Export names of the three tiers that need a model, the backtest, or a basic analysis.
MODEL_EXPORTS: tuple[str, ...] = ("gjr_holdout", "latest_forecast", "metrics", "per_fold", "per_year")
BACKTEST_EXPORTS: tuple[str, ...] = ("backtest_trades", "backtest_equity", "backtest_metrics")
BASIC_EXPORTS: tuple[str, ...] = ("basic_analysis", "basic_summary", "price_summary")


@dataclass(frozen=True)
class ExportSpec:
    """One export: API name, label, file base name, extension, producer and description."""

    name: str
    label: str
    base: str
    ext: str
    producer: Callable[["ResearchResult"], bytes]
    help: str


def _predictions_horizon(base: str) -> int | None:
    if base.startswith("predictions_h") and base[len("predictions_h"):].isdigit():
        return int(base[len("predictions_h"):])
    return None


def export_specs(result: "ResearchResult") -> list[ExportSpec]:
    """Every single-file export this run has, in bundle order (bytes are produced only on request)."""
    d = exports.FILE_DESCRIPTIONS
    specs: list[ExportSpec] = []
    for base, ext, _ in exports.available_exports(result):
        h = _predictions_horizon(base)
        if h is not None:
            specs.append(ExportSpec(base, f"Predictions, h = {h} (CSV)", base, ext,
                                    lambda r, h=h: exports.predictions_csv(r, h),
                                    f"{d['predictions']} For the {h}-session horizon."))
        else:
            specs.append(ExportSpec(base, LABELS.get(base, base), base, ext, PRODUCERS[base],
                                    _sentence_case(d.get(base, ""))))
    return specs


def unavailable_reason(result: "ResearchResult", name: str) -> str | None:
    """Plain reason why ``name`` (an export of some tier) is missing from this run, or ``None`` when
    it is available or is not an export of any tier (then the caller answers "unknown export")."""
    if name in export_names(result):
        return None
    missing = exports.unavailable_exports(result)
    key = "predictions" if _predictions_horizon(name) is not None else name
    if key in missing:
        return missing[key]
    if key == "predictions" and tiers.has_model(result):
        return None  # a horizon that was not computed: an unknown export, not a tier question
    if key in MODEL_EXPORTS + BACKTEST_EXPORTS + BASIC_EXPORTS + ("predictions",):
        need = "backtest" if key in BACKTEST_EXPORTS else "model"
        return tiers.missing_reason(result, need)
    return None


def _sentence_case(text: str) -> str:
    """UI copy of an export description: the one emphasised word ("LATEST") in sentence case. The
    exported files keep the original wording."""
    return text.replace("The LATEST ", "The latest ")


def export_url(result: "ResearchResult", name: str) -> str:
    return f"/api/runs/{result.run_id}/exports/{name}"


def export_files(result: "ResearchResult") -> tuple[list[ExportFile], ExportFile]:
    """``(files, bundle)`` metadata for the Notes view."""
    files = [ExportFile(name=s.name, label=s.label, filename=exports.export_filename(result, s.base, s.ext),
                        media_type=MEDIA_TYPES[s.ext], url=export_url(result, s.name), description=s.help)
             for s in export_specs(result)]
    bundle = ExportFile(name=BUNDLE, label="Everything (ZIP bundle with README)",
                        filename=exports.bundle_filename(result), media_type=MEDIA_TYPES["zip"],
                        url=export_url(result, BUNDLE), description=BUNDLE_DESCRIPTION)
    return files, bundle


def export_names(result: "ResearchResult") -> list[str]:
    return [s.name for s in export_specs(result)] + [BUNDLE]


def export_meta(result: "ResearchResult", name: str) -> tuple[str, str]:
    """``(filename, media_type)`` of export ``name`` without producing it; ``KeyError`` if unknown."""
    if name == BUNDLE:
        return exports.bundle_filename(result), MEDIA_TYPES["zip"]
    for spec in export_specs(result):
        if spec.name == name:
            return exports.export_filename(result, spec.base, spec.ext), MEDIA_TYPES[spec.ext]
    raise KeyError(name)


def export_bytes(result: "ResearchResult", name: str) -> tuple[bytes, str, str]:
    """``(data, filename, media_type)`` of export ``name``; ``KeyError`` for an unknown name."""
    if name == BUNDLE:
        return exports.bundle_zip(result), exports.bundle_filename(result), MEDIA_TYPES["zip"]
    for spec in export_specs(result):
        if spec.name == name:
            return spec.producer(result), exports.export_filename(result, spec.base, spec.ext), MEDIA_TYPES[spec.ext]
    raise KeyError(name)


__all__ = ["BACKTEST_EXPORTS", "BASIC_EXPORTS", "BUNDLE", "BUNDLE_DESCRIPTION", "ExportSpec", "LABELS",
           "MEDIA_TYPES", "MODEL_EXPORTS", "PRODUCERS", "export_bytes", "export_files", "export_meta", "export_names",
           "export_specs", "export_url", "unavailable_reason"]
