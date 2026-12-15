"""View payloads (``GET /api/runs/{run_id}/<view>``) built from a ResearchResult.

Ported from the six tabs of the former interface: every table, fact, note,
callout, caption, verdict sentence and warning they showed is here, as typed data. Numbers
come from the pipeline and :mod:`src.reporting` unchanged:

* tables carry RAW values (decimals stay decimals, percent-unit values stay percent units, nothing
  is rounded) plus :class:`~src.api.models.Column` metadata saying how to display them;
* display strings that :mod:`src.reporting` already formats (overview cards, verdict sentences,
  findings, research notes) are passed through unchanged;
* negative results are never dropped: callouts, warnings and verdicts are kept even when they
  are unfavourable to the ML model.

Badges map to provenance: OBSERVED -> observed, FORECAST -> forecast, OUT-OF-SAMPLE ->
out_of_sample, MODEL PROBABILITY -> model_probability, SIMULATED -> simulated, RETROSPECTIVE ->
retrospective, WARNING -> warning.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.api import downloads, forms, tiers
from src.api.charts import DEFAULT_HEIGHTS, STRATEGIES, strategy_labels
from src.api.glossary import GLOSSARY, define, plain_help
from src.api.models import (
    BacktestCharts,
    BacktestPeriod,
    BacktestView,
    CachedRun,
    Card,
    ChartRef,
    Column,
    ComparisonVerdict,
    DataNotes,
    DevelopmentSection,
    DocLink,
    Fact,
    FoldsSection,
    ForecastsCharts,
    ForecastsView,
    ForecastTarget,
    GlanceView,
    GlossaryEntry,
    HoldoutSection,
    ImportanceCharts,
    ImportanceView,
    IntervalsSection,
    LatestForecastPanel,
    LeadingFeature,
    ManifestSection,
    Message,
    MetricDefinition,
    ModelSection,
    NotesView,
    Option,
    OverviewCharts,
    OverviewView,
    RegimeCurrent,
    RegimesCharts,
    RegimeState,
    RegimeStateProbability,
    RegimesView,
    ResearchNote,
    RunHeader,
    RunsIndex,
    StatusStrip,
    Table,
    TradeLog,
    WarningGroup,
    YearsSection,
)
from src.api.tables import col, frame_rows, integer, iso_date, jsonable, make_table, note_key, num
from src.backtesting.risk import METRIC_LABELS
from src.config import TIER_LABELS, TRADING_DAYS
from src.evaluation.importance import importance_caveats
from src.features.engineering import FEATURE_SPECS
from src.models.ml import MODEL_DESCRIPTIONS, MODEL_LABELS
from src.regimes.gmm import REGIME_METHOD_SUMMARY, current_consistency_note
from src.regimes.labeling import REGIME_DISCLAIMER, RETROSPECTIVE_LABEL, format_state
from src.reporting import narrative
from src.reporting import summary as rsummary
from src.reporting.glance import build_glance
from src.reporting.markdown import (
    NA,
    SIMULATED_PRICE_UNITS,
    as_float,
    describe_change,
    fmt_date,
    fmt_int,
    fmt_num,
    fmt_p,
    fmt_pct,
    fmt_pp,
    fmt_range,
    fmt_vol,
)
from src.settings import PROJECT_ROOT
from src.visualization.charts import state_id as parse_state

if TYPE_CHECKING:  # pragma: no cover
    from src.api.jobs import ResultCache, RunRecord
    from src.backtesting.comparison import StrategyComparison
    from src.evaluation.coverage import IntervalDiagnostics
    from src.pipeline import ResearchResult
    from src.reporting.summary import BaselineComparison
    from src.settings import Settings

logger = logging.getLogger(__name__)

VIEW_NAMES: tuple[str, ...] = ("overview", "forecasts", "regimes", "importance", "backtest", "notes")
BADGE_PROVENANCE: dict[str, str] = {
    "OBSERVED": "observed",
    "FORECAST": "forecast",
    "OUT-OF-SAMPLE": "out_of_sample",
    "MODEL PROBABILITY": "model_probability",
    "SIMULATED": "simulated",
    "RETROSPECTIVE": "retrospective",
    "WARNING": "warning",
}
#: Sentence-case display strings of the synthetic-data labels (UI text only; data exports, CSV/JSON
#: headers and the manifest keep "SYNTHETIC DEMO DATA", the label the specification requires).
DATA_MODE_SYNTHETIC_DISPLAY = "Synthetic demo data"
SYNTHETIC_BANNER_DISPLAY = "Synthetic demo data: simulated prices, not real market data"
MODEL_NAMES: dict[str, str] = {"ml": "ML model", "hist": "Historical volatility", "ewma": "EWMA"}
SEGMENT_NAMES: dict[str, str] = {"dev": "Development", "holdout": "Holdout", "mixed": "Mixed (straddles holdout start)"}
QLIKE_CONVENTION = (
    "QLIKE is computed on the variance scale: mean of y²/p² − ln(y²/p²) − 1, with y the realised and p the "
    "forecast annualised volatility. It is 0 for a perfect forecast and penalises under-predicting risk more "
    "than over-predicting it. Lower is better. MAE and RMSE are shown in volatility points (percentage points "
    "of annualised volatility: 6.5 means 0.065 in decimal units)."
)
COVERAGE_EXPLANATION = (
    "Why realised coverage can differ from the nominal level. Consecutive targets overlap: rows t and t+1 share "
    "h−1 daily returns. Volatility also clusters. So interval hits are strongly autocorrelated, and the effective "
    "sample is far smaller than n. The calibration errors also come from an earlier period than the forecasts, "
    "and markets change. The nominal level is a design target, not a guarantee."
)
COVERAGE_GAP_HELP = (
    "Realised minus nominal coverage. Positive: outcomes fell inside the intervals more often than intended "
    "(intervals too wide); negative: less often (too narrow). Neither direction is a gain; both are calibration "
    "errors, and 0 is the target."
)
TARGET_FORMULA = "σ(t, h) = √[ (252 / h) × Σ r(t+i)² for i = 1…h ],   r(t) = ln( P(t) / P(t−1) )"
UNITS_NOTE = ("Volatility values are annualised decimals (0.20 = 20 % a year, 252-session convention) and are "
              "displayed as percentages; no mean is subtracted.")
LATEST_FORECAST_NOTE = ("This forecast comes from a separate fit at the last session. It is never part of the "
                        "historical out-of-sample evaluation or the backtest.")
IMPORTANCE_AUDIT_NOTE = (
    "This importance audit runs on the final holdout after every modelling choice was fixed. It is not used to "
    "select features or tune the model; using it that way would turn the holdout into development data."
)
ERROR_BAR_NOTE = ("Error bars show ±1 standard deviation across the random block permutations only; they do not "
                  "measure the sampling uncertainty of the evaluation period.")
TOP_DEFINITIONS = 5
EXPOSURE_NOTE = ("Lower average exposure mechanically lowers volatility and drawdowns. So a smaller drawdown than "
                 "the always-invested benchmark does not show forecasting skill. The fair comparison is between the two "
                 "volatility-targeting rules on the same dates, and how close each stays to the target.")
GROSS_NET_METRICS: tuple[str, ...] = ("cumulative_return", "cagr", "sharpe", "max_drawdown", "total_costs", "n_trades")
METRIC_TERMS: dict[str, str] = {
    "sharpe": "Sharpe ratio", "sortino": "Sortino ratio", "calmar": "Calmar ratio", "max_drawdown": "Drawdown",
    "var_95": "VaR", "es_95": "Expected shortfall", "turnover_annual": "Turnover",
}
DOCS: tuple[tuple[str, str], ...] = (
    ("docs/methodology.md", "Methodology: target, features, walk-forward protocol, leakage controls, evaluation."),
    ("docs/model_card.md", "Model card: intended use, limitations, single-stock selection bias, backtest vs live gap."),
    ("docs/architecture.md", "Architecture and module contracts."),
    ("README.md", "Local setup, tests and deployment."),
)


# ---------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------
def provenance(badge: str) -> str:
    return BADGE_PROVENANCE.get(str(badge).upper(), "warning")


def observed_or_simulated(result: "ResearchResult") -> str:
    return "simulated" if result.is_synthetic else "observed"


def chart_ref(chart_id: str, title: str, alt: str, subtitle: str | None = None, provenance_: str | None = None,
              params: dict[str, Any] | None = None, display: list[str] | None = None) -> ChartRef:
    return ChartRef(id=chart_id, title=title, subtitle=subtitle, provenance=provenance_, params=dict(params or {}),
                    display=list(display or []), height=DEFAULT_HEIGHTS.get(chart_id), alt=alt)


def _segment_name(value: Any) -> str:
    return SEGMENT_NAMES.get(str(value), str(value))


def _metric_help(metric: str) -> str | None:
    term = METRIC_TERMS.get(metric)
    lead = METRIC_HELP_LEADS.get(metric)
    if term:
        return plain_help(term, lead=lead)
    return lead


def unique(items: Iterable[Any]) -> list[str]:
    """``items`` as strings with exact repeats removed (first occurrence kept, order preserved)."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = str(item)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def data_mode_display(is_synthetic: bool) -> str:
    """Sentence-case data-mode text for the UI. Exports and the manifest keep the required label
    ``"SYNTHETIC DEMO DATA"`` (:data:`src.reporting.summary.DATA_MODE_SYNTHETIC`)."""
    return DATA_MODE_SYNTHETIC_DISPLAY if is_synthetic else rsummary.DATA_MODE_MARKET


def synthetic_banner(result: "ResearchResult") -> str | None:
    if not result.is_synthetic:
        return None
    return (f"{SYNTHETIC_BANNER_DISPLAY}. Every number, chart and export of this run comes from a simulator "
            f"seeded with {result.config.data.synthetic_seed}; the label '{result.ticker}' does not refer to the "
            "real security.")


def auto_table(table_id: str, frame: pd.DataFrame | None, labels: dict[str, str] | None = None,
               overrides: dict[str, dict[str, Any]] | None = None, title: str | None = None,
               caption: str | None = None, provenance_: str | None = None) -> Table:
    """A table of every column of ``frame`` with kinds inferred from the dtypes (values unchanged)."""
    labels = labels or {}
    overrides = overrides or {}
    columns: list[Column] = []
    if frame is not None:
        for name in frame.columns:
            key = str(name)
            series = frame[name]
            if pd.api.types.is_bool_dtype(series):
                kind, digits = "bool", None
            elif pd.api.types.is_datetime64_any_dtype(series):
                kind, digits = "date", None
            elif pd.api.types.is_integer_dtype(series):
                kind, digits = "int", None
            elif pd.api.types.is_float_dtype(series):
                kind, digits = "number", 4
            else:
                kind, digits = "text", None
            spec: dict[str, Any] = {"kind": kind, "digits": digits}
            spec.update(overrides.get(key, {}))
            columns.append(col(key, labels.get(key, key.replace("_", " ").capitalize()), **spec))
    rows = frame_rows(frame)
    for row in rows:
        for key, value in list(row.items()):
            if isinstance(value, (dict, list)):
                row[key] = json.dumps(value, default=str)
    return make_table(table_id, columns, rows, title=title, caption=caption, provenance=provenance_)


# ---------------------------------------------------------------------------------------
# Run header and runs index
# ---------------------------------------------------------------------------------------
def status_strip(result: "ResearchResult") -> StatusStrip:
    """:func:`src.reporting.summary.status_strip` with the data mode as sentence-case display text.

    It carries the analysis tier and the provider's listing currency, exchange and instrument type
    (filled from the result if the reporting layer left them out). A basic analysis has no model:
    its training-cutoff, calibration and holdout fields are null.
    """
    raw = rsummary.status_strip(result)
    values = {k: raw.get(k) for k in StatusStrip.model_fields}
    values["data_mode"] = data_mode_display(bool(result.is_synthetic))
    meta = result.data_meta
    fallback = {"tier": tiers.tier_of(result), "tier_label": tiers.tier_info(result).label,
                "currency": getattr(meta, "currency", None), "exchange": getattr(meta, "exchange", None),
                "instrument_type": getattr(meta, "instrument_type", None), "model_label": tiers.model_label(result)}
    for key, value in fallback.items():
        if key not in raw:
            values[key] = value
    return StatusStrip.model_validate(values)


def run_header(record: "RunRecord") -> RunHeader:
    result = record.result
    return RunHeader(
        run_id=result.run_id,
        is_synthetic=bool(result.is_synthetic),
        synthetic_banner=synthetic_banner(result),
        status=status_strip(result),
        horizons=tiers.computed_horizons(result),
        selected_horizon=int(result.config.horizon),
        inputs=forms.config_to_inputs(result.config),
        messages=list(record.messages),
        timings=dict(result.timings or {}),
        tier=tiers.tier_info(result),
        available_views=tiers.available_views(result),
    )


HISTORY_COLUMNS: list[Column] = [
    col("run_id", "Run", "text"),
    col("created_at", "Created (UTC)", "text"),
    col("ticker", "Ticker", "text"),
    col("data_mode", "Data mode", "text"),
    col("horizon", "Horizon (sessions)", "int"),
    col("model", "Model", "text"),
    col("tier", "Analysis tier", "text", help=plain_help("Analysis tier")),
    col("currency", "Listing currency", "text", help=plain_help("Listing currency")),
    col("holdout_qlike_ml", "Holdout QLIKE, ML", "number", 4, better="lower", help=plain_help("QLIKE")),
    col("holdout_qlike_hist", "Holdout QLIKE, historical volatility", "number", 4, better="lower"),
    col("holdout_qlike_ewma", "Holdout QLIKE, EWMA", "number", 4, better="lower"),
    col("verdict_vs_hist", "Verdict vs historical volatility", "text"),
    col("verdict_vs_ewma", "Verdict vs EWMA", "text"),
    col("first_date", "First session", "date"),
    col("last_date", "Last session", "date"),
    col("config_hash", "Configuration hash", "text"),
    col("data_snapshot_sha256", "Data snapshot SHA-256", "text"),
    col("in_memory", "Can be opened", "bool",
        help="Only the most recent results are kept in memory; older runs are listed for reference only."),
]


def _cache_size(cache: "ResultCache | None") -> int:
    from src.api.jobs import MAX_CACHED_RESULTS

    return int(cache.max_size) if cache is not None else MAX_CACHED_RESULTS


def history_columns(max_size: int) -> list[Column]:
    """:data:`HISTORY_COLUMNS` with the in-memory limit spelled out in the "Can be opened" help."""
    return [c.model_copy(update={"help": (f"Only the {max_size} most recently used results are kept in memory; "
                                          "older runs are listed for reference only.")})
            if c.key == "in_memory" else c for c in HISTORY_COLUMNS]


def history_tier_cells(row: dict[str, Any]) -> dict[str, Any]:
    """The tier and currency cells of a history row, as readers see them elsewhere.

    ``tier`` (a code in the store; rows recorded before the tiers existed are full analyses) becomes
    its label ("Short-history analysis", ...) and ``tier_code`` keeps the code. ``currency`` is the
    provider's code as reported, "simulated price units" for synthetic runs and "not reported" when
    the provider gave none.
    """
    code = str(row.get("tier") or "full")
    synthetic = "SYNTHETIC" in str(row.get("data_mode") or "").upper()
    currency = row.get("currency")
    if synthetic:
        currency_cell = SIMULATED_PRICE_UNITS
    elif isinstance(currency, str) and currency.strip():
        currency_cell = currency.strip()
    else:
        currency_cell = "not reported"
    return {"tier": TIER_LABELS.get(code, code), "tier_code": code, "currency": currency_cell}


ARTIFACT_DIR_PLACEHOLDER = "<AQRT_ARTIFACT_DIR>"


def display_path(path: Path, placeholder: str = ARTIFACT_DIR_PLACEHOLDER) -> str:
    """A server path as visitors may see it: relative to the project (``artifacts/<run_id>``), or
    ``<placeholder>/<last part>`` when it lies elsewhere. Never the absolute path, which would show
    the server's user name and folder layout."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return f"{placeholder}/{Path(path).name}"


def history_table(settings: "Settings", cache: "ResultCache | None" = None, limit: int = 50,
                  table_id: str = "history") -> Table:
    """Runs of the SQLite experiment store, newest first (the tier and currency of every run shown).
    The caption names the store by :func:`display_path`, never by its absolute path."""
    open_ids = {r.result.run_id for r in cache.records()} if cache is not None else set()
    size = _cache_size(cache)
    columns = history_columns(size)
    store_name = display_path(settings.experiment_db)
    caption_store = (f"Runs recorded in {store_name}, newest first. The data mode column tells market "
                     "and synthetic runs apart. The analysis tier column says how deep each run could go: a "
                     "short-history analysis has fewer test points, so its holdout scores and verdicts are less "
                     "reliable, and a basic analysis has no model, so its model columns are empty. "
                     f"The server keeps at most {size} results in memory. Older runs "
                     "listed here can no longer be opened in the browser; their files are in the artifacts "
                     "directory.")
    try:
        from src.reporting.store import ExperimentStore

        runs = ExperimentStore(settings.experiment_db).list_runs(limit=limit)
    except Exception as exc:  # noqa: BLE001 - the store is optional
        logger.warning("could not read the experiment store %s: %s", settings.experiment_db, exc)
        note = f" ({type(exc).__name__}: {exc})" if getattr(settings, "error_details", False) else ""
        return make_table(table_id, columns, [], title="Recent runs", caption=(
            f"The experiment store {store_name} could not be read{note}."))
    rows = frame_rows(runs)
    for row in rows:
        row["in_memory"] = row.get("run_id") in open_ids
        row.update(history_tier_cells(row))
    caption = caption_store if rows else "No runs are recorded in the experiment store yet. " + caption_store
    return make_table(table_id, columns, rows, title="Recent runs", caption=caption)


def runs_index(cache: "ResultCache", settings: "Settings") -> RunsIndex:
    active = cache.active()
    cached = []
    for record in reversed(cache.records()):
        result = record.result
        cached.append(CachedRun(
            run_id=result.run_id, cache_key=record.key, ticker=result.ticker, mode=result.config.data.mode,
            horizon=int(result.config.horizon), model_label=tiers.model_label(result),
            created_at=str(result.created_at), active=active is not None and active.key == record.key,
        ))
    return RunsIndex(active_run_id=None if active is None else active.result.run_id, cached=cached,
                     history=history_table(settings, cache))


# ---------------------------------------------------------------------------------------
# Development / holdout helpers (ported from the former forecasts tab)
# ---------------------------------------------------------------------------------------
def dev_holdout_flips(result: "ResearchResult", h: int) -> list[tuple["BaselineComparison", "BaselineComparison"]]:
    """``(development, holdout)`` comparisons whose QLIKE change has opposite signs (per baseline)."""
    hold = {c.baseline: c for c in rsummary.baseline_comparisons(result, h, "holdout")}
    dev = {c.baseline: c for c in rsummary.baseline_comparisons(result, h, "dev")}
    out = []
    for base, hc in hold.items():
        dc = dev.get(base)
        if dc is None or hc.improvement_pct is None or dc.improvement_pct is None:
            continue
        if hc.improvement_pct == 0 or dc.improvement_pct == 0:
            continue
        if (hc.improvement_pct > 0) != (dc.improvement_pct > 0):
            out.append((dc, hc))
    return out


def flip_warning(flips: list[tuple["BaselineComparison", "BaselineComparison"]]) -> str | None:
    """Plain-language warning that the development and holdout comparisons point in opposite directions."""
    if not flips:
        return None
    parts = [f"against the {hc.baseline_label} baseline, the model's forecast error score (QLIKE) was "
             f"{describe_change(dc.improvement_pct)} in the development period (p = {fmt_p(dc.pvalue)}) but "
             f"{describe_change(hc.improvement_pct)} in the final test period (holdout, p = {fmt_p(hc.pvalue)})"
             for dc, hc in flips]
    text = "; ".join(parts)
    return ("The result flipped between the two test periods. " + text[:1].upper() + text[1:]
            + ". Neither period alone shows a stable advantage.")


def card_flip_warning(result: "ResearchResult") -> str | None:
    if not tiers.has_model(result):
        return None
    text = flip_warning(dev_holdout_flips(result, int(result.config.horizon)))
    if text is None:
        return None
    return (f"Read the out-of-sample result with care (next {int(result.config.horizon)} trading days). {text} "
            "Details are in Forecasts.")


def holdout_callout(comps: list["BaselineComparison"]) -> tuple[str, str] | None:
    """The plain-language callout above the holdout tables (see the former forecasts tab)."""
    evaluable = [c for c in comps if c.n > 0]
    worse = [c for c in evaluable if c.ml_worse or c.verdict == "worse"]
    if worse:
        return "warning", ("In the final test period (holdout) the model did worse than " + "; ".join(
            f"the {c.baseline_label} baseline ({c.sentence()})" for c in worse) + ".")
    if evaluable and not any(c.verdict == "better" for c in evaluable):
        return "info", ("No clear advantage for the model in the final test period (holdout). No comparison passed "
                        "the significance test in its favour (approximate Diebold-Mariano p < 0.05), so the data "
                        "cannot tell it apart from the simple baselines.")
    return None


def short_caveat(result: "ResearchResult") -> str | None:
    """The short-history caveat ("less reliable: fewer test points", with this run's numbers) for a
    short-history analysis; ``None`` otherwise (full analyses are unchanged)."""
    return rsummary.short_history_caveat(result) if tiers.tier_of(result) == "short" else None


def holdout_message(result: "ResearchResult", h: int) -> Message:
    comps = rsummary.baseline_comparisons(result, h, "holdout")
    callout = holdout_callout(comps)
    flip = flip_warning(dev_holdout_flips(result, h))
    extra = [flip] if flip else []
    caveat = short_caveat(result)
    if caveat:
        extra.append(caveat)
    if callout is not None:
        kind, text = callout
        return Message(kind=kind, text=text, extra=extra)
    evaluable = [c for c in comps if c.n > 0]
    if not evaluable:
        return Message(kind="warning", text=("The final test period (holdout) has no forecasts that can be scored, so "
                                             "the model cannot be compared with the baselines."), extra=extra)
    text = ("In the final test period (holdout) the model's forecast error score (QLIKE) was not higher than any "
            "baseline, and at least one comparison passed the significance test (verdict “better”, approximate "
            "Diebold-Mariano p < 0.05): "
            + "; ".join(f"the {c.baseline_label} baseline ({c.sentence()})" for c in evaluable)
            + ". This is evidence, not proof.")
    return Message(kind="warning" if flip else "success", text=text, extra=extra)


def verdicts(result: "ResearchResult", h: int, segment: str) -> list[ComparisonVerdict]:
    return [ComparisonVerdict(baseline=c.baseline, baseline_label=c.baseline_label, improvement_pct=c.improvement_pct,
                              pvalue=c.pvalue, verdict=c.verdict, n=int(c.n), start=iso_date(c.start),
                              end=iso_date(c.end), sentence=c.sentence())
            for c in rsummary.baseline_comparisons(result, h, segment)]


IMPROVEMENT_HELP = ("Relative change of the ML model's mean loss versus the baseline: 100 × (baseline − ML) ÷ "
                    "baseline. Positive = ML lower (better); negative = ML higher (worse).")


def loss_table(table_id: str, losses: pd.DataFrame, title: str, provenance_: str = "out_of_sample") -> Table:
    """ML / baseline losses on one segment (MAE and RMSE in annualised-volatility units, QLIKE, n, dates)."""
    columns = [
        col("model", "Model", "text"),
        col("mae", "MAE", "vol", 2, better="lower",
            help=plain_help("MAE", lead="In percentage points of annualised volatility.")),
        col("rmse", "RMSE", "vol", 2, better="lower", help=plain_help("RMSE")),
        col("qlike", "QLIKE", "number", 4, better="lower", help=plain_help("QLIKE")),
        col("n", "Forecasts", "int"),
        col("start", "First forecast", "date"),
        col("end", "Last forecast", "date"),
    ]
    rows = []
    for model in ("ml", "hist", "ewma"):
        if model not in losses.index:
            continue
        r = losses.loc[model]
        rows.append({"model": MODEL_NAMES[model], "model_key": model, "mae": r.get("MAE"), "rmse": r.get("RMSE"),
                     "qlike": r.get("QLIKE"), "n": integer(r.get("n")) or 0, "start": iso_date(r.get("start")),
                     "end": iso_date(r.get("end"))})
    return make_table(table_id, columns, rows, title=title, provenance=provenance_)


def comparison_table(table_id: str, cmp: pd.DataFrame, title: str) -> Table:
    """ML versus each baseline: QLIKE of both, relative improvements, DM p-value and verdict."""
    columns = [
        col("comparison", "Comparison", "text"),
        col("ml_qlike", "QLIKE, ML", "number", 4, better="lower"),
        col("baseline_qlike", "QLIKE, baseline", "number", 4, better="lower"),
        col("qlike_improvement_pct", "QLIKE improvement", "percent_value", 1, signed=True, better="higher",
            help=IMPROVEMENT_HELP),
        col("mae_improvement_pct", "MAE improvement", "percent_value", 1, signed=True, better="higher",
            help=IMPROVEMENT_HELP),
        col("rmse_improvement_pct", "RMSE improvement", "percent_value", 1, signed=True, better="higher",
            help=IMPROVEMENT_HELP),
        col("dm_pvalue_qlike", "DM p-value", "pvalue", help=plain_help("Diebold-Mariano test")),
        col("verdict", "Verdict", "text",
            help="“better” or “worse” only if p < 0.05; otherwise “no clear difference”."),
        col("n", "Forecasts", "int"),
    ]
    rows = []
    for base in ("hist", "ewma"):
        key = f"ml vs {base}"
        if key not in cmp.index:
            continue
        r = cmp.loc[key]
        rows.append({"comparison": f"ML vs {rsummary.BASELINE_LABELS[base]}", "baseline_key": base,
                     "ml_qlike": r.get("ml_qlike"), "baseline_qlike": r.get("baseline_qlike"),
                     "qlike_improvement_pct": r.get("qlike_improvement_pct"),
                     "mae_improvement_pct": r.get("mae_improvement_pct"),
                     "rmse_improvement_pct": r.get("rmse_improvement_pct"),
                     "dm_pvalue_qlike": r.get("dm_pvalue_qlike"), "verdict": str(r.get("verdict", NA)),
                     "n": integer(r.get("n"))})
    return make_table(table_id, columns, rows, title=title, provenance="out_of_sample", caption=(
        "Improvement = relative difference in mean loss versus the baseline; positive means the ML model was better. "
        "Verdict is “better” or “worse” only when the approximate Diebold-Mariano p < 0.05."))


def fold_table(per_fold: pd.DataFrame | None) -> Table:
    columns = [col("fold", "Fold", "text"), col("segment", "Segment", "text"), col("start", "First forecast", "date"),
               col("end", "Last forecast", "date"), col("n", "Forecasts", "int")]
    for metric, kind, digits in (("qlike", "number", 4), ("mae", "vol", 2), ("rmse", "vol", 2)):
        for model in ("ml", "hist", "ewma"):
            columns.append(col(f"{metric}_{model}", f"{metric.upper()}, {MODEL_NAMES[model]}", kind, digits,
                               better="lower"))
    for base in ("hist", "ewma"):
        columns.append(col(f"ml_vs_{base}_pct", f"QLIKE improvement vs {rsummary.BASELINE_LABELS[base]}",
                           "percent_value", 1, signed=True, better="higher",
                           help="Positive = ML lower (better) QLIKE than this baseline; negative = ML worse."))
    rows = []
    if per_fold is not None and not per_fold.empty:
        present = set(per_fold.columns)
        for fold, r in per_fold.iterrows():
            row = {"fold": str(fold), "segment": _segment_name(r.get("segment")), "start": iso_date(r.get("start")),
                   "end": iso_date(r.get("end")), "n": integer(r.get("n"))}
            for c in columns[5:]:
                if c.key in present:
                    row[c.key] = r.get(c.key)
            rows.append(row)
        columns = columns[:5] + [c for c in columns[5:] if c.key in present]
    return make_table("folds", columns, rows, title="Per-fold results", provenance="out_of_sample", caption=(
        "D1…Dk are development folds (optimistic if used for tuning), H the final holdout. MAE and RMSE are in "
        "percentage points of annualised volatility."))


def year_table(per_year: pd.DataFrame | None) -> Table:
    columns = [col("year", "Year", "text"), col("segment", "Segment", "text"), col("start", "First forecast", "date"),
               col("end", "Last forecast", "date"), col("n", "Forecasts", "int"),
               col("qlike_ml", "QLIKE, ML model", "number", 4, better="lower"),
               col("qlike_hist", "QLIKE, historical volatility", "number", 4, better="lower"),
               col("qlike_ewma", "QLIKE, EWMA", "number", 4, better="lower"),
               col("best_baseline", "Better baseline (ex post)", "text"),
               col("ml_vs_best_baseline_pct", "QLIKE improvement vs better baseline", "percent_value", 1, signed=True,
                   better="higher",
                   help="Positive = ML lower (better) QLIKE than the better baseline of that year; negative = worse.")]
    rows = []
    if per_year is not None and not per_year.empty:
        for year, r in per_year.iterrows():
            rows.append({"year": str(year), "segment": _segment_name(r.get("segment")), "start": iso_date(r.get("start")),
                         "end": iso_date(r.get("end")), "n": integer(r.get("n")), "qlike_ml": r.get("qlike_ml"),
                         "qlike_hist": r.get("qlike_hist"), "qlike_ewma": r.get("qlike_ewma"),
                         "best_baseline": MODEL_NAMES.get(str(r.get("best_baseline")), str(r.get("best_baseline"))),
                         "ml_vs_best_baseline_pct": r.get("ml_vs_best_baseline_pct")})
    return make_table("years", columns, rows, title="Per-year results", provenance="out_of_sample", caption=(
        "The better baseline is chosen separately for each year or fold (ex post), which is a demanding comparison; "
        "single years contain few independent observations and are noisy."))


def interval_facts(diag: "IntervalDiagnostics", name: str) -> list[Fact]:
    real = as_float(diag.realized_coverage)
    nominal = as_float(diag.nominal)
    return [
        Fact(label="Segment", value=name, provenance="out_of_sample"),
        Fact(label="Nominal coverage", value=fmt_pct(nominal, 0), raw=nominal),
        Fact(label="Realised coverage", value=fmt_pct(real), raw=real, provenance="out_of_sample",
             help=plain_help("Coverage"), tone="warning" if real is not None and nominal is not None
             and abs(real - nominal) > rsummary.COVERAGE_WARNING_GAP else "neutral"),
        Fact(label="Realised − nominal", value=fmt_pp(None if real is None or nominal is None else real - nominal),
             raw=None if real is None or nominal is None else real - nominal),
        Fact(label="Average width", value=fmt_vol(diag.avg_width), raw=num(diag.avg_width),
             sub="of annualised volatility"),
        Fact(label="Forecasts", value=fmt_int(diag.n), raw=integer(diag.n)),
        Fact(label="Dates", value=fmt_range(diag.start, diag.end)),
    ]


def coverage_fold_table(parts: list[pd.DataFrame | None]) -> Table:
    columns = [col("fold", "Fold", "text"), col("segment", "Segment", "text"), col("start", "First forecast", "date"),
               col("end", "Last forecast", "date"), col("n", "Forecasts", "int"),
               col("nominal", "Nominal", "fraction_pct", 0), col("realized_coverage", "Realised coverage", "fraction_pct", 1),
               col("coverage_minus_nominal", "Realised − nominal (percentage points)", "fraction_pct", 1,
                   help=COVERAGE_GAP_HELP),
               col("avg_width", "Average width", "vol", 1)]
    rows = []
    for part in parts:
        if part is None or part.empty:
            continue
        for fold, r in part.iterrows():
            rows.append({"fold": str(fold), "segment": _segment_name(r.get("segment")), "start": iso_date(r.get("start")),
                         "end": iso_date(r.get("end")), "n": integer(r.get("n")), "nominal": r.get("nominal"),
                         "realized_coverage": r.get("realized_coverage"),
                         "coverage_minus_nominal": r.get("coverage_minus_nominal"), "avg_width": r.get("avg_width")})
    return make_table("coverage_by_fold", columns, rows, title="Coverage by fold", provenance="out_of_sample",
                      caption=None if rows else "No fold-level coverage is available.")


def latest_panel(result: "ResearchResult", h: int) -> LatestForecastPanel:
    latest = result.forecasts[h].latest
    hold = result.evaluations[h].holdout_intervals
    cov = fmt_pct(latest.coverage, 0)
    design = getattr(latest, "point_model_training", "all_observable")
    design_text = ("all labels observable at the forecast date; interval from a companion model"
                   if design == "all_observable" else "strict split: the point model never saw the calibration segment")
    model_label = MODEL_LABELS.get(latest.model_name, latest.model_name)
    facts = [
        Fact(label="Point forecast (annualised)", value=fmt_vol(latest.point), raw=num(latest.point),
             sub=f"next {h} trading days", provenance="forecast",
             help=f"{model_label} forecast of realised volatility over the next {h} trading days (sessions)."),
        Fact(label=f"{cov} prediction interval", value=f"{fmt_vol(latest.lower)} – {fmt_vol(latest.upper)}",
             sub=f"range sized from {fmt_int(latest.n_cal)} past forecast errors", provenance="forecast",
             tone="warning" if latest.warnings else "neutral",
             help="Empirical quantiles of past log errors applied to the point forecast; lower bound never negative."),
        Fact(label="Realised holdout coverage", value=fmt_pct(hold.realized_coverage), raw=num(hold.realized_coverage),
             sub=f"of {fmt_int(hold.n)} forecasts; the aim is {cov}", provenance="out_of_sample",
             help=f"Share of holdout outcomes ({fmt_range(hold.start, hold.end)}) inside their intervals. "
                  "Coverage is not guaranteed."),
        Fact(label="Baselines at the same close", value=f"{fmt_vol(latest.hist_vol)} / {fmt_vol(latest.ewma_vol)}",
             sub="historical volatility / EWMA", provenance="forecast"),
        Fact(label="Forecast made at", value=f"the close of {fmt_date(latest.date)}", raw=iso_date(latest.date)),
        Fact(label="Point model trained on",
             value=f"rows {fmt_range(latest.train_start, latest.train_end)} ({fmt_int(latest.n_train)} rows)"),
        Fact(label="Training cutoff", value=fmt_date(latest.train_end), raw=iso_date(latest.train_end),
             sub=f"its label became observable on {fmt_date(latest.train_end_label_date)}"),
        Fact(label="Point-model design", value=design_text),
        Fact(label="Calibration", value=f"{fmt_int(latest.n_cal)} rows, {fmt_range(latest.cal_start, latest.cal_end)}"),
    ]
    cal_end = getattr(latest, "cal_model_train_end", None)
    if cal_end is not None:
        facts.append(Fact(label="Companion (interval) model trained through", value=fmt_date(cal_end),
                          raw=iso_date(cal_end)))
    ratio = as_float(getattr(latest, "recent_error_ratio", None))
    if ratio is not None:
        facts.append(Fact(label="Recent / calibration error ratio", value=f"{ratio:.2f}", raw=ratio,
                          sub="above 1 = recent errors larger"))
    facts.append(Fact(label="Use of this forecast", value="Not part of the evaluation or the backtest",
                      sub=LATEST_FORECAST_NOTE, provenance="forecast"))
    return LatestForecastPanel(
        horizon=h, date=iso_date(latest.date) or "", point=latest.point, lower=latest.lower, upper=latest.upper,
        coverage=latest.coverage, hist_vol=latest.hist_vol, ewma_vol=latest.ewma_vol,
        train_start=iso_date(latest.train_start) or "", train_end=iso_date(latest.train_end) or "",
        train_end_label_date=iso_date(latest.train_end_label_date) or "", cal_start=iso_date(latest.cal_start) or "",
        cal_end=iso_date(latest.cal_end) or "", n_cal=int(latest.n_cal), n_train=int(latest.n_train),
        cal_model_train_end=iso_date(cal_end), point_model_training=str(design),
        point_model_training_label=forms.POINT_MODEL_LABELS.get(str(design), design_text),
        facts=facts, warnings=list(latest.warnings),
    )


def _forecast_alt(result: "ResearchResult", h: int, what: str) -> str:
    latest = result.forecasts[h].latest
    return (f"Line chart of {what} {h}-session volatility forecasts of the ML model against realised volatility "
            f"({'simulated' if result.is_synthetic else 'observed'}), plotted at the forecast date, with the "
            f"{fmt_pct(latest.coverage, 0)} prediction interval as a band and, when shown, the historical-volatility "
            f"and EWMA baselines. The latest forecast, made at the close of {fmt_date(latest.date)}, is a separate "
            f"marker at {fmt_vol(latest.point)} with an interval of {fmt_vol(latest.lower)} to {fmt_vol(latest.upper)}.")


def target_section(h: int) -> ForecastTarget:
    definition = (
        f"At the close of session *t* the model forecasts σ(t, h) for h = {h}: the root-mean-square of the next "
        f"{h} daily log returns of split- and dividend-adjusted closes, annualised with the {TRADING_DAYS}-session "
        "convention (no mean is subtracted). Values are stored as decimals (0.20) and displayed as percentages "
        f"(20%). Every input feature uses data up to the close of *t* only; the last {h} sessions have no observed "
        "target yet, so they are forecast but never used for training or evaluation."
    )
    return ForecastTarget(formula=TARGET_FORMULA, definition_md=definition, units_note=UNITS_NOTE)


SHORT_PROFILE_SUB = ("smaller training, calibration and test windows, no hyper-parameter tuning, and only inputs "
                     "that need at most 60 sessions of history; fewer test points, so less reliable")


def protocol_facts(result: "ResearchResult", h: int) -> list[Fact]:
    """The walk-forward settings the forecasts actually used (the short-history profile's for a
    short-history analysis, which then starts with a fact naming the tier)."""
    m = tiers.effective_config(result).model
    wf = result.forecasts[h]
    tuned = rsummary.was_tuned(result, h)
    lead = []
    if tiers.tier_of(result) == "short":
        lead = [Fact(label="Analysis tier", value=tiers.tier_info(result).label, sub=SHORT_PROFILE_SUB,
                     help=plain_help("Analysis tier"), tone="warning")]
    return lead + [
        Fact(label="Walk-forward refits", value=f"every {m.refit_every} sessions ({len(wf.refits)} refits)",
             raw=int(m.refit_every), help=plain_help("Walk-forward")),
        Fact(label="Minimum training size", value=f"{fmt_int(m.min_train_size)} labelled rows",
             raw=int(m.min_train_size)),
        Fact(label="Calibration segment", value=f"{fmt_int(m.calibration_size)} rows",
             raw=int(m.calibration_size), sub=f"minimum {fmt_int(m.min_calibration_size)}",
             help=plain_help("Prediction interval")),
        Fact(label="Holdout", value=f"last {fmt_pct(m.holdout_fraction, 0)} of out-of-sample rows",
             raw=float(m.holdout_fraction), sub=f"at least {fmt_int(m.min_holdout_size)} rows",
             help=plain_help("Holdout")),
        Fact(label="Development folds", value=str(m.n_dev_folds), raw=int(m.n_dev_folds),
             help=plain_help("Development period")),
        Fact(label="Nominal interval coverage", value=fmt_pct(m.interval_coverage, 0), raw=float(m.interval_coverage)),
        Fact(label="Point-model training design",
             value=forms.POINT_MODEL_LABELS.get(m.point_model_training, m.point_model_training)),
        Fact(label="Hyper-parameter search", value="Yes, on development rows only" if tuned else "No",
             sub=(f"coarser {m.tuning_refit_every}-session refit schedule while comparing candidates" if tuned
                  else None)),
        Fact(label="Parameters used", value=json.dumps(jsonable(wf.params), sort_keys=True)),
        Fact(label="Input features", value=f"{len(wf.feature_names)} features", raw=len(wf.feature_names)),
    ]


def forecasts(result: "ResearchResult", horizon: int | None = None) -> ForecastsView:
    h = int(result.config.horizon if horizon is None else horizon)
    if h not in result.forecasts:
        raise KeyError(h)
    wf, ev = result.forecasts[h], result.evaluations[h]
    head = ev.headline
    tuned = rsummary.was_tuned(result, h)
    horizons = sorted(int(x) for x in result.forecasts)
    selected = int(result.config.horizon)
    horizon_note = None
    if len(horizons) > 1:
        others = [x for x in horizons if x != selected]
        horizon_note = (f"You selected the {selected}-session horizon (sessions are trading days). The "
                        f"{', '.join(map(str, others))}-session forecasts were also computed, because the "
                        "volatility-targeting backtest always uses 20-session forecasts. Choosing a horizon here "
                        "only changes the display.")
    hold_range = fmt_range(head.get("holdout_start"), head.get("holdout_end"))
    dev_range = fmt_range(head.get("dev_start"), head.get("dev_end"))
    dev_title = "Development period (optimistic: used for tuning)" if tuned else "Development period"
    tuning = None
    if wf.tuning is not None and len(wf.tuning) > 1:
        tuning = auto_table("tuning", wf.tuning, labels={"candidate": "Candidate", "params": "Parameters",
                                                         "dev_qlike": "Development QLIKE", "dev_n": "Rows",
                                                         "selected": "Selected"},
                            overrides={"dev_qlike": {"better": "lower"}}, title="Hyper-parameter tuning",
                            caption=(f"Candidates compared by mean QLIKE on development rows only (the holdout is never "
                                     f"used) with a coarser {tiers.effective_config(result).model.tuning_refit_every}-session refit "
                                     f"schedule. Selected parameters: {json.dumps(jsonable(wf.params), sort_keys=True)}."),
                            provenance_="out_of_sample")
    refits = auto_table(
        "refits", wf.refits, overrides={"q_lo": {"digits": 3}, "q_hi": {"digits": 3}},
        title=f"Refit schedule ({len(wf.refits)} refits)",
        caption=("train_*: rows used by the point model; cal_model_train_*: rows of the companion model that produced "
                 "the calibration errors; cal_*: the calibration segment; predict_*: rows forecast by that refit. "
                 + ("" if tuning is not None else
                    f"No hyper-parameter search was run; parameters used: "
                    f"{json.dumps(jsonable(wf.params), sort_keys=True)}.")))
    diag_warnings = unique(f"{(d.segment or '').capitalize()}: {w}" for d in (ev.holdout_intervals, ev.dev_intervals)
                           for w in d.warnings)
    model = result.config.model.model
    latest = wf.latest
    return ForecastsView(
        horizon=h, horizons=horizons, horizon_note=horizon_note, target=target_section(h),
        latest=latest_panel(result, h),
        holdout=HoldoutSection(
            gjr=result.gjr_holdout[h].summary if h in result.gjr_holdout else None,
            summary=str(head.get("summary", "")), verdicts=verdicts(result, h, "holdout"),
            callout=holdout_message(result, h),
            losses=loss_table("holdout_losses", ev.holdout_losses,
                              f"Holdout comparison: the primary test ({hold_range}, {fmt_int(head.get('n_holdout'))} "
                              "forecasts, same dates for every model)"),
            comparison=comparison_table("holdout_comparison", ev.holdout_comparison, "ML versus baselines, holdout"),
        ),
        development=DevelopmentSection(
            note=str(head.get("dev_note", "")),
            losses=loss_table("dev_losses", ev.dev_losses, f"{dev_title} ({dev_range}, n = {fmt_int(head.get('n_dev'))})"),
            comparison=comparison_table("dev_comparison", ev.dev_comparison, "ML versus baselines, development period"),
            verdicts=verdicts(result, h, "dev"),
        ),
        folds=FoldsSection(table=fold_table(ev.per_fold),
                           metrics=[Option(value=m, label=m.upper()) for m in ("qlike", "mae", "rmse")]),
        years=YearsSection(table=year_table(ev.per_year), weak_periods=[w.sentence() for w in narrative.weak_periods(result, h)]),
        intervals=IntervalsSection(
            explanation=COVERAGE_EXPLANATION, holdout=interval_facts(ev.holdout_intervals, "Holdout"),
            development=interval_facts(ev.dev_intervals, "Development"),
            by_fold=coverage_fold_table([ev.dev_intervals.by_fold, ev.holdout_intervals.by_fold]),
            warnings=diag_warnings,
            segments=[Option(value="holdout", label="Holdout"), Option(value="dev", label="Development")],
        ),
        tuning=tuning, refits=refits,
        model=ModelSection(label=MODEL_LABELS.get(model, model),
                           description_md=MODEL_DESCRIPTIONS.get(model, MODEL_LABELS.get(model, model)),
                           qlike_convention=QLIKE_CONVENTION, dm_note="\n\n".join(str(n) for n in ev.notes[1:]),
                           protocol=protocol_facts(result, h)),
        charts=ForecastsCharts(
            forecast=chart_ref("forecast", "Out-of-sample forecasts vs realised volatility",
                               _forecast_alt(result, h, "walk-forward out-of-sample"),
                               subtitle=("each made with data available at the time (walk-forward); the diamond is "
                                         "the latest forecast"),
                               provenance_="out_of_sample", params={"horizon": h}, display=["window", "baselines"]),
            fold_metric=chart_ref("fold_metric", "Results by validation fold", (
                f"Grouped bars of a loss metric (QLIKE, MAE or RMSE; lower is better) for the ML model and both baselines "
                f"in each development fold (D1…D{tiers.effective_config(result).model.n_dev_folds}) and the final holdout (H), "
                f"{h}-session horizon."), subtitle="D1…Dk development folds, H the final holdout",
                provenance_="out_of_sample", params={"horizon": h, "metric": "qlike"}),
            per_year=chart_ref("per_year", "Where it struggled", (
                f"Bars of QLIKE by calendar year of the forecast date for the ML model and both baselines, "
                f"{h}-session horizon; lower is better."), subtitle="QLIKE by calendar year of the forecast date",
                provenance_="out_of_sample", params={"horizon": h}),
            rolling_coverage=chart_ref("rolling_coverage", "Prediction-interval reliability", (
                f"Line of the rolling share of realised {h}-session volatility inside the "
                f"{fmt_pct(latest.coverage, 0)} prediction interval, against the nominal level, for the selected "
                "segment (holdout or development)."),
                subtitle="nominal versus realised coverage of the out-of-sample intervals",
                provenance_="out_of_sample", params={"horizon": h, "segment": "holdout"}),
            forecast_scatter=chart_ref("forecast_scatter", "Realised versus forecast (holdout)", (
                f"Scatter of realised against forecast {h}-session volatility for each holdout forecast of the ML model; "
                "points on the diagonal are perfect forecasts."),
                subtitle="each point is one forecast; the diagonal is a perfect forecast",
                provenance_="out_of_sample", params={"horizon": h}),
        ),
    )


# ---------------------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------------------
def quality_table(result: "ResearchResult") -> Table:
    columns = [col("series", "Series", "text"), col("severity", "Severity", "text"), col("message", "Issue", "text"),
               col("count", "Rows affected", "int"), col("dates", "Example dates", "text")]
    rows: list[dict[str, Any]] = []
    captions: list[str] = []
    for report in (result.quality, result.benchmark_quality):
        if report is None:
            continue
        captions.append(f"{report.ticker}: {fmt_int(report.n_raw)} rows received, {fmt_int(report.n_clean)} after "
                        f"cleaning ({fmt_range(report.first_date, report.last_date)}).")
        for issue in report.issues:
            rows.append({"series": report.ticker, "severity": issue.severity, "code": issue.code,
                         "message": issue.message, "count": integer(issue.count),
                         "dates": ", ".join(str(d) for d in (issue.dates or []))})
    if not rows:
        captions.append("No data-quality issues were found.")
    return make_table("data_quality", columns, rows, title="Data quality", caption=" ".join(captions),
                      provenance=observed_or_simulated(result))


FLIP_CALLOUT_TITLE = "Development and holdout results point in opposite directions"


def overview_callouts(flip: str | None) -> list[Message]:
    """Caveats that change how an overview card must be read, as messages shown next to the cards.

    Currently the development / holdout direction flip of the out-of-sample card
    (:func:`card_flip_warning`), the only card note that is in neither the card's help text nor the
    warning groups. The same text stays in ``details["caveat"]`` of that card.
    """
    return [Message(kind="warning", title=FLIP_CALLOUT_TITLE, text=flip)] if flip else []


def overview(result: "ResearchResult") -> OverviewView:
    """Overview payload. A basic analysis gets the reporting layer's basic cards (only what can be
    computed without a model), the price chart and no recent-forecast chart."""
    h = int(result.config.horizon)
    model = tiers.has_model(result)
    cards = []
    flip = card_flip_warning(result)
    for c in rsummary.overview_cards(result):
        details = jsonable(c.details)
        if c.key == "regime":
            details["disclaimer"] = REGIME_DISCLAIMER
        if c.key == "oos_performance" and flip:
            details["caveat"] = flip
        cards.append(Card(key=c.key, label=c.label, value=c.value, sub=c.sub, help=c.help, badge=c.badge,
                          provenance=provenance(c.badge), tone=c.tone, raw=c.raw, details=details))
    meta = result.data_meta
    notes = [f"Requested range: {meta.requested_start} to {meta.requested_end}.",
             f"Sessions loaded: {fmt_int(meta.n_rows)} ({meta.first_date} to {meta.last_date}).",
             f"Data snapshot SHA-256: {meta.snapshot_hash}."] + [str(n) for n in result.notes]
    close = result.prices["close"] if "close" in result.prices.columns else pd.Series(dtype=float)
    what = "simulated (synthetic demo data)" if result.is_synthetic else "observed"
    price_alt = (f"Line chart of the {what} split- and dividend-adjusted daily close of {result.ticker} from "
                 f"{fmt_date(close.index[0] if len(close) else None)} to {fmt_date(close.index[-1] if len(close) else None)} "
                 f"({fmt_int(len(close))} sessions), ranging from {fmt_num(close.min() if len(close) else None)} to "
                 f"{fmt_num(close.max() if len(close) else None)} {rsummary.price_unit_text(result)}; end-of-day data, "
                 "not live prices.")
    groups = rsummary.warning_groups(result)
    return OverviewView(
        cards=cards,
        callouts=overview_callouts(flip),
        findings=narrative.measured_findings(result),
        warning_groups=[WarningGroup(group=g, items=list(items)) for g, items in groups.items()],
        data_notes=DataNotes(adjustment=str(meta.adjustment), notes=notes, quality=quality_table(result)),
        charts=OverviewCharts(
            price=chart_ref("price", "Price history", price_alt,
                            subtitle="split- and dividend-adjusted close, end-of-day",
                            provenance_=observed_or_simulated(result), display=["window", "log"]),
            recent_forecast=chart_ref(
                "recent_forecast", "Recent forecasts vs realised volatility", _forecast_alt(result, h, "the last year of"),
                subtitle=(f"the last year of forecasts made without seeing the outcome (out-of-sample), next {h} "
                          "trading days, plus the latest one"),
                provenance_="forecast", params={"horizon": h}, display=["baselines"]) if model else None,
        ),
    )


# ---------------------------------------------------------------------------------------
# Regimes
# ---------------------------------------------------------------------------------------
PROFILE_COLUMNS: list[tuple[str, str, str, int | None, bool]] = [
    ("ann_vol", "Mean ann. vol (20d)", "vol", 1, False),
    ("vol_pctile", "Vol percentile", "number", 0, False),
    ("mom_60_ann", "60-session momentum (annualised)", "fraction_pct", 1, True),
    ("drawdown_252", "Mean drawdown (252d)", "fraction_pct", 1, False),
    ("efficiency_60", "Trend efficiency (60d)", "number", 2, False),
    ("weight", "Mixture weight", "fraction_pct", 1, False),
    ("n_train_rows", "Training sessions", "int", None, False),
]


def _label_for(labels: dict, sid: int) -> str:
    try:
        return str(labels.get(sid, labels.get(f"S{sid}", "")) or "")
    except AttributeError:
        return ""


def profile_table(profiles: pd.DataFrame | None) -> Table:
    columns = [col("state", "State", "text"), col("description", "Description", "text")]
    rows: list[dict[str, Any]] = []
    if profiles is not None and not profiles.empty:
        present = set(profiles.columns)
        for key, label, kind, digits, signed in PROFILE_COLUMNS:
            if key in present:
                help_text = ("Percentile of the state's mean volatility among this asset's training sessions."
                             if key == "vol_pctile" else None)
                columns.append(col(key, label, kind, digits, signed=signed, help=help_text))
        if "rationale" in present:
            columns.append(col("rationale", "Why this description", "text"))
        for state, r in profiles.iterrows():
            sid = int(parse_state(state))
            row: dict[str, Any] = {"state": f"S{sid}", "state_id": sid, "color_index": sid - 1,
                                   "description": str(r.get("label", ""))}
            for key, *_ in PROFILE_COLUMNS:
                if key in present:
                    row[key] = r.get(key)
            if "rationale" in present:
                row["rationale"] = str(r.get("rationale", ""))
            rows.append(row)
    return make_table("profiles", columns, rows, title="State profiles", caption=(
        "Training-period averages of the sessions assigned to each state (latest fit). Descriptions are statistical "
        "summaries of the training sessions assigned to each state, not economic facts; they are recomputed at every "
        "refit and can change."), provenance="model_probability")


def _matrix_table(table_id: str, matrix: pd.DataFrame, labels: dict, kind: str, digits: int | None, title: str,
                  caption: str) -> Table:
    to_ids = [int(c) for c in matrix.columns]
    columns = [col("from", "From state", "text")] + [col(f"to_S{t}", f"To S{t}", kind, digits) for t in to_ids]
    rows = []
    for frm, r in matrix.iterrows():
        sid = int(frm)
        row: dict[str, Any] = {"from": format_state(sid, _label_for(labels, sid) or None), "from_state_id": sid}
        for t, c in zip(to_ids, matrix.columns, strict=True):
            row[f"to_S{t}"] = r[c]
        rows.append(row)
    return make_table(table_id, columns, rows, title=title, caption=caption, provenance="out_of_sample")


def duration_table(avg_duration: dict | None, labels: dict) -> Table:
    columns = [col("state", "State", "text"), col("description", "Description", "text"),
               col("average_duration", "Average duration (sessions)", "number", 1)]
    rows: list[tuple[int, dict[str, Any]]] = []
    for key, value in dict(avg_duration or {}).items():
        try:
            sid = int(parse_state(key))
        except (TypeError, ValueError):
            continue
        rows.append((sid, {"state": f"S{sid}", "state_id": sid, "description": _label_for(labels, sid),
                           "average_duration": value}))
    rows.sort(key=lambda t: t[0])
    return make_table("durations", columns, [r for _, r in rows], title="Average run length", caption=(
        "Average length of uninterrupted runs of each state in the causal assignments. Short runs mean the "
        "classification switches often."), provenance="out_of_sample")


def regimes(result: "ResearchResult") -> RegimesView:
    rg = result.regimes
    labels = dict(rg.labels or {})
    cur = rg.current or {}
    sid = cur.get("state_id")
    probs = []
    for key, value in dict(cur.get("probabilities") or {}).items():
        try:
            k = int(parse_state(key))
        except (TypeError, ValueError):
            continue
        probs.append(RegimeStateProbability(state_id=k, label=_label_for(labels, k),
                                            display=format_state(k, _label_for(labels, k) or None), probability=value))
    probs.sort(key=lambda p: p.state_id)
    method = (f"Final fit on sessions {fmt_range(cur.get('fit_train_start'), cur.get('fit_train_end'))} "
              f"({fmt_int(cur.get('n_train'))} sessions). {cur.get('method', '')}").strip()
    current = RegimeCurrent(
        date=iso_date(cur.get("date")), state_id=integer(sid), label=None if sid is None else str(cur.get("label") or ""),
        display=None if sid is None else format_state(sid, cur.get("label")), probability=cur.get("probability"),
        probabilities=probs, fit_train_start=iso_date(cur.get("fit_train_start")),
        fit_train_end=iso_date(cur.get("fit_train_end")), method=method,
    )
    state_ids = sorted({int(k) for k in labels} | set(range(1, int(rg.n_states) + 1)))
    states = [RegimeState(state_id=k, label=_label_for(labels, k), display=format_state(k, _label_for(labels, k) or None),
                          color_index=k - 1) for k in state_ids]
    warnings = [str(w) for w in rg.warnings]
    if sid is None:
        warnings.insert(0, "The regime model produced no current state for this run.")
    consistency = current_consistency_note(cur) if sid is not None else None
    if consistency:
        warnings.append(consistency)  # already in rg.warnings for current pipelines: removed again below
    warnings = unique(warnings)
    caveat = short_caveat(result)
    if caveat:
        warnings.insert(0, caveat)
    min_obs = result.config.regime.min_transition_obs
    has_transitions = rg.transitions is not None and not rg.transitions.empty
    transitions = transition_counts = None
    transitions_note = None
    if has_transitions:
        transitions = _matrix_table("transitions", rg.transitions, labels, "fraction_pct", 1,
                                    "Transition probabilities", "Share of sessions in each state followed by each state, "
                                    "over consecutive causal assignments.")
        if rg.transition_counts is not None:
            transition_counts = _matrix_table("transition_counts", rg.transition_counts, labels, "int", None,
                                              "Transition counts", "Number of consecutive causal assignment pairs.")
    else:
        transitions_note = (f"Transition statistics are not shown: they need at least {min_obs} consecutive "
                            "out-of-sample state observations, and this run has fewer.")
    refits = rg.refits
    flagged = int(refits["relabel_warning"].sum()) if refits is not None and "relabel_warning" in refits else 0
    refit_table = auto_table(
        "regime_refits", refits, overrides={"max_match_distance": {"digits": 2}},
        title=f"Refit history ({len(refits) if refits is not None else 0} fits, {flagged} flagged for a large move of "
              "a matched state)",
        caption=("max_match_distance: largest move of a matched state's mean between consecutive fits, in training "
                 "standard deviations; relabel_warning marks moves above the configured threshold, after which a state "
                 "id may not describe comparable conditions."), provenance_="out_of_sample")
    rules = (rg.label_thresholds or {}).get("rules") if isinstance(rg.label_thresholds, dict) else None
    retro_available = rg.retrospective is not None and not rg.retrospective.empty
    oos = fmt_date(rg.oos_start)
    scatter_prov = "simulated" if result.is_synthetic else "out_of_sample"
    state_list = "; ".join(s.display for s in states)
    return RegimesView(
        current=current, disclaimer=REGIME_DISCLAIMER, retrospective_label=RETROSPECTIVE_LABEL,
        retrospective_available=retro_available, states=states, profiles=profile_table(rg.profiles),
        label_rules=[str(r) for r in (rules or [])], transitions=transitions, transition_counts=transition_counts,
        transitions_note=transitions_note, durations=duration_table(rg.avg_duration, labels), refits=refit_table,
        warnings=warnings, method_summary=REGIME_METHOD_SUMMARY,
        charts=RegimesCharts(
            regime_price=chart_ref("regime_price", "Price, shaded by market state", (
                f"Line chart of the adjusted close of {result.ticker} with the background shaded by the causal "
                f"out-of-sample regime state of each session from {oos} ({state_list}), plus a state ribbon below."),
                subtitle=(f"Each day classified with earlier data only (causal). Shading starts on {oos} (after the "
                          f"first {tiers.effective_config(result).regime.min_train_size} training sessions); earlier "
                          "days are unshaded."),
                provenance_="out_of_sample", display=["window"]),
            regime_retrospective=chart_ref("regime_retrospective", "Retrospective regime fit", (
                "The same price chart shaded by a single mixture fitted on the full sample (in-sample, look-ahead); "
                "not an out-of-sample result."), subtitle=RETROSPECTIVE_LABEL, provenance_="retrospective",
                display=["window"]) if retro_available else None,
            regime_probability=chart_ref("regime_probability", "Membership probabilities over time", (
                "Stacked area chart (0 to 100 %) of the causal walk-forward posterior membership probability of each "
                "mixture state over time. These are probabilities within the fitted mixture, not probabilities of "
                "profit or direction."), subtitle="causal walk-forward posteriors",
                provenance_="model_probability", display=["window"]),
            regime_current_probabilities=chart_ref("regime_current_probabilities", "Membership probabilities, last session", (
                "Horizontal bars of the posterior membership probability of each state for the last session: "
                + "; ".join(f"{p.display} {fmt_pct(p.probability)}" for p in probs)
                + ". Within the fitted mixture; not a probability of profit or direction."),
                subtitle="within the fitted mixture; not a probability of profit or direction",
                provenance_="model_probability"),
            regime_profile=chart_ref("regime_profile", "State profiles", (
                "Small multiples comparing the training-period averages of each state: volatility, momentum, drawdown "
                "and trend efficiency."), subtitle="training-period averages of the sessions assigned to each state",
                provenance_="model_probability"),
            regime_transitions=chart_ref("regime_transitions", "Transitions and durations", (
                "Heatmap of the probability that a session in one state (row) is followed by each state (column), over "
                "consecutive causal assignments."), subtitle="over consecutive causal assignments",
                provenance_="out_of_sample") if has_transitions else None,
            regime_scatter=chart_ref("regime_scatter", "Regime state space", (
                "Two-dimensional view of the regime state space: each causal out-of-sample session placed by its "
                "20-session volatility and 60-session momentum, with colour and marker shape showing its state; the "
                "last session is ringed. Flat equivalent of the 3D view."),
                subtitle="volatility versus 60-session momentum; colour and shape show the state",
                provenance_=scatter_prov),
        ),
    )


# ---------------------------------------------------------------------------------------
# Importance
# ---------------------------------------------------------------------------------------
IMPORTANCE_INCREASE_HELP = (
    "Increase in the holdout QLIKE (a forecast loss) when the input is block-permuted. Larger means the model "
    "relies on the input more; values near 0 or below 0 mean no measurable reliance. It is a change in loss, not "
    "a return, and neither a gain nor a loss."
)
IMPORTANCE_LABELS: dict[str, str] = {
    "feature": "Feature", "group": "Group", "n_features": "Features in group", "features": "Members",
    "baseline_qlike": "QLIKE, unpermuted", "mean_increase": "Mean QLIKE increase", "std_increase": "S.d. across repeats",
    "rel_increase_pct": "Relative increase", "rank": "Rank",
}


def importance_table(table_id: str, frame: pd.DataFrame | None, title: str) -> Table | None:
    if frame is None or frame.empty:
        return None
    # Importance is a change in forecast loss, not a return: no gain/loss styling (signed=False) and
    # no "better" direction. Negative values keep their minus sign.
    overrides = {
        "baseline_qlike": {"kind": "number", "digits": 5,
                           "help": "Holdout QLIKE of the original (unpermuted) forecasts."},
        "mean_increase": {"kind": "number", "digits": 5, "signed": False, "better": None,
                          "help": IMPORTANCE_INCREASE_HELP},
        "std_increase": {"kind": "number", "digits": 5, "signed": False, "better": None,
                         "help": "Standard deviation of the QLIKE increase across the permutation repeats."},
        "rel_increase_pct": {"kind": "percent_value", "digits": 2, "signed": False, "better": None,
                             "help": "Mean increase relative to the unpermuted QLIKE."},
        "rank": {"kind": "int"},
        "n_features": {"kind": "int"},
    }
    return auto_table(table_id, frame, labels=IMPORTANCE_LABELS, overrides=overrides, title=title,
                      provenance_="out_of_sample")


def leading_features(table: pd.DataFrame | None, n: int = TOP_DEFINITIONS) -> tuple[list[LeadingFeature], list[str]]:
    """Definitions of the ``n`` highest-ranked features whose permutation RAISED the holdout QLIKE,
    plus noise caveats for those whose spread across repeats is at least as large as the mean."""
    if table is None or table.empty or "feature" not in table.columns:
        return [], []
    ordered = table.sort_values("rank") if "rank" in table.columns else table
    if "mean_increase" in ordered.columns:
        ordered = ordered.loc[pd.to_numeric(ordered["mean_increase"], errors="coerce") > 0]
    out: list[LeadingFeature] = []
    caveats: list[str] = []
    for _, row in ordered.head(n).iterrows():
        name = str(row["feature"])
        mean, sd = as_float(row.get("mean_increase")), as_float(row.get("std_increase"))
        rel = as_float(row.get("rel_increase_pct"))
        if sd is not None and mean is not None and sd >= mean:
            caveats.append(f"{name}: mean QLIKE increase {mean:+.4f} (s.d. {sd:.4f} across repeats"
                           + (f", {rel:+.1f}% of the unpermuted QLIKE" if rel is not None else "")
                           + "); the spread across permutation repeats is at least as large as the mean, so this "
                             "effect is not clearly distinguishable from permutation noise.")
        spec = FEATURE_SPECS.get(name)
        if spec is None:
            out.append(LeadingFeature(feature=name, group=str(row.get("group", "") or ""), formula="", lookback=None,
                                      description="No documentation available.", mean_increase=mean))
            continue
        out.append(LeadingFeature(feature=name, group=spec.group, formula=spec.formula, lookback=int(spec.lookback),
                                  description=spec.description, mean_increase=mean))
    return out, caveats


def feature_docs_table(used: list[str]) -> Table:
    used_set = set(used)
    columns = [col("feature", "Feature", "text"), col("group", "Group", "text"), col("used", "Used in this run", "bool"),
               col("lookback", "Lookback (sessions)", "int"), col("formula", "Formula", "text"),
               col("description", "Description", "text")]
    rows = [{"feature": name, "group": spec.group, "used": name in used_set, "lookback": int(spec.lookback),
             "formula": spec.formula, "description": spec.description} for name, spec in FEATURE_SPECS.items()]
    return make_table("feature_docs", columns, rows, title="Documentation of every feature", caption=(
        "Every feature on row t uses data up to the close of t only (trailing windows, no centring, no back-filling, "
        "no full-sample normalisation)."))


def importance(result: "ResearchResult") -> ImportanceView:
    imp = result.importance
    h = int(result.config.horizon)
    docs = feature_docs_table([str(c) for c in result.forecast.feature_names])
    if imp is None:
        reasons = [w for w in result.warnings if w.lower().startswith("feature importance")]
        return ImportanceView(
            available=False, reason=" ".join(["Feature importance is not available for this run."] + reasons),
            horizon=h, facts=[], features=None, groups=None, leading=[], caveats=[], audit_note=IMPORTANCE_AUDIT_NOTE,
            error_bar_note=ERROR_BAR_NOTE, feature_docs=docs, charts=ImportanceCharts(features=None, groups=None))
    leading, noise = leading_features(imp.table)
    caveats = list(imp.caveats) if imp.caveats else list(importance_caveats(imp.segment))
    caveats += [str(w) for w in imp.warnings]
    caveats += noise
    caveats = unique(caveats)
    caveat = short_caveat(result)
    if caveat:
        caveats.insert(0, caveat)
    if not leading:
        caveats.append("No feature raised the holdout QLIKE when permuted, so none is described as one the model "
                       "relies on.")
    facts = [
        Fact(label="Evaluation period", value=fmt_range(imp.start, imp.end),
             sub=f"the {imp.segment} rows with an observed target", provenance="out_of_sample"),
        Fact(label="Metric", value=f"Increase in {imp.metric}",
             sub="when a feature is block-permuted; higher = relied on more",
             help="QLIKE is the variance-scale forecast loss used to evaluate the models."),
        Fact(label="Forecasts evaluated", value=fmt_int(imp.n_eval), raw=integer(imp.n_eval),
             sub=(f"re-predicted by {fmt_int(imp.n_models)} walk-forward models; rows are re-predicted by the "
                  "walk-forward models that made the original forecasts, nothing is refitted"),
             help=plain_help("Block permutation importance")),
        Fact(label="Repeats × block length", value=f"{imp.n_repeats} × {imp.block_length}",
             sub=f"blocks of {imp.block_length} consecutive sessions, shuffled {imp.n_repeats} times"),
    ]
    top = imp.table.sort_values("rank").head(3) if imp.table is not None and "rank" in imp.table.columns else None
    top_text = ("; ".join(f"{r['feature']} {float(r['mean_increase']):+.4f}" for _, r in top.iterrows())
                if top is not None and len(top) else "none")
    return ImportanceView(
        available=True, reason=None, horizon=h, facts=facts,
        features=importance_table("importance_features", imp.table, "Importance by feature"),
        groups=importance_table("importance_groups", imp.group_table, "Importance by feature group"),
        leading=leading, caveats=caveats, audit_note=IMPORTANCE_AUDIT_NOTE, error_bar_note=ERROR_BAR_NOTE,
        feature_docs=docs,
        charts=ImportanceCharts(
            features=chart_ref("importance_features", f"Which inputs the {h}-session model relies on", (
                f"Horizontal bars of the mean increase in holdout QLIKE when each feature is block-permuted (top 15, "
                f"largest at the top) with ±1 s.d. error bars across permutation repeats. Largest: {top_text}."),
                subtitle="held-out block permutation importance", provenance_="out_of_sample", params={"top_n": 15}),
            groups=chart_ref("importance_groups", "Importance by feature group", (
                "Horizontal bars of the mean increase in holdout QLIKE when every feature of a group is permuted "
                "together."), subtitle=("related inputs shuffled together, so inputs that share information get "
                                        "their combined credit"),
                provenance_="out_of_sample"),
        ),
    )


# ---------------------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------------------
METRIC_COLUMN_SPECS: dict[str, dict[str, Any]] = {
    "cumulative_return": {"kind": "fraction_pct", "digits": 2, "signed": True, "better": "higher"},
    "cagr": {"kind": "fraction_pct", "digits": 2, "signed": True, "better": "higher"},
    "ann_vol": {"kind": "vol", "digits": 2},
    "sharpe": {"kind": "number", "digits": 2, "better": "higher"},
    "sortino": {"kind": "number", "digits": 2, "better": "higher"},
    # Risk levels (drawdown, VaR, expected shortfall) and turnover carry no "better" direction: lower
    # exposure lowers them mechanically, so "lower/higher is better" would read as a skill claim.
    # Their help text explains the sign convention instead (METRIC_HELP_LEADS).
    "max_drawdown": {"kind": "fraction_pct", "digits": 2, "signed": True, "better": None},
    "calmar": {"kind": "number", "digits": 2, "better": "higher"},
    "avg_exposure": {"kind": "fraction_pct", "digits": 2},
    "turnover_annual": {"kind": "number", "digits": 2, "better": None},
    "total_costs": {"kind": "currency", "digits": 2, "better": "lower"},
    "total_costs_pct": {"kind": "fraction_pct", "digits": 2, "better": "lower"},
    "n_trades": {"kind": "int"},
    "var_95": {"kind": "fraction_pct", "digits": 2, "better": None},
    "es_95": {"kind": "fraction_pct", "digits": 2, "better": None},
    "n_days": {"kind": "int"},
}
METRIC_HELP_LEADS: dict[str, str] = {
    "max_drawdown": ("A negative percentage: 0% means equity never fell below a previous peak, so values closer to "
                     "0 mean a smaller worst fall. Lower average exposure shrinks drawdowns mechanically, so a "
                     "smaller drawdown alone does not show forecasting skill."),
    "var_95": ("A positive loss fraction: smaller values mean smaller losses on the worst days. Lower average "
               "exposure lowers it mechanically."),
    "es_95": ("A positive loss fraction: smaller values mean smaller losses on the worst days. Lower average "
              "exposure lowers it mechanically."),
    "turnover_annual": ("Neither direction is better by itself: more turnover means more trading and more "
                        "transaction costs, which the net figures already include."),
}


def _metric_column(metric: str, key: str | None = None, label_suffix: str = "") -> Column:
    spec = dict(METRIC_COLUMN_SPECS.get(metric, {"kind": "number", "digits": 4}))
    label = METRIC_LABELS.get(metric, metric) + (" (×)" if metric == "turnover_annual" else "") + label_suffix
    return col(key or metric, label, help=_metric_help(metric), **spec)


def _strategy_keys(frame: pd.DataFrame | None) -> list[str]:
    if frame is None or frame.empty:
        return []
    return [s for s in STRATEGIES if s in frame.index]


def metrics_table(bt: "StrategyComparison", section: str, table_id: str, title: str, caption: str | None) -> Table | None:
    frame = {"net": bt.metrics_net, "gross": bt.metrics_gross, "holdout": bt.metrics_holdout}.get(section)
    if frame is None or frame.empty:
        return None
    note_frame = (bt.metrics_notes or {}).get(section)
    metrics = [str(m) for m in frame.columns]
    columns = [col("strategy", "Strategy", "text")] + [_metric_column(m) for m in metrics]
    rows, notes = [], {}
    for i, s in enumerate(_strategy_keys(frame)):
        row: dict[str, Any] = {"strategy": strategy_labels(bt).get(s, s), "strategy_key": s}
        for m in metrics:
            row[m] = frame.loc[s, m]
            if note_frame is not None and s in note_frame.index and m in note_frame.columns:
                value = note_frame.loc[s, m]
                if value is not None and not (isinstance(value, float) and pd.isna(value)) and str(value).strip():
                    notes[note_key(i, m)] = str(value)
        rows.append(row)
    return make_table(table_id, columns, rows, title=title, caption=caption, notes=notes, provenance="simulated")


def gross_net_table(bt: "StrategyComparison") -> Table:
    net, gross = bt.metrics_net, bt.metrics_gross
    columns = [col("strategy", "Strategy", "text")]
    for m in GROSS_NET_METRICS:
        if net is None or m not in net.columns:
            continue
        if m in ("total_costs", "n_trades"):
            columns.append(_metric_column(m, key=f"{m}_net", label_suffix=" (net)"))
        else:
            columns.append(_metric_column(m, key=f"{m}_gross", label_suffix=": gross"))
            columns.append(_metric_column(m, key=f"{m}_net", label_suffix=": net"))
    rows = []
    for s in STRATEGIES:
        if net is None or gross is None or s not in net.index or s not in gross.index:
            continue
        row: dict[str, Any] = {"strategy": strategy_labels(bt).get(s, s), "strategy_key": s}
        for m in GROSS_NET_METRICS:
            if m not in net.columns:
                continue
            row[f"{m}_net"] = net.loc[s, m]
            if m not in ("total_costs", "n_trades") and m in gross.columns:
                row[f"{m}_gross"] = gross.loc[s, m]
        rows.append(row)
    return make_table("gross_vs_net", columns, rows, title="Gross versus net",
                      caption="Gross = identical trades with zero costs.", provenance="simulated")


def risk_sizing_table(bt: "StrategyComparison") -> Table:
    columns = [col("strategy", "Strategy", "text"), col("avg_exposure", "Average exposure", "fraction_pct", 1),
               col("min_exposure", "Lowest exposure", "fraction_pct", 0),
               col("max_exposure", "Highest exposure", "fraction_pct", 0),
               col("realized_vol", "Realised volatility", "vol", 1),
               col("target_vol", "Target volatility", "vol", 0),
               col("realized_to_target", "Realised / target", "number", 2),
               col("pct_windows_above_target", "Rolling 63-session windows above target", "fraction_pct", 0)]
    rs = bt.risk_sizing
    rows, notes = [], {}
    if rs is not None and not rs.empty:
        for i, s in enumerate([x for x in STRATEGIES if x in rs.index]):
            r = rs.loc[s]
            targets = bool(r.get("targets_vol", True))
            rows.append({"strategy": strategy_labels(bt).get(s, s), "strategy_key": s, "avg_exposure": r.get("avg_exposure"),
                         "min_exposure": r.get("min_exposure"), "max_exposure": r.get("max_exposure"),
                         "realized_vol": r.get("realized_vol"), "target_vol": r.get("target_vol") if targets else None,
                         "realized_to_target": r.get("realized_to_target") if targets else None,
                         "pct_windows_above_target": r.get("pct_windows_above_target"), "targets_vol": targets})
            if not targets:
                notes[note_key(i, "target_vol")] = "None: the benchmark is always 100% invested."
                notes[note_key(i, "realized_to_target")] = "Not applicable: this strategy has no volatility target."
    return make_table("risk_sizing", columns, rows, title="Risk sizing: exposure versus realised volatility",
                      caption=EXPOSURE_NOTE, notes=notes, provenance="simulated")


def annual_returns_table(bt: "StrategyComparison") -> Table:
    ann = bt.annual_returns
    keys = [s for s in STRATEGIES if ann is not None and s in ann.columns]
    columns = [col("year", "Year", "text")] + [col(s, strategy_labels(bt).get(s, s), "fraction_pct", 1, signed=True,
                                                   better="higher") for s in keys]
    rows = []
    if ann is not None:
        for year, r in ann.iterrows():
            row: dict[str, Any] = {"year": str(int(year)) if as_float(year) is not None else str(year)}
            for s in keys:
                row[s] = r[s]
            rows.append(row)
    return make_table("annual_returns", columns, rows, title="Calendar-year returns",
                      caption=str(bt.assumptions.get("annual_returns_note", "")) or None, provenance="simulated")


def cost_table(bt: "StrategyComparison") -> Table:
    columns = [col("cost_bps", "Cost per side", "bps"), col("strategy", "Strategy", "text"),
               col("sharpe", "Sharpe ratio", "number", 2, better="higher", help=_metric_help("sharpe")),
               col("cagr", "CAGR", "fraction_pct", 2, signed=True, better="higher"),
               col("total_cost", "Total costs", "currency", 2, better="lower"),
               col("final_equity", "Final equity", "currency", 2, better="higher")]
    cs = bt.cost_sensitivity
    rows = []
    if cs is not None and not cs.empty:
        present = set(cs.columns)
        columns = columns[:2] + [c for c in columns[2:] if c.key in present]
        for (bps, s), r in cs.iterrows():
            row: dict[str, Any] = {"cost_bps": float(bps), "strategy": strategy_labels(bt).get(s, s), "strategy_key": str(s)}
            for c in columns[2:]:
                row[c.key] = r[c.key]
            rows.append(row)
    return make_table("cost_sensitivity", columns, rows, title="Sensitivity to transaction costs",
                      caption=str(bt.assumptions.get("cost_sensitivity_note", "")) or None, provenance="simulated")


def _display(bt: "StrategyComparison", section: str, strategy: str, metric: str) -> str:
    disp = (bt.metrics_display or {}).get(section)
    if disp is None or strategy not in disp.index or metric not in disp.columns:
        return NA
    return str(disp.loc[strategy, metric])


def _raw(frame: pd.DataFrame | None, strategy: str, metric: str) -> float | None:
    if frame is None or strategy not in frame.index or metric not in frame.columns:
        return None
    return as_float(frame.loc[strategy, metric])


def _compare_word(ml: float | None, hist: float | None, higher: str = "higher", lower: str = "lower") -> str:
    if ml is None or hist is None:
        return "not comparable"
    if round(ml, 2) == round(hist, 2):
        return "about the same"
    return higher if ml > hist else lower


def vt_head_to_head(bt: "StrategyComparison", result: "ResearchResult | None" = None
                    ) -> tuple[str, str, list[str]] | None:
    """Plain statement comparing the two volatility-targeting rules on identical dates (net of costs).

    Returns ``(level, text, lower_periods)``; ``level`` is ``"warning"`` when sizing with the ML forecast
    gave a LOWER net Sharpe ratio than sizing with historical volatility over the full period or the
    holdout sub-period (``lower_periods`` names them), else ``"info"``. ``None`` when a rule is missing.

    The total costs are money in the listing currency (units of the initial capital). With ``result``
    they are written by :func:`src.reporting.narrative.money_metric`: "$881.00" for USD (the backtest's
    own display string, unchanged), "881.00 pence" for GBp, "881.00 EUR" for other codes and
    "407.31 in simulated price units" for synthetic data. Without ``result`` the backtest's display
    strings (always "$") are used as they are, which is right for USD listings only.
    """
    m = bt.metrics_net
    if m is None or m.empty or not {"vt_ml", "vt_hist"} <= set(m.index):
        return None
    s_ml, s_hist = _raw(m, "vt_ml", "sharpe"), _raw(m, "vt_hist", "sharpe")
    t_ml, t_hist = _raw(m, "vt_ml", "n_trades"), _raw(m, "vt_hist", "n_trades")
    word = _compare_word(s_ml, s_hist)

    def costs(strategy: str) -> str:
        if result is None:
            return _display(bt, "net", strategy, "total_costs")
        return narrative.money_metric(result, "net", strategy, "total_costs")

    if word in ("higher", "lower"):
        sharpe = f"gave a {word} Sharpe ratio (return per unit of risk) than sizing with historical volatility"
    elif word == "about the same":
        sharpe = "gave about the same Sharpe ratio (return per unit of risk) as sizing with historical volatility"
    else:
        sharpe = "could not be compared on the Sharpe ratio (return per unit of risk) with sizing with historical volatility"
    text = (f"Head-to-head on identical dates ({fmt_range(bt.start, bt.end)}, net of illustrative costs). "
            f"Sizing with the ML forecast {sharpe} ({_display(bt, 'net', 'vt_ml', 'sharpe')} vs "
            f"{_display(bt, 'net', 'vt_hist', 'sharpe')}); CAGR "
            f"{_display(bt, 'net', 'vt_ml', 'cagr')} vs {_display(bt, 'net', 'vt_hist', 'cagr')}; maximum drawdown "
            f"{_display(bt, 'net', 'vt_ml', 'max_drawdown')} vs {_display(bt, 'net', 'vt_hist', 'max_drawdown')}; "
            f"{_display(bt, 'net', 'vt_ml', 'n_trades')} vs {_display(bt, 'net', 'vt_hist', 'n_trades')} trades "
            f"({_compare_word(t_ml, t_hist, 'more', 'fewer')} with the ML forecast) costing "
            f"{costs('vt_ml')} vs {costs('vt_hist')}.")
    rs = bt.risk_sizing
    if rs is not None and {"vt_ml", "vt_hist"} <= set(rs.index) and "realized_vol" in rs.columns:
        text += (f" Realised volatility {fmt_pct(rs.loc['vt_ml', 'realized_vol'])} vs "
                 f"{fmt_pct(rs.loc['vt_hist', 'realized_vol'])} against the "
                 f"{fmt_pct(bt.assumptions.get('target_vol'), 0)} target.")
    lower: list[str] = []
    if s_ml is not None and s_hist is not None and round(s_ml, 2) < round(s_hist, 2):
        lower.append(f"over the full period ({_display(bt, 'net', 'vt_ml', 'sharpe')} vs "
                     f"{_display(bt, 'net', 'vt_hist', 'sharpe')})")
    hold = bt.metrics_holdout
    if hold is not None and not hold.empty and {"vt_ml", "vt_hist"} <= set(hold.index):
        h_ml, h_hist = _raw(hold, "vt_ml", "sharpe"), _raw(hold, "vt_hist", "sharpe")
        if h_ml is not None and h_hist is not None and round(h_ml, 2) < round(h_hist, 2):
            lower.append(f"over the holdout sub-period from {fmt_date(bt.holdout_start)} "
                         f"({_display(bt, 'holdout', 'vt_ml', 'sharpe')} vs {_display(bt, 'holdout', 'vt_hist', 'sharpe')})")
        text += (f" In the final test period (the holdout sub-period, from {fmt_date(bt.holdout_start)}) the ML-sized "
                 f"rule's Sharpe ratio was {_compare_word(h_ml, h_hist)} ({_display(bt, 'holdout', 'vt_ml', 'sharpe')} vs "
                 f"{_display(bt, 'holdout', 'vt_hist', 'sharpe')}).")
    text += (" This is one simulated path with no significance test, so a difference in either direction is not by "
             "itself evidence of forecasting skill.")
    return ("warning" if lower else "info"), text, lower


def assumption_facts(bt: "StrategyComparison") -> list[Fact]:
    a = bt.assumptions
    return [
        Fact(label="Target volatility", value=fmt_pct(a.get("target_vol"), 0), raw=num(a.get("target_vol")),
             sub="weight = target ÷ forecast, capped at " + fmt_pct(a.get("max_weight"), 0), provenance="simulated",
             help=plain_help("Volatility targeting")),
        Fact(label="Costs per side (illustrative)", value=f"{fmt_num(a.get('cost_per_side_bps'), 1)} bps",
             raw=num(a.get("cost_per_side_bps")),
             sub=(f"commission {fmt_num(a.get('commission_bps'), 1)} + slippage {fmt_num(a.get('slippage_bps'), 1)} bps; "
                  "not measured costs"), help=plain_help("Basis points")),
        Fact(label="Cash rate", value=f"{fmt_pct(a.get('cash_rate_annual'), 2)} a year", raw=num(a.get("cash_rate_annual")),
             sub="also the Sharpe risk-free rate"),
        Fact(label="Rebalance band", value=fmt_pct(a.get("rebalance_band"), 0), raw=num(a.get("rebalance_band")),
             sub="no trade for smaller weight changes"),
        Fact(label="Execution", value="Next session's open", sub="signals from the close of t are filled at the open of t+1"),
        Fact(label="End of the test",
             value="Closed at the last close, costs charged" if a.get("liquidate_at_end") else "Left open",
             sub=("the simulated position is closed, so final equity is net of that cost" if a.get("liquidate_at_end")
                  else None)),
        Fact(label="Leverage and shorting", value="None", sub="weights stay between 0% and 100%; cash never negative"),
        Fact(label="Period", value=fmt_range(a.get("start"), a.get("end")), provenance="simulated",
             sub=f"{fmt_int(a.get('n_sessions'))} sessions, identical for all strategies"),
    ]


CONVENTION_KEYS: tuple[str, ...] = ("weight_rule", "execution_convention", "exit_cost_convention",
                                    "leverage_and_shorting", "signal_dates", "gross_definition", "cash_rate_note",
                                    "holdout_convention", "cost_sensitivity_note", "annual_returns_note",
                                    "metric_conventions")


def conventions_markdown(bt: "StrategyComparison") -> str:
    a = bt.assumptions
    parts = [f"**Prices.** {a.get('price_adjustment', '')} **Costs.** {a.get('costs_note', '')}".strip()]
    for key in CONVENTION_KEYS:
        if a.get(key):
            parts.append(f"**{key.replace('_', ' ').capitalize()}.** {a[key]}")
    return "\n\n".join(parts)


def backtest(result: "ResearchResult") -> BacktestView:
    bt = result.backtest
    a = bt.assumptions
    labels = strategy_labels(bt)
    head = vt_head_to_head(bt, result)
    warnings = [str(w) for w in bt.warnings]
    caveat = short_caveat(result)
    if caveat:
        warnings.insert(0, caveat)
    comparison_sentence = ""
    level = "info"
    if head is not None:
        # A lower ML-sized Sharpe ratio is stated in comparison_sentence and flagged by
        # comparison_level="warning" (rendered as the first, warning-styled callout of the view);
        # it is not repeated in `warnings`, which lists the backtest module's own caveats.
        level, comparison_sentence, _lower = head
    else:
        comparison_sentence = ("The two volatility-targeting rules could not be compared: one of them has no "
                               "net metrics in this run.")
    holdout_table = metrics_table(bt, "holdout", "metrics_holdout", "Holdout sub-period",
                                  str(a.get("holdout_convention", "")) or None)
    strategies = [Option(value=s, label=labels.get(s, s)) for s in STRATEGIES if s in bt.net]
    target = float(a.get("target_vol", result.config.backtest.target_vol))
    label_list = ", ".join(o.label for o in strategies)
    return BacktestView(
        strategies=strategies, assumptions=assumption_facts(bt), conventions_md=conventions_markdown(bt),
        interpretation=str(a.get("interpretation", "")), comparison_sentence=comparison_sentence,
        comparison_level=level,
        period=BacktestPeriod(start=iso_date(bt.start) or "", end=iso_date(bt.end) or "",
                              holdout_start=iso_date(bt.holdout_start), n_days=integer(a.get("n_sessions")) or 0),
        metrics_net=metrics_table(bt, "net", "metrics_net", "Performance and risk metrics (full period, net)",
                                  str(a.get("metric_conventions", "")) or None)
        or make_table("metrics_net", [col("strategy", "Strategy")], [], provenance="simulated"),
        metrics_gross=metrics_table(bt, "gross", "metrics_gross", "Performance and risk metrics (full period, gross)",
                                    "Gross = identical trades with zero costs.")
        or make_table("metrics_gross", [col("strategy", "Strategy")], [], provenance="simulated"),
        gross_vs_net=gross_net_table(bt), metrics_holdout=holdout_table,
        holdout_note=str(a.get("holdout_convention", "")) or None if holdout_table is not None else None,
        risk_sizing=risk_sizing_table(bt), annual_returns=annual_returns_table(bt), cost_sensitivity=cost_table(bt),
        cost_metrics=[Option(value="sharpe", label="Sharpe ratio"), Option(value="cagr", label="CAGR"),
                      Option(value="total_cost", label="Total costs")],
        metric_definitions=[MetricDefinition(key=k, label=METRIC_LABELS.get(k, k), definition=define(term))
                            for k, term in METRIC_TERMS.items()],
        warnings=unique(warnings),
        charts=BacktestCharts(
            equity=chart_ref("equity", "Simulated net equity", (
                f"Line chart of the simulated net equity of {label_list} on identical dates "
                f"({fmt_range(bt.start, bt.end)}; portfolio value {rsummary.price_unit_text(result)}), with the start "
                "of the final forecast holdout marked; simulated, "
                "not live trading."), subtitle="net of illustrative costs", provenance_="simulated", display=["log"]),
            drawdown=chart_ref("drawdown", "Simulated drawdowns", (
                f"Line chart of the decline from the running peak of simulated net equity for {label_list}."),
                subtitle="decline from the running peak of simulated net equity", provenance_="simulated"),
            exposure=chart_ref("exposure", "Simulated exposure to the security", (
                f"Step chart of the weight held in the security at each close for {label_list}; the rest is cash, no "
                "leverage and no shorting."), subtitle="weight held in the security at each close", provenance_="simulated"),
            rolling_vol=chart_ref("rolling_vol", "Rolling volatility of simulated returns", (
                f"Line chart of the rolling 63-session annualised volatility of simulated daily net returns for "
                f"{label_list}, against the {fmt_pct(target, 0)} target."),
                subtitle=f"63-session windows against the {fmt_pct(target, 0)} target", provenance_="simulated"),
            annual_returns=chart_ref("annual_returns", "Calendar-year returns", (
                f"Grouped bars of simulated calendar-year net returns for {label_list}; the first and last years are "
                "partial."), subtitle="first and last years are partial", provenance_="simulated"),
            cost_sensitivity=chart_ref("cost_sensitivity", "Sensitivity to transaction costs", (
                f"Lines of a simulated net metric (Sharpe ratio, CAGR or total costs) of {label_list} as the illustrative "
                "per-side cost rises; identical trades are re-costed at each level."),
                subtitle="identical trades re-costed at each level", provenance_="simulated",
                params={"metric": "sharpe"}),
        ),
    )


TRADE_COLUMNS: list[Column] = [
    col("date", "Date", "date"), col("action", "Action", "text"), col("fill", "Fill", "text"),
    col("price", "Price", "number", 2), col("shares", "Shares", "number", 3), col("notional", "Notional", "number", 2),
    col("cost", "Cost", "number", 2), col("weight_before", "Weight before", "number", 3),
    col("weight_after", "Weight after", "number", 3), col("target_weight", "Target weight", "number", 3),
    col("equity_after", "Equity after", "number", 2),
]


def trade_log(result: "ResearchResult", strategy: str) -> TradeLog:
    bt = result.backtest
    if strategy not in bt.net or strategy not in STRATEGIES:
        raise KeyError(strategy)
    trades = bt.net[strategy].trades
    present = set(trades.columns)
    columns = [c for c in TRADE_COLUMNS if c.key in present]
    table = make_table(f"trades_{strategy}", columns, frame_rows(trades, [c.key for c in columns]),
                       title="Trade and rebalance log", caption=(
                           f"{len(trades):,} trades, including the closing trade at the last close. Fills at the next "
                           "session's open; the final row is that closing trade. Costs in currency units; weights as "
                           "decimals."), provenance="simulated")
    return TradeLog(strategy=strategy, label=strategy_labels(bt).get(strategy, strategy), table=table)


# ---------------------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------------------
def manifest_facts(result: "ResearchResult", artifact_dir: Path | None) -> list[Fact]:
    m = result.manifest or {}
    data = m.get("data") or {}
    code = m.get("code_version") or {}
    if code.get("git_commit"):
        code_text = f"git {code['git_commit'][:12]}" + (" (uncommitted changes)" if code.get("git_dirty") else "")
    else:
        code_text = f"source SHA-256 {str(code.get('source_sha256', NA))[:16]}… (no git commit available)"
    facts = [
        Fact(label="Run id", value=result.run_id),
        Fact(label="Created (UTC)", value=str(m.get("created_at", result.created_at))),
        Fact(label="Data mode", value=data_mode_display(bool(result.is_synthetic)), raw=str(m.get("data_mode", NA)),
             sub=(f"recorded in the manifest and every export as “{m.get('data_mode', NA)}”"
                  if result.is_synthetic else None),
             provenance="simulated" if result.is_synthetic else "observed"),
        Fact(label="Configuration hash", value=str(m.get("config_hash", result.config.config_hash()))),
        Fact(label="Data snapshot SHA-256", value=str(data.get("snapshot_sha256", NA))),
        Fact(label="Data", value=(f"{data.get('provider', NA)} ({data.get('provider_version', NA)}), "
                                  f"{fmt_range(data.get('first_date'), data.get('last_date'))}, "
                                  f"{fmt_int(data.get('n_sessions'))} sessions")),
        Fact(label="Code version", value=code_text),
        Fact(label="Random seeds", value=", ".join(f"{k} {v}" for k, v in (m.get("random_seeds") or {}).items()) or NA),
    ]
    if artifact_dir is not None and artifact_dir.exists():
        # Relative to the project ("artifacts/<run_id>"), never the server's absolute path.
        facts.append(Fact(label="Artifacts", value=display_path(artifact_dir), sub=(
            "Parquet predictions, regime probabilities, equity, trades, manifest and report of this run.")))
    facts.append(Fact(label="Reproduce", value="python scripts/run_research.py --config <exported config JSON>",
                      sub="from the command line, with the configuration export below"))
    return facts


def dependency_table(manifest: dict[str, Any]) -> Table:
    env = manifest.get("environment") or {}
    return make_table("dependencies", [col("package", "Package", "text"), col("version", "Version", "text")],
                      [{"package": k, "version": str(v)} for k, v in env.items()], title="Dependency versions")


def notes(result: "ResearchResult", settings: "Settings", cache: "ResultCache | None" = None) -> NotesView:
    from src.reporting.artifacts import run_directory

    run_id = result.run_id
    files, bundle = downloads.export_files(result)
    return NotesView(
        research_notes=[ResearchNote(question=q, answer_md=a) for q, a in narrative.research_notes(result)],
        findings=narrative.measured_findings(result),
        hypotheses=narrative.hypotheses_and_future_work(result),
        manifest=ManifestSection(facts=manifest_facts(result, run_directory(result, settings.artifact_dir)),
                                 dependencies=dependency_table(result.manifest or {}),
                                 json_url=f"/api/runs/{run_id}/exports/manifest"),
        recent_runs=history_table(settings, cache, limit=20, table_id="recent_runs"),
        exports=files, bundle=bundle,
        docs=[DocLink(label=what, path=rel, present=(Path(PROJECT_ROOT) / rel).exists()) for rel, what in DOCS],
        glossary=[GlossaryEntry(term=t, definition=d) for t, d in GLOSSARY.items()],
    )


# ---------------------------------------------------------------------------------------
# At a glance (trader-facing summary)
# ---------------------------------------------------------------------------------------
ML_SOURCE_LABEL = "ML forecast"


def glance(result: "ResearchResult", horizon: int | None = None) -> GlanceView:
    """``GET /api/runs/{run_id}/glance``: :func:`src.reporting.glance.build_glance`, validated as-is,
    plus the analysis tier and the listing currency (and, for results whose summary predates the
    tiers, the outlook's source: the tested ML forecast)."""
    h = int(result.config.horizon if horizon is None else horizon)
    if h not in tiers.computed_horizons(result):
        raise KeyError(h)
    data = build_glance(result, h).to_dict()
    outlook = data.get("outlook") or {}
    if tiers.has_model(result):
        outlook.setdefault("source", "ml")
        outlook.setdefault("source_label", ML_SOURCE_LABEL)
    data.setdefault("tier", tiers.tier_of(result))
    data.setdefault("currency", None if result.is_synthetic else getattr(result.data_meta, "currency", None))
    return GlanceView.model_validate(data)


# ---------------------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------------------
def build_view(name: str, result: "ResearchResult", settings: "Settings", horizon: int | None = None,
               cache: "ResultCache | None" = None) -> Any:
    if name == "overview":
        return overview(result)
    if name == "forecasts":
        return forecasts(result, horizon)
    if name == "regimes":
        return regimes(result)
    if name == "importance":
        return importance(result)
    if name == "backtest":
        return backtest(result)
    if name == "notes":
        return notes(result, settings, cache)
    if name == "glance":
        return glance(result, horizon)
    raise KeyError(name)


__all__ = [
    "BADGE_PROVENANCE",
    "DATA_MODE_SYNTHETIC_DISPLAY",
    "FLIP_CALLOUT_TITLE",
    "ML_SOURCE_LABEL",
    "SYNTHETIC_BANNER_DISPLAY",
    "VIEW_NAMES",
    "backtest",
    "build_view",
    "card_flip_warning",
    "data_mode_display",
    "dev_holdout_flips",
    "display_path",
    "flip_warning",
    "forecasts",
    "glance",
    "history_columns",
    "history_table",
    "history_tier_cells",
    "holdout_callout",
    "importance",
    "notes",
    "overview",
    "overview_callouts",
    "regimes",
    "run_header",
    "runs_index",
    "short_caveat",
    "status_strip",
    "synthetic_banner",
    "trade_log",
    "unique",
    "vt_head_to_head",
]
