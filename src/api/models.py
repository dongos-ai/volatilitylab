"""Pydantic models mirroring ``web/src/api/types.ts`` (same names, same snake_case fields).

Every endpoint declares one of these as its ``response_model``; view payloads are validated by
constructing the model once and are then served as the model's JSON (see :mod:`src.api.app`).

Numbers
-------
Every float is the pipeline's full-precision value. ``NaN`` and ``+/-inf`` become ``null``
(:data:`Num`), because JSON has no representation for them; nothing is rounded. Counts are ints.
A handful of fields that are typed ``number`` in ``types.ts`` are therefore nullable here; they
are only ``null`` when the pipeline itself produced a non-finite value.
"""

from __future__ import annotations

import math
import numbers
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from src.config import ModelName


def _finite_or_none(value: Any) -> Any:
    """Plain Python scalars: ``NaN``/``inf`` -> ``None``, numpy scalars -> ``int``/``float``/``bool``.

    Integers stay integers and strings stay strings; nothing is rounded.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        out = float(value)
        return out if math.isfinite(out) else None
    return value


#: A float that is ``None`` when missing or not finite.
Num = Annotated[float | None, BeforeValidator(_finite_or_none)]


class _Model(BaseModel):
    """Base: unknown fields are rejected so a typo never silently disappears from a payload."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------------------
Provenance = Literal["observed", "forecast", "out_of_sample", "simulated", "model_probability",
                     "retrospective", "warning"]
Tone = Literal["neutral", "positive", "negative", "warning"]
ColumnKind = Literal["text", "int", "number", "fraction_pct", "percent_value", "vol", "bps", "currency", "date",
                     "bool", "pvalue"]
Cell = Annotated[str | bool | int | float | None, BeforeValidator(_finite_or_none)]
RunAction = Literal["run", "refresh", "retrain"]
#: Depth of analysis the history allowed (see :class:`AnalysisTierInfo`).
AnalysisTier = Literal["full", "short", "basic"]
DataModeValue = Literal["market", "synthetic"]
WindowValue = Literal["All", "5y", "2y", "1y"]
ChartId = Literal[
    "price", "recent_forecast", "forecast", "fold_metric", "per_year", "rolling_coverage", "forecast_scatter",
    "regime_price", "regime_retrospective", "regime_probability", "regime_current_probabilities", "regime_profile",
    "regime_transitions", "regime_scatter", "vol_landscape_heatmap", "importance_features", "importance_groups",
    "equity", "drawdown", "exposure", "rolling_vol", "annual_returns", "cost_sensitivity",
]


class Column(_Model):
    key: str
    label: str
    kind: ColumnKind
    digits: int | None = None
    signed: bool = False
    better: Literal["lower", "higher"] | None = None
    help: str | None = None


class Table(_Model):
    id: str
    title: str | None = None
    caption: str | None = None
    columns: list[Column]
    rows: list[dict[str, Cell]]
    notes: dict[str, str] | None = None
    provenance: Provenance | None = None


class Fact(_Model):
    label: str
    value: str
    raw: Annotated[int | float | str | None, BeforeValidator(_finite_or_none)] = None
    sub: str | None = None
    help: str | None = None
    provenance: Provenance | None = None
    tone: Tone | None = None


class Message(_Model):
    kind: Literal["info", "success", "warning", "error"]
    title: str | None = None
    text: str
    extra: list[str] = Field(default_factory=list)
    details: str | None = None


class ChartRef(_Model):
    id: ChartId
    title: str
    subtitle: str | None = None
    provenance: Provenance | None = None
    params: dict[str, str | bool | int | float] = Field(default_factory=dict)
    display: list[Literal["window", "log", "baselines"]] = Field(default_factory=list)
    height: int | None = None
    alt: str


class DisplaySettings(_Model):
    window: WindowValue = "All"
    log: bool = False
    baselines: bool = True
    retrospective: bool = False


# ---------------------------------------------------------------------------------------
# GET /api/meta
# ---------------------------------------------------------------------------------------
class FormInputs(_Model):
    mode: DataModeValue
    ticker: str
    benchmark: str | None
    start: str
    end: str
    horizon: Literal[5, 20]
    model: ModelName
    target_vol_pct: float
    commission_bps: float
    slippage_bps: float
    rebalance_band_pct: float
    cash_rate_pct: float
    min_train_size: int
    calibration_size: int
    refit_every: int
    holdout_fraction: float
    n_states: int
    tune: bool
    point_model_training: Literal["all_observable", "before_calibration"]
    synthetic_seed: int


class Option(_Model):
    value: str | int
    label: str
    help: str | None = None


class ModelOption(Option):
    description_md: str


class TickerOption(_Model):
    symbol: str
    name: str
    label: str


class NumericLimit(_Model):
    min: float
    max: float
    step: float


class AppInfo(_Model):
    name: str
    version: str


class MetaOptions(_Model):
    modes: list[Option]
    tickers: list[TickerOption]
    benchmarks: list[Option]
    horizons: list[Option]
    models: list[ModelOption]
    refit_choices: list[int]
    point_model: list[Option]
    windows: list[WindowValue]


class Meta(_Model):
    app: AppInfo
    disclaimers: list[str]
    default_mode: DataModeValue
    defaults: FormInputs
    today: str
    min_start_date: str
    options: MetaOptions
    limits: dict[str, NumericLimit]
    field_help: dict[str, str]
    glossary: dict[str, str]
    frontend_built: bool


class TickerValidation(_Model):
    ok: bool
    symbol: str | None
    error: str | None
    known_name: str | None


class TickerSearchResult(_Model):
    """One match of ``GET /api/tickers/search``. ``symbol`` is exactly as the provider lists it."""

    symbol: str
    name: str
    type: Literal["stock", "etf"]
    exchange: str | None
    currency: str | None
    in_builtin_list: bool


class TickerSearchResponse(_Model):
    query: str
    results: list[TickerSearchResult]
    #: "yahoo": online search; "builtin": the built-in list only; "mixed": both.
    source: Literal["yahoo", "builtin", "mixed"]
    note: str | None


# ---------------------------------------------------------------------------------------
# Runs and jobs
# ---------------------------------------------------------------------------------------
class RunRequest(_Model):
    inputs: FormInputs
    action: RunAction


class RunResponse(_Model):
    status: Literal["cached", "queued", "running", "invalid", "busy"]
    run_id: str | None = None
    job_id: str | None = None
    errors: list[str] = Field(default_factory=list)
    hints: list[str] = Field(default_factory=list)
    messages: list[Message] = Field(default_factory=list)


class Job(_Model):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    action: RunAction
    ticker: str
    mode: DataModeValue
    progress: float
    message: str
    run_id: str | None
    error: Message | None
    messages: list[Message]
    created_at: str
    finished_at: str | None


class CachedRun(_Model):
    run_id: str
    cache_key: str
    ticker: str
    mode: DataModeValue
    horizon: int
    model_label: str
    created_at: str
    active: bool


class RunsIndex(_Model):
    active_run_id: str | None
    cached: list[CachedRun]
    history: Table


class TierRequirements(_Model):
    """Usable daily sessions each tier needs with the run's settings."""

    full: int
    short: int
    basic: int


class AnalysisTierInfo(_Model):
    """How deep the analysis could go with the available history (``ResearchResult.tier_info``)."""

    tier: AnalysisTier
    label: str
    sessions: int
    first_session: str
    explanation: str
    requirements: TierRequirements


class StatusStrip(_Model):
    ticker: str
    data_mode: str
    is_synthetic: bool
    first_session: str | None
    last_session: str | None
    provider: str
    provider_version: str
    retrieved_at: str | None
    from_cache: bool
    #: Null in a basic analysis (no model, so no training cutoff, calibration or holdout).
    training_cutoff: str | None
    training_cutoff_label_date: str | None
    calibration_start: str | None
    calibration_end: str | None
    latest_model_note: str
    holdout_start: str | None
    holdout_end: str | None
    run_id: str
    created_at: str
    config_hash: str
    horizon: int
    model: str
    model_label: str
    tier: AnalysisTier
    tier_label: str
    #: Listing currency from the provider unchanged ("USD", "GBp" = pence, "JPY", ...); null for
    #: synthetic data or when the provider did not report it.
    currency: str | None
    exchange: str | None
    instrument_type: str | None


class RunHeader(_Model):
    run_id: str
    is_synthetic: bool
    synthetic_banner: str | None
    status: StatusStrip
    horizons: list[int]
    selected_horizon: int
    inputs: FormInputs
    messages: list[Message]
    timings: dict[str, Num]
    tier: AnalysisTierInfo
    #: Views with content for this run (a basic analysis: overview and notes only).
    available_views: list[str]


# ---------------------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------------------
class Card(_Model):
    key: str
    label: str
    value: str
    sub: str
    help: str
    badge: str
    provenance: Provenance
    tone: Tone
    raw: Num
    details: dict[str, Any]


class WarningGroup(_Model):
    group: str
    items: list[str]


class DataNotes(_Model):
    adjustment: str
    notes: list[str]
    quality: Table


class OverviewCharts(_Model):
    price: ChartRef
    #: Null in a basic analysis (no model, so no out-of-sample forecasts).
    recent_forecast: ChartRef | None


class OverviewView(_Model):
    cards: list[Card]
    findings: list[str]
    warning_groups: list[WarningGroup]
    data_notes: DataNotes
    charts: OverviewCharts
    scene: Literal["volatility_landscape"] = "volatility_landscape"
    #: Caveats that change how a card must be read (e.g. development and holdout pointing in
    #: opposite directions), shown next to the cards. The same text stays in ``Card.details``.
    callouts: list[Message] = Field(default_factory=list)


class LatestForecastPanel(_Model):
    horizon: int
    date: str
    point: Num
    lower: Num
    upper: Num
    coverage: Num
    hist_vol: Num
    ewma_vol: Num
    train_start: str
    train_end: str
    train_end_label_date: str
    cal_start: str
    cal_end: str
    n_cal: int
    n_train: int
    cal_model_train_end: str | None
    point_model_training: str
    point_model_training_label: str
    facts: list[Fact]
    warnings: list[str]


class ComparisonVerdict(_Model):
    baseline: str
    baseline_label: str
    improvement_pct: Num
    pvalue: Num
    verdict: str
    n: int
    start: str | None
    end: str | None
    sentence: str


class ForecastTarget(_Model):
    formula: str
    definition_md: str
    units_note: str


class GjrHoldout(_Model):
    reason: str | None
    n: int
    refits: int | None = None
    min_returns: int | None = None
    max_returns: int | None = None
    start: str | None = None
    end: str | None = None
    ml_qlike: Num = None
    gjr_qlike: Num = None
    delta: Num = None
    improvement_pct: Num = None
    lo: Num = None
    hi: Num = None
    block: int | None = None
    draws: int | None = None
    seed: int | None = None


class HoldoutSection(_Model):
    gjr: GjrHoldout | None = None
    summary: str
    verdicts: list[ComparisonVerdict]
    callout: Message
    losses: Table
    comparison: Table


class DevelopmentSection(_Model):
    note: str
    losses: Table
    comparison: Table
    verdicts: list[ComparisonVerdict]


class FoldsSection(_Model):
    table: Table
    metrics: list[Option]


class YearsSection(_Model):
    table: Table
    weak_periods: list[str]


class IntervalsSection(_Model):
    explanation: str
    holdout: list[Fact]
    development: list[Fact]
    by_fold: Table
    warnings: list[str]
    segments: list[Option]


class ModelSection(_Model):
    label: str
    description_md: str
    qlike_convention: str
    dm_note: str
    protocol: list[Fact]


class ForecastsCharts(_Model):
    forecast: ChartRef
    fold_metric: ChartRef
    per_year: ChartRef
    rolling_coverage: ChartRef
    forecast_scatter: ChartRef


class ForecastsView(_Model):
    horizon: int
    horizons: list[int]
    horizon_note: str | None
    target: ForecastTarget
    latest: LatestForecastPanel
    holdout: HoldoutSection
    development: DevelopmentSection
    folds: FoldsSection
    years: YearsSection
    intervals: IntervalsSection
    tuning: Table | None
    refits: Table
    model: ModelSection
    charts: ForecastsCharts


class RegimeStateProbability(_Model):
    state_id: int
    label: str
    display: str
    probability: Num


class RegimeCurrent(_Model):
    date: str | None
    state_id: int | None
    label: str | None
    display: str | None
    probability: Num
    probabilities: list[RegimeStateProbability]
    fit_train_start: str | None
    fit_train_end: str | None
    method: str


class RegimeState(_Model):
    state_id: int
    label: str
    display: str
    color_index: int


class RegimesCharts(_Model):
    regime_price: ChartRef
    regime_retrospective: ChartRef | None
    regime_probability: ChartRef
    regime_current_probabilities: ChartRef
    regime_profile: ChartRef
    regime_transitions: ChartRef | None
    regime_scatter: ChartRef


class RegimesView(_Model):
    current: RegimeCurrent
    disclaimer: str
    retrospective_label: str
    retrospective_available: bool
    states: list[RegimeState]
    profiles: Table
    label_rules: list[str]
    transitions: Table | None
    transition_counts: Table | None
    transitions_note: str | None
    durations: Table
    refits: Table
    warnings: list[str]
    method_summary: str
    charts: RegimesCharts
    scene: Literal["regime_space"] = "regime_space"


class LeadingFeature(_Model):
    feature: str
    group: str
    formula: str
    lookback: int | None
    description: str
    mean_increase: Num


class ImportanceCharts(_Model):
    features: ChartRef | None
    groups: ChartRef | None


class ImportanceView(_Model):
    available: bool
    reason: str | None
    horizon: int
    facts: list[Fact]
    features: Table | None
    groups: Table | None
    leading: list[LeadingFeature]
    caveats: list[str]
    audit_note: str
    error_bar_note: str
    feature_docs: Table
    charts: ImportanceCharts


class BacktestPeriod(_Model):
    start: str
    end: str
    holdout_start: str | None
    n_days: int


class MetricDefinition(_Model):
    key: str
    label: str
    definition: str


class BacktestCharts(_Model):
    equity: ChartRef
    drawdown: ChartRef
    exposure: ChartRef
    rolling_vol: ChartRef
    annual_returns: ChartRef
    cost_sensitivity: ChartRef


class BacktestView(_Model):
    strategies: list[Option]
    assumptions: list[Fact]
    conventions_md: str
    interpretation: str
    comparison_sentence: str
    period: BacktestPeriod
    metrics_net: Table
    metrics_gross: Table
    gross_vs_net: Table
    metrics_holdout: Table | None
    holdout_note: str | None
    risk_sizing: Table
    annual_returns: Table
    cost_sensitivity: Table
    cost_metrics: list[Option]
    metric_definitions: list[MetricDefinition]
    warnings: list[str]
    charts: BacktestCharts
    #: ``"warning"`` when sizing with the ML forecast gave a lower net Sharpe ratio than sizing with
    #: historical volatility over the full period or the holdout sub-period, else ``"info"``.
    comparison_level: Literal["info", "warning"] = "info"


class TradeLog(_Model):
    strategy: str
    label: str
    table: Table


class ExportFile(_Model):
    name: str
    label: str
    filename: str
    media_type: str
    url: str
    #: What the file contains (from ``src.reporting.exports.FILE_DESCRIPTIONS``), sentence case.
    description: str | None = None


class ResearchNote(_Model):
    question: str
    answer_md: str


class ManifestSection(_Model):
    facts: list[Fact]
    dependencies: Table
    json_url: str


class DocLink(_Model):
    label: str
    path: str
    present: bool


class GlossaryEntry(_Model):
    term: str
    definition: str


class NotesView(_Model):
    research_notes: list[ResearchNote]
    findings: list[str]
    hypotheses: list[str]
    manifest: ManifestSection
    recent_runs: Table
    exports: list[ExportFile]
    bundle: ExportFile
    docs: list[DocLink]
    glossary: list[GlossaryEntry]


# ---------------------------------------------------------------------------------------
# 3D scenes
# ---------------------------------------------------------------------------------------
class LandscapeLatest(_Model):
    date: str
    horizon: int
    point: Num
    lower: Num
    upper: Num
    coverage: Num
    trailing: dict[str, Num]


class VolatilityLandscapeScene(_Model):
    scene: Literal["volatility_landscape"] = "volatility_landscape"
    provenance: Literal["observed", "simulated"]
    dates: list[str]
    windows: list[int]
    z: list[list[Num]]
    latest: LandscapeLatest
    sampling_note: str
    alt: str


class RegimeSpacePoint(_Model):
    date: str
    x: Num
    y: Num
    z: Num
    state_id: int


class RegimeSpaceCurrent(RegimeSpacePoint):
    probability: Num


class SceneAxis(_Model):
    key: str
    label: str
    kind: ColumnKind


class RegimeSpaceState(_Model):
    state_id: int
    label: str
    display: str
    color_index: int
    glyph: str
    n: int


class RegimeSpaceScene(_Model):
    scene: Literal["regime_space"] = "regime_space"
    provenance: Literal["out_of_sample", "simulated"]
    axes: list[SceneAxis]
    points: list[RegimeSpacePoint]
    states: list[RegimeSpaceState]
    current: RegimeSpaceCurrent
    sampling_note: str
    alt: str


# ---------------------------------------------------------------------------------------
# Trader-facing summary: GET /api/runs/{run_id}/glance (built by src.reporting.glance)
# ---------------------------------------------------------------------------------------
VolLevel = Literal["low", "normal", "elevated", "high"]
EvidenceGrade = Literal["stronger", "mixed", "weak", "unavailable"]


class GlanceOutlook(_Model):
    level: VolLevel
    label: str
    forecast_vol: Num
    #: What ``forecast_vol`` is: the tested ML forecast, or (basic analysis) the simple EWMA estimate.
    source: Literal["ml", "ewma"]
    source_label: str
    lower: Num
    upper: Num
    coverage: Num
    trailing_vol_20: Num
    long_run_median_vol: Num
    forecast_percentile: Num
    trailing_percentile: Num
    history_start: str | None
    sentence: str


class GlanceExpectedMove(_Model):
    horizon: int
    sigma_pct: Num
    low_pct: Num
    high_pct: Num
    price_basis: Num
    price_move: Num
    price_low: Num
    price_high: Num
    sentence: str
    caveat: str


class GlanceRegime(_Model):
    state_id: int | None
    display: str | None
    plain: str
    probability: Num
    sentence: str
    disclaimer: str


class GlanceEvidence(_Model):
    grade: EvidenceGrade
    label: str
    sentence: str
    details: list[str]


class GlanceSizing(_Model):
    target_vol: Num
    max_weight: Num
    forecast_vol: Num
    hist_vol: Num
    ml_weight: Num
    hist_weight: Num
    last_close: Num
    sentence: str
    caveat: str
    backtest_sentence: str


class GlanceView(_Model):
    ticker: str
    is_synthetic: bool
    last_session: str
    horizon: int
    headline: str
    outlook: GlanceOutlook
    expected_move: GlanceExpectedMove
    regime: GlanceRegime
    evidence: GlanceEvidence
    sizing: GlanceSizing
    caveats: list[str]
    data_note: str
    tier: AnalysisTier
    #: Listing currency of the price values (price_basis, price_move, last_close); null if unknown.
    currency: str | None


# ---------------------------------------------------------------------------------------
# Watchlist / compare: POST/GET /api/watchlist, GET /api/watchlist/{batch_id}[/events]
# ---------------------------------------------------------------------------------------
class WatchlistRequest(_Model):
    tickers: list[str]
    inputs: FormInputs


class WatchlistResponse(_Model):
    status: Literal["queued", "busy", "invalid"]
    batch_id: str | None = None
    job_id: str | None = None
    errors: list[str] = Field(default_factory=list)


class WatchlistRow(_Model):
    ticker: str
    status: Literal["pending", "running", "done", "failed"]
    run_id: str | None
    error: str | None
    is_synthetic: bool
    last_session: str | None
    last_close: Num
    trailing_vol_20: Num
    forecast_vol: Num
    lower: Num
    upper: Num
    vol_level: VolLevel | None
    forecast_percentile: Num
    expected_move_pct: Num
    regime_display: str | None
    regime_probability: Num
    evidence_grade: EvidenceGrade | None
    evidence_label: str | None
    tier: AnalysisTier | None
    currency: str | None


class WatchlistBatch(_Model):
    batch_id: str
    status: Literal["queued", "running", "done", "failed"]
    horizon: int
    mode: DataModeValue
    progress: float
    message: str
    created_at: str
    finished_at: str | None
    rows: list[WatchlistRow]


class WatchlistIndex(_Model):
    active: WatchlistBatch | None
    recent: list[WatchlistBatch]


# ---------------------------------------------------------------------------------------
# Errors and health
# ---------------------------------------------------------------------------------------
class ApiError(_Model):
    status: int
    error: Message


class Health(_Model):
    """``GET /api/health`` (not part of types.ts; used by the Docker health check)."""

    status: Literal["ok"]
    version: str
    frontend_built: bool

