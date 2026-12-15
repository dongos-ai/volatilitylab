/**
 * API contract between the FastAPI backend (src/api/) and the React frontend (web/).
 *
 * This file is the single source of truth for response and request shapes. The backend mirrors
 * every interface with a Pydantic model of the same name and field names (snake_case on both
 * sides), used as the endpoint's response_model.
 *
 * Numbers: every numeric value is the pipeline's full-precision float (never pre-rounded).
 * Volatility and return values are DECIMALS (0.2 = 20 %). Formatting for display happens in the
 * frontend, guided by Column.kind, EXCEPT where a field is explicitly a display string (e.g.
 * Card.value, produced by src/reporting/summary.py) -- those are passed through unchanged.
 * Dates are ISO "YYYY-MM-DD" strings; timestamps are ISO-8601 UTC strings.
 */

// ---------------------------------------------------------------------------------------
// Shared primitives
// ---------------------------------------------------------------------------------------

/** Where a value comes from. Rendered as a ProvenanceMark (glyph + label + colour). */
export type Provenance =
  | "observed"
  | "forecast"
  | "out_of_sample"
  | "simulated"
  | "model_probability"
  | "retrospective"
  | "warning";

export type Tone = "neutral" | "positive" | "negative" | "warning";

/**
 * How the frontend formats a cell:
 *  text          plain string
 *  int           integer with thousands separators
 *  number        decimal number, `digits` decimals (default 2)
 *  fraction_pct  a fraction shown as a percentage (0.1234 -> "12.34 %"), `digits` decimals (default 2)
 *  percent_value a value ALREADY in percent units (25.8 -> "25.8 %")
 *  vol           annualised volatility decimal shown as a percentage (0.2 -> "20.0 %")
 *  bps           basis points
 *  currency      money, 0 decimals, thousands separators
 *  date          ISO date string
 *  bool          yes / no
 *  pvalue        p-value (< 0.001 shown as "< 0.001")
 * `signed: true` means gains/losses: show an explicit +/- sign AND an up/down icon (never colour alone).
 * `better: "lower" | "higher"` marks loss-type columns so the UI can say which direction is better.
 */
export type ColumnKind =
  | "text"
  | "int"
  | "number"
  | "fraction_pct"
  | "percent_value"
  | "vol"
  | "bps"
  | "currency"
  | "date"
  | "bool"
  | "pvalue";

export interface Column {
  key: string;
  label: string;
  kind: ColumnKind;
  digits?: number | null;
  signed?: boolean;
  better?: "lower" | "higher" | null;
  help?: string | null;
}

export type Cell = string | number | boolean | null;

export interface Table {
  id: string;
  title?: string | null;
  caption?: string | null;
  columns: Column[];
  rows: Record<string, Cell>[];
  /** Per-cell explanations, e.g. why a metric is "not available": rows[i][key] -> note. */
  notes?: Record<string, string> | null;
  provenance?: Provenance | null;
}

/** A labelled single value (fact sheet entry). */
export interface Fact {
  label: string;
  /** Display string (already formatted by the backend when it came from src/reporting). */
  value: string;
  raw?: number | string | null;
  sub?: string | null;
  help?: string | null;
  provenance?: Provenance | null;
  tone?: Tone | null;
}

export interface Message {
  kind: "info" | "success" | "warning" | "error";
  title?: string | null;
  text: string;
  extra?: string[];
  details?: string | null;
}

/** Reference to a server-rendered Plotly figure: GET /api/runs/{run_id}/charts/{id}?{params + display}. */
export type ChartId =
  | "price"
  | "recent_forecast"
  | "forecast"
  | "fold_metric"
  | "per_year"
  | "rolling_coverage"
  | "forecast_scatter"
  | "regime_price"
  | "regime_retrospective"
  | "regime_probability"
  | "regime_current_probabilities"
  | "regime_profile"
  | "regime_transitions"
  | "regime_scatter"
  | "vol_landscape_heatmap"
  | "importance_features"
  | "importance_groups"
  | "equity"
  | "drawdown"
  | "exposure"
  | "rolling_vol"
  | "annual_returns"
  | "cost_sensitivity";

export interface ChartRef {
  id: ChartId;
  title: string;
  subtitle?: string | null;
  provenance?: Provenance | null;
  /** Chart-specific query parameters (e.g. {horizon: 20, metric: "qlike"}). */
  params?: Record<string, string | number | boolean>;
  /** Which display settings affect this chart (the frontend appends them to the query). */
  display?: ("window" | "log" | "baselines")[];
  height?: number | null;
  /** Plain-language text alternative describing what the chart shows (accessibility). */
  alt: string;
}

/** Display-only settings. Never trigger a pipeline run. */
export interface DisplaySettings {
  window: "All" | "5y" | "2y" | "1y";
  log: boolean;
  baselines: boolean;
  retrospective: boolean;
}

// ---------------------------------------------------------------------------------------
// GET /api/meta
// ---------------------------------------------------------------------------------------

/** The research form (same fields, limits and semantics as the former research form). */
export interface FormInputs {
  mode: "market" | "synthetic";
  ticker: string;
  benchmark: string | null; // null = no benchmark features
  start: string; // ISO date
  end: string; // ISO date
  horizon: 5 | 20;
  model: "gbm_qlike" | "gbm_logvol" | "har_ridge" | "har_qlike";
  target_vol_pct: number; // 5..30
  commission_bps: number;
  slippage_bps: number;
  rebalance_band_pct: number; // 0..20
  cash_rate_pct: number; // 0..10
  min_train_size: number;
  calibration_size: number;
  refit_every: number;
  holdout_fraction: number; // 0.15..0.5
  n_states: number; // 2..8
  tune: boolean;
  point_model_training: "all_observable" | "before_calibration";
  synthetic_seed: number;
}

export interface Option<T extends string | number = string> {
  value: T;
  label: string;
  help?: string | null;
}

export interface NumericLimit {
  min: number;
  max: number;
  step: number;
}

export interface Meta {
  app: { name: string; version: string };
  /** Always shown: research & education only, not investment advice, end-of-day data (not live). */
  disclaimers: string[];
  default_mode: "market" | "synthetic";
  defaults: FormInputs;
  today: string;
  min_start_date: string;
  options: {
    modes: Option<"market" | "synthetic">[];
    tickers: { symbol: string; name: string; label: string }[];
    benchmarks: Option[]; // includes {value: "", label: "None (no benchmark features)"}
    horizons: Option<number>[];
    models: (Option<string> & { description_md: string })[];
    refit_choices: number[];
    point_model: Option<string>[];
    windows: DisplaySettings["window"][];
  };
  limits: Record<string, NumericLimit>;
  /** Help text for every form field, keyed by FormInputs field name. */
  field_help: Record<string, string>;
  /** Plain-language definitions used as tooltips everywhere. */
  glossary: Record<string, string>;
  /** Backend capabilities: e.g. whether web/dist was found. */
  frontend_built: boolean;
}

// GET /api/tickers/validate?symbol=
export interface TickerValidation {
  ok: boolean;
  symbol: string | null;
  error: string | null;
  known_name: string | null;
}

// ---------------------------------------------------------------------------------------
// Runs and jobs
// ---------------------------------------------------------------------------------------

export type RunAction = "run" | "refresh" | "retrain";

// POST /api/runs  body: RunRequest
export interface RunRequest {
  inputs: FormInputs;
  action: RunAction;
}

/**
 * 200: {status: "cached", run_id, messages}   -- identical config already computed (action "run")
 * 202: {status: "queued"|"running", job_id}   -- a pipeline job was started
 * 422: {status: "invalid", errors, hints}      -- form validation failed; nothing ran
 * 409: {status: "busy", job_id}                -- another job is running (one at a time)
 */
export interface RunResponse {
  status: "cached" | "queued" | "running" | "invalid" | "busy";
  run_id?: string | null;
  job_id?: string | null;
  errors?: string[];
  hints?: string[];
  messages?: Message[];
}

// GET /api/jobs/{job_id}  (also streamed as Server-Sent Events by GET /api/jobs/{job_id}/events)
export interface Job {
  job_id: string;
  status: "queued" | "running" | "succeeded" | "failed";
  action: RunAction;
  ticker: string;
  mode: "market" | "synthetic";
  progress: number; // 0..1
  message: string;
  run_id: string | null;
  error: Message | null;
  messages: Message[];
  created_at: string;
  finished_at: string | null;
}

export interface CachedRun {
  run_id: string;
  cache_key: string;
  ticker: string;
  mode: "market" | "synthetic";
  horizon: number;
  model_label: string;
  created_at: string;
  active: boolean;
}

// GET /api/runs
export interface RunsIndex {
  active_run_id: string | null;
  cached: CachedRun[]; // in-memory LRU, most recent first (max 3)
  history: Table; // SQLite experiment store, newest first
}

/** Status strip: shown at the top of EVERY view. */
export interface StatusStrip {
  ticker: string;
  data_mode: string; // "Market data" | "SYNTHETIC DEMO DATA"
  is_synthetic: boolean;
  first_session: string;
  last_session: string; // end-of-day, never "live"
  provider: string;
  provider_version: string;
  retrieved_at: string;
  from_cache: boolean;
  training_cutoff: string | null; // last training row of the latest forecast model (null: basic analysis, no model)
  training_cutoff_label_date: string | null; // when that row's label became observable
  calibration_start: string | null;
  calibration_end: string | null;
  latest_model_note: string;
  holdout_start: string | null;
  holdout_end: string | null;
  run_id: string;
  created_at: string;
  config_hash: string;
  horizon: number;
  model: string;
  model_label: string;
  /** Depth of analysis the history allowed (see AnalysisTierInfo). */
  tier: AnalysisTier;
  tier_label: string; // "Full analysis" | "Short-history analysis" | "Basic analysis"
  /** Listing currency from the provider, e.g. "USD", "GBp" (pence), "JPY"; null for synthetic data. */
  currency: string | null;
  exchange: string | null; // e.g. "NasdaqGS", "LSE"
  instrument_type: string | null; // provider's type, e.g. "EQUITY", "ETF"
}

// GET /api/runs/{run_id}
export interface RunHeader {
  run_id: string;
  is_synthetic: boolean;
  synthetic_banner: string | null; // non-null for synthetic runs, shown in every view
  status: StatusStrip;
  horizons: number[]; // computed horizons (e.g. [5, 20])
  selected_horizon: number;
  inputs: FormInputs; // the form values that produced this run
  messages: Message[]; // e.g. success / cached notices from the last action
  timings: Record<string, number>;
  tier: AnalysisTierInfo;
  /** Views that have content for this run (a basic analysis has no forecasts/regimes/importance/backtest views). */
  available_views: string[];
}

// ---------------------------------------------------------------------------------------
// Views: GET /api/runs/{run_id}/<view>
// ---------------------------------------------------------------------------------------

export interface Card {
  key: string;
  label: string;
  value: string; // display string from src/reporting/summary.overview_cards
  sub: string;
  help: string;
  badge: string; // original badge text
  provenance: Provenance;
  tone: Tone;
  raw: number | null;
  details: Record<string, unknown>;
}

export interface WarningGroup {
  group: string; // "Data quality" | "Forecast uncertainty & calibration" | "Model performance" | "Regime model" | "Backtest" | "Other"
  items: string[];
}

export interface OverviewView {
  cards: Card[]; // 7 for full/short analyses; fewer for a basic analysis (only what can be computed)
  findings: string[]; // measured findings (numbers + dates)
  warning_groups: WarningGroup[];
  data_notes: { adjustment: string; notes: string[]; quality: Table };
  charts: { price: ChartRef; recent_forecast: ChartRef | null }; // no recent forecasts in a basic analysis
  /** The hero scene id for this view. */
  scene: "volatility_landscape";
  /**
   * Notes that must be visible next to the cards rather than inside a card's details, e.g. the
   * development/holdout direction-flip caveat. Optional (older servers omit it).
   */
  callouts?: Message[];
}

export interface LatestForecastPanel {
  horizon: number;
  date: string;
  point: number;
  lower: number;
  upper: number;
  coverage: number;
  hist_vol: number;
  ewma_vol: number;
  train_start: string;
  train_end: string;
  train_end_label_date: string;
  cal_start: string;
  cal_end: string;
  n_cal: number;
  n_train: number;
  cal_model_train_end: string | null;
  point_model_training: string;
  point_model_training_label: string;
  facts: Fact[];
  warnings: string[];
}

export interface ComparisonVerdict {
  baseline: string; // "hist" | "ewma"
  baseline_label: string;
  improvement_pct: number | null;
  pvalue: number | null;
  verdict: string; // "better" | "worse" | "no clear difference"
  n: number;
  start: string | null;
  end: string | null;
  sentence: string;
}

/** Matched holdout dates only. Missing fits make the entire comparison unavailable. */
export interface GjrHoldout {
  reason: string | null;
  n: number;
  refits: number | null;
  min_returns: number | null;
  max_returns: number | null;
  start: string | null;
  end: string | null;
  ml_qlike: number | null;
  gjr_qlike: number | null;
  delta: number | null;
  improvement_pct: number | null;
  lo: number | null;
  hi: number | null;
  block: number | null;
  draws: number | null;
  seed: number | null;
}

export interface ForecastsView {
  horizon: number;
  horizons: number[];
  /** Present when the selected horizon is 5: says 20 was also computed for the backtest. */
  horizon_note: string | null;
  target: { formula: string; definition_md: string; units_note: string };
  latest: LatestForecastPanel;
  holdout: {
    gjr: GjrHoldout | null;
    summary: string; // EvaluationSummary.headline.summary
    verdicts: ComparisonVerdict[];
    callout: Message;
    losses: Table;
    comparison: Table;
  };
  development: {
    note: string; // optimistic / no-tuning note
    losses: Table;
    comparison: Table;
    verdicts: ComparisonVerdict[];
  };
  folds: { table: Table; metrics: Option[] }; // metric options for the fold chart
  years: { table: Table; weak_periods: string[] };
  intervals: {
    explanation: string; // why realised coverage can differ from nominal
    holdout: Fact[];
    development: Fact[];
    by_fold: Table;
    warnings: string[];
    segments: Option[]; // for the rolling-coverage chart
  };
  tuning: Table | null;
  refits: Table;
  model: { label: string; description_md: string; qlike_convention: string; dm_note: string; protocol: Fact[] };
  charts: {
    forecast: ChartRef;
    fold_metric: ChartRef;
    per_year: ChartRef;
    rolling_coverage: ChartRef;
    forecast_scatter: ChartRef;
  };
}

export interface RegimeStateProbability {
  state_id: number;
  label: string;
  display: string; // "S2 · Moderate-vol uptrend"
  probability: number;
}

export interface RegimesView {
  current: {
    date: string;
    state_id: number;
    label: string;
    display: string;
    probability: number;
    probabilities: RegimeStateProbability[];
    fit_train_start: string | null;
    fit_train_end: string | null;
    method: string;
  };
  disclaimer: string;
  retrospective_label: string;
  retrospective_available: boolean;
  states: { state_id: number; label: string; display: string; color_index: number }[];
  profiles: Table;
  label_rules: string[]; // why each description was chosen (from label_thresholds)
  transitions: Table | null;
  transition_counts: Table | null;
  transitions_note: string | null; // explanation when transitions are unavailable
  durations: Table;
  refits: Table;
  warnings: string[];
  method_summary: string;
  charts: {
    regime_price: ChartRef;
    regime_retrospective: ChartRef | null;
    regime_probability: ChartRef;
    regime_current_probabilities: ChartRef;
    regime_profile: ChartRef;
    regime_transitions: ChartRef | null;
    regime_scatter: ChartRef; // flat twin of the 3D state-space scene
  };
  scene: "regime_space";
}

export interface ImportanceView {
  available: boolean;
  reason: string | null; // why importance is not available
  horizon: number;
  facts: Fact[]; // evaluation period, metric, n_eval, repeats, block length, models
  features: Table | null;
  groups: Table | null;
  leading: { feature: string; group: string; formula: string; lookback: number; description: string; mean_increase: number }[];
  caveats: string[];
  audit_note: string;
  error_bar_note: string;
  feature_docs: Table;
  charts: { features: ChartRef | null; groups: ChartRef | null };
}

export interface BacktestView {
  strategies: Option[]; // buy_hold, vt_hist, vt_ml with display labels
  assumptions: Fact[];
  conventions_md: string; // full execution / exit-cost / adjusted-price / cost disclosures
  interpretation: string; // lower exposure does not prove forecasting skill
  comparison_sentence: string; // ML vs historical-vol targeting in words (negative results included)
  /** How prominently to show comparison_sentence: "warning" when the result is unfavourable. Optional. */
  comparison_level?: "info" | "warning" | null;
  period: { start: string; end: string; holdout_start: string | null; n_days: number };
  metrics_net: Table;
  metrics_gross: Table;
  gross_vs_net: Table;
  metrics_holdout: Table | null;
  holdout_note: string | null;
  risk_sizing: Table;
  annual_returns: Table;
  cost_sensitivity: Table;
  cost_metrics: Option[]; // sharpe / cagr / total_cost
  metric_definitions: { key: string; label: string; definition: string }[];
  warnings: string[];
  charts: {
    equity: ChartRef;
    drawdown: ChartRef;
    exposure: ChartRef;
    rolling_vol: ChartRef;
    annual_returns: ChartRef;
    cost_sensitivity: ChartRef;
  };
}

// GET /api/runs/{run_id}/backtest/trades?strategy=vt_ml
export interface TradeLog {
  strategy: string;
  label: string;
  table: Table;
}

export interface ExportFile {
  name: string; // e.g. "predictions_h20", "bundle"
  label: string;
  filename: string; // synthetic runs are prefixed "SYNTHETIC_DEMO_DATA_"
  media_type: string;
  url: string; // /api/runs/{run_id}/exports/{name}
  /** One line on what the file contains. Optional (older servers omit it). */
  description?: string | null;
}

export interface NotesView {
  research_notes: { question: string; answer_md: string }[]; // exactly the 8 spec questions
  findings: string[]; // measured findings
  hypotheses: string[]; // "Hypothesis: ..." / "Future work: ..."
  manifest: { facts: Fact[]; dependencies: Table; json_url: string };
  recent_runs: Table;
  exports: ExportFile[];
  bundle: ExportFile;
  docs: { label: string; path: string; present: boolean }[];
  glossary: { term: string; definition: string }[];
}

// ---------------------------------------------------------------------------------------
// 3D scenes: GET /api/runs/{run_id}/scenes/{scene_id}. The same arrays feed the flat views.
// ---------------------------------------------------------------------------------------

export interface VolatilityLandscapeScene {
  scene: "volatility_landscape";
  provenance: "observed" | "simulated";
  dates: string[]; // columns (sampled sessions, oldest -> newest)
  windows: number[]; // rows: [5, 10, 20, 60] trailing sessions
  /** z[i][j] = trailing realised vol (decimal) for windows[i] at dates[j]; null if undefined. */
  z: (number | null)[][];
  latest: {
    date: string;
    horizon: number;
    point: number;
    lower: number;
    upper: number;
    coverage: number;
    trailing: Record<string, number | null>; // window -> latest trailing vol
  };
  sampling_note: string; // e.g. "every 2nd session of the last 504"
  alt: string;
}

export interface RegimeSpacePoint {
  date: string;
  x: number; // annualised vol (decimal)
  y: number; // 60-session momentum (log return)
  z: number; // drawdown from 252-session high (decimal, <= 0)
  state_id: number;
}

export interface RegimeSpaceScene {
  scene: "regime_space";
  provenance: "out_of_sample" | "simulated";
  axes: { key: string; label: string; kind: ColumnKind }[]; // x, y, z
  points: RegimeSpacePoint[]; // causal out-of-sample assignments (possibly sub-sampled)
  states: { state_id: number; label: string; display: string; color_index: number; glyph: string; n: number }[];
  current: RegimeSpacePoint & { probability: number };
  sampling_note: string;
  alt: string;
}

export type Scene = VolatilityLandscapeScene | RegimeSpaceScene;

// ---------------------------------------------------------------------------------------
// Errors: every non-2xx response has this body.
// ---------------------------------------------------------------------------------------
export interface ApiError {
  status: number;
  error: Message;
}

// ---------------------------------------------------------------------------------------
// Trader-facing summary ("At a glance" + trader tools): GET /api/runs/{run_id}/glance[?horizon=]
//
// Decision SUPPORT, never a trade signal: nothing here says buy/sell/hold. Every derived number
// (percentiles, expected move, rule weights) is computed in Python from the run's pipeline
// outputs by src/reporting/glance.py (pure, unit-tested) and labelled with its assumptions.
// ---------------------------------------------------------------------------------------

/** Where the forecast sits against the stock's own history of trailing 20-session volatility. */
export type VolLevel = "low" | "normal" | "elevated" | "high";

/** Strength of the out-of-sample evidence that the ML forecast beats simple baselines. */
export type EvidenceGrade = "stronger" | "mixed" | "weak" | "unavailable";

export interface GlanceOutlook {
  level: VolLevel;
  label: string; // plain words, e.g. "Higher than usual"
  forecast_vol: number; // annualised decimal
  /** What forecast_vol is: the tested ML forecast, or (basic analysis) the simple EWMA estimate. */
  source: "ml" | "ewma";
  source_label: string; // e.g. "ML forecast" | "Simple estimate (EWMA), not a tested model"
  lower: number | null; // 80 % interval bounds (decimals); null when no interval could be calibrated
  upper: number | null;
  coverage: number | null; // nominal interval coverage, e.g. 0.8
  trailing_vol_20: number | null; // last observed 20-session vol
  long_run_median_vol: number | null; // median of trailing 20-session vol over the history
  forecast_percentile: number | null; // 0..100: share of history's rv_20 values below the forecast
  trailing_percentile: number | null; // 0..100 for the latest trailing value
  history_start: string | null; // first date of the comparison history
  sentence: string; // one plain-English sentence with the numbers
}

export interface GlanceExpectedMove {
  horizon: number; // sessions
  sigma_pct: number; // one-standard-deviation move over the horizon, decimal (forecast_vol * sqrt(h/252))
  low_pct: number | null; // same from the interval's lower / upper vol (null without an interval)
  high_pct: number | null;
  price_basis: number | null; // last reported close used for price conversion
  price_move: number | null; // price_basis * sigma_pct
  price_low: number | null;
  price_high: number | null;
  sentence: string; // "A typical 20-session move is about ±4.6 % (±$34) ..." — size, not direction
  caveat: string; // fat tails / not a direction / not a probability guarantee
}

export interface GlanceRegime {
  state_id: number | null;
  display: string | null; // "S2 · Moderate-vol uptrend"
  plain: string; // plain-language description of what the state looked like historically
  probability: number | null; // posterior within the mixture model
  sentence: string;
  disclaimer: string;
}

export interface GlanceEvidence {
  grade: EvidenceGrade;
  label: string; // "Stronger evidence" | "Mixed evidence" | "Weak evidence" | "Not available"
  sentence: string; // plain summary of the holdout comparison (+ dev/holdout flip if any)
  details: string[]; // short supporting facts (improvement %, p-values, n, dates)
}

export interface GlanceSizing {
  /** Defaults the calculator starts from (the run's backtest settings). */
  target_vol: number; // decimal
  max_weight: number; // decimal, <= 1 (no leverage)
  forecast_vol: number | null; // null in a basic analysis (no tested ML forecast)
  hist_vol: number | null; // 20-session historical vol at the last close
  ml_weight: number | null; // min(target / forecast_vol, max_weight)
  hist_weight: number | null; // min(target / hist_vol, max_weight)
  last_close: number | null; // reported close (price basis for share counts)
  sentence: string; // what the rule implies, framed as a rule output
  caveat: string; // not a recommendation; see backtest
  backtest_sentence: string; // how this rule did historically in this run (plain, negative results included)
}

export interface GlanceView {
  ticker: string;
  is_synthetic: boolean;
  last_session: string;
  horizon: number;
  headline: string; // one plain-English sentence summarising the outlook (no trading instruction)
  outlook: GlanceOutlook;
  expected_move: GlanceExpectedMove;
  regime: GlanceRegime;
  evidence: GlanceEvidence;
  sizing: GlanceSizing;
  caveats: string[]; // at most 4 short plain-language caveats, most important first
  data_note: string; // end-of-day, not live
  tier: AnalysisTier;
  currency: string | null; // listing currency for price values (price_basis, price_move, last_close)
}

// ---------------------------------------------------------------------------------------
// Watchlist / compare: several tickers analysed with the same settings, one after another.
// POST /api/watchlist  body: WatchlistRequest
//   202 {status: "queued", batch_id}          -- batch started (cached results are reused)
//   409 {status: "busy", batch_id | job_id}   -- a research job or batch is already running
//   422 {status: "invalid", errors}           -- bad tickers/inputs; nothing ran
// GET /api/watchlist/{batch_id}        -> WatchlistBatch
// GET /api/watchlist/{batch_id}/events -> SSE, one WatchlistBatch JSON per change
// GET /api/watchlist                   -> {active: WatchlistBatch | null, recent: WatchlistBatch[]}
// ---------------------------------------------------------------------------------------

export interface WatchlistRequest {
  tickers: string[]; // 1..10 symbols, validated like the form's ticker (never rewritten)
  inputs: FormInputs; // template settings; ticker is replaced per row
}

export interface WatchlistResponse {
  status: "queued" | "busy" | "invalid";
  batch_id?: string | null;
  job_id?: string | null;
  errors?: string[];
}

export interface WatchlistRow {
  ticker: string;
  status: "pending" | "running" | "done" | "failed";
  run_id: string | null; // open the full analysis with this run
  error: string | null; // user-readable reason when failed
  is_synthetic: boolean;
  last_session: string | null;
  last_close: number | null;
  trailing_vol_20: number | null;
  forecast_vol: number | null;
  lower: number | null;
  upper: number | null;
  vol_level: VolLevel | null;
  forecast_percentile: number | null;
  expected_move_pct: number | null; // one-sd move over the horizon (decimal)
  regime_display: string | null;
  regime_probability: number | null;
  evidence_grade: EvidenceGrade | null;
  evidence_label: string | null;
  tier: AnalysisTier | null;
  currency: string | null;
}

export interface WatchlistBatch {
  batch_id: string;
  status: "queued" | "running" | "done" | "failed";
  horizon: number;
  mode: "market" | "synthetic";
  progress: number; // 0..1 over the whole batch
  message: string;
  created_at: string;
  finished_at: string | null;
  rows: WatchlistRow[];
}

export interface WatchlistIndex {
  active: WatchlistBatch | null;
  recent: WatchlistBatch[];
}

// ---------------------------------------------------------------------------------------
// Any stock or ETF: analysis tiers and symbol search
// ---------------------------------------------------------------------------------------

/**
 * How deep the analysis could go with the available history (decided by the pipeline from the
 * number of usable daily sessions; never silent: always shown in the status strip and summaries).
 *  full   ~5+ years: the standard research protocol (unchanged).
 *  short  ~2.5-5 years: the same model and protocol with smaller training / calibration / test
 *         windows, no hyper-parameter tuning and features that need <= 60 sessions of history;
 *         fewer test points, so results are less reliable.
 *  basic  ~3 months-2.5 years: no machine-learning model (it could not be tested honestly):
 *         current volatility, simple forecasts (EWMA / historical), the typical move they imply
 *         and how volatile the stock is versus its own short history.
 */
export type AnalysisTier = "full" | "short" | "basic";

export interface AnalysisTierInfo {
  tier: AnalysisTier;
  label: string; // "Full analysis" | "Short-history analysis" | "Basic analysis"
  sessions: number; // usable daily sessions
  first_session: string;
  explanation: string; // plain-English: why this tier, what is and isn't included
  /** Sessions needed for each tier with the current settings (for the explanation / next-tier hint). */
  requirements: { full: number; short: number; basic: number };
}

// GET /api/tickers/search?q=<text>&limit=<1..20>
export interface TickerSearchResult {
  symbol: string; // exactly as the provider lists it (never rewritten)
  name: string;
  type: "stock" | "etf";
  exchange: string | null; // e.g. "NASDAQ", "LSE", "Tokyo"
  currency: string | null;
  in_builtin_list: boolean;
}

export interface TickerSearchResponse {
  query: string;
  results: TickerSearchResult[];
  /** "yahoo": online search; "builtin": the built-in list only (offline / provider unavailable); "mixed": both. */
  source: "yahoo" | "builtin" | "mixed";
  note: string | null; // e.g. "Online search is unavailable right now; showing the built-in list. You can still type any symbol."
}
