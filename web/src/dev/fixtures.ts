/**
 * Fixture data for the component gallery (#/gallery). These are made-up values for visual QA of
 * the components, shaped exactly like the API contract; they are never shown as results.
 */
import type {
  AnalysisTierInfo,
  Card,
  ChartRef,
  ComparisonVerdict,
  ExportFile,
  Fact,
  Job,
  Message,
  RunHeader,
  Table,
  TickerSearchResponse,
  WarningGroup,
} from "../api/types";
import type { PlotlyFigure } from "../api/hooks";
import { color } from "../tokens";

export const FIXTURE_NOTICE = "Fixture data for visual QA of the components. These numbers are made up and are not research results.";

export const cards: Card[] = [
  { key: "latest_close", label: "Latest close", value: "$571.04", sub: "2026-09-29 close, split- and dividend-adjusted", help: "Adjusted closing price of the last available session (end-of-day, not live).", badge: "OBSERVED", provenance: "observed", tone: "neutral", raw: 571.04, details: {} },
  { key: "latest_return", label: "Latest daily return", value: "-0.84%", sub: "2026-09-29 vs 2026-09-26 close", help: "Simple total return from the previous close. One day's return says nothing about future direction.", badge: "OBSERVED", provenance: "observed", tone: "negative", raw: -0.0084, details: {} },
  { key: "trailing_rv", label: "Trailing 20-session volatility", value: "14.2%", sub: "Annualised, realised over the last 20 sessions", help: "Realised volatility of the last 20 daily log returns, annualised with 252 sessions.", badge: "OBSERVED", provenance: "observed", tone: "neutral", raw: 0.142, details: {} },
  { key: "forecast_vol", label: "Forecast volatility, next 20 sessions", value: "15.8%", sub: "Made at the close of 2026-09-29", help: "The model's forecast of realised volatility over the next 20 sessions.", badge: "FORECAST", provenance: "forecast", tone: "neutral", raw: 0.158, details: {} },
  { key: "forecast_interval", label: "80% prediction interval", value: "11.9% to 21.4%", sub: "Nominal coverage 80%; realised coverage 76.3% on the holdout", help: "Range expected to contain realised volatility with 80% nominal probability.", badge: "FORECAST", provenance: "forecast", tone: "warning", raw: null, details: {} },
  { key: "regime", label: "Current regime", value: "S2 · Moderate-vol uptrend (97%)", sub: "Membership probability within the fitted mixture", help: "Posterior membership probability; not a probability of profit or direction.", badge: "MODEL PROBABILITY", provenance: "model_probability", tone: "neutral", raw: 0.97, details: {} },
  { key: "oos_performance", label: "Out-of-sample vs baseline", value: "4.1% higher QLIKE", sub: "vs EWMA (better baseline) · verdict: no clear difference (DM p = 0.412) · n = 612", help: "Holdout comparison of mean QLIKE; lower is better.", badge: "OUT-OF-SAMPLE", provenance: "out_of_sample", tone: "negative", raw: -4.1, details: {} },
];

export const metricsTable: Table = {
  id: "fixture_metrics",
  title: "Performance and risk metrics (full period, net)",
  caption: "Simulated backtest, 2019-03-01 to 2026-09-29, net of illustrative costs.",
  provenance: "simulated",
  columns: [
    { key: "strategy", label: "Strategy", kind: "text" },
    { key: "cagr", label: "CAGR", kind: "fraction_pct", digits: 1, signed: true, help: "Compound annual growth rate." },
    { key: "vol", label: "Volatility", kind: "vol", better: "lower" },
    { key: "sharpe", label: "Sharpe", kind: "number", digits: 2, better: "higher", help: "Sharpe ratio" },
    { key: "max_dd", label: "Max drawdown", kind: "fraction_pct", digits: 1, signed: true, better: "higher" },
    { key: "turnover", label: "Turnover", kind: "number", digits: 1 },
    { key: "costs", label: "Total costs", kind: "currency" },
    { key: "pvalue", label: "p-value", kind: "pvalue" },
  ],
  rows: [
    { strategy: "Buy and hold", cagr: 0.1123, vol: 0.1841, sharpe: 0.64, max_dd: -0.337, turnover: 0, costs: 0, pvalue: null },
    { strategy: "Vol targeting (historical)", cagr: 0.0712, vol: 0.1022, sharpe: 0.61, max_dd: -0.162, turnover: 3.4, costs: 1840.5, pvalue: 0.0004 },
    { strategy: "Vol targeting (ML forecast)", cagr: 0.0688, vol: 0.1005, sharpe: 0.59, max_dd: -0.171, turnover: 4.1, costs: 2210.2, pvalue: 0.2873 },
  ],
  notes: {
    "0:pvalue": "Not available: buy and hold is the reference, so there is nothing to test.",
    "2:turnover": "Higher turnover than the historical rule because the forecast changes more often.",
  },
};

export const facts: Fact[] = [
  { label: "Forecast date", value: "2026-09-29", sub: "close of the last session", provenance: "observed" },
  { label: "Point forecast", value: "15.8%", sub: "next 20 sessions, annualised", provenance: "forecast", help: "Square root of the expected variance." },
  { label: "80% interval", value: "11.9% to 21.4%", provenance: "forecast", tone: "warning", sub: "realised coverage below nominal" },
  { label: "Training rows", value: "1,512", sub: "2019-01-02 to 2026-08-29" },
  { label: "Holdout QLIKE change", value: "+4.1%", tone: "negative", provenance: "out_of_sample", sub: "higher loss than EWMA" },
];

export const messages: Message[] = [
  { kind: "success", title: "Research complete", text: "Research run **r-20260930-0136** finished in 6.4 s." },
  { kind: "info", text: "Showing the stored result for this identical configuration; nothing was recomputed." },
  { kind: "warning", title: "Benchmark unavailable", text: "The benchmark could not be loaded, so the run continued **without** benchmark features." },
  {
    kind: "error",
    title: "The market-data provider failed",
    text: "Yahoo Finance returned no data for `SPY` (HTTP 429).",
    extra: [
      "Try again in a few minutes; free data services sometimes rate-limit or fail temporarily.",
      "To continue offline, switch the data source to “Synthetic demo data (offline)” and press Analyse.",
    ],
    details: "Traceback (most recent call last):\n  File \"src/data/providers.py\", line 88, in download\nDataProviderError: HTTP 429",
  },
];

export const verdicts: ComparisonVerdict[] = [
  { baseline: "hist", baseline_label: "Historical volatility", improvement_pct: 12.4, pvalue: 0.012, verdict: "better", n: 612, start: "2024-03-01", end: "2026-08-29", sentence: "The ML model's mean QLIKE was 12.4% lower than historical volatility (DM p = 0.012)." },
  { baseline: "ewma", baseline_label: "EWMA", improvement_pct: -4.1, pvalue: 0.412, verdict: "no clear difference", n: 612, start: "2024-03-01", end: "2026-08-29", sentence: "The ML model's mean QLIKE was 4.1% higher than EWMA, but the difference is not statistically clear (DM p = 0.412)." },
  { baseline: "ewma", baseline_label: "EWMA (development)", improvement_pct: -18.2, pvalue: 0.003, verdict: "worse", n: 840, start: "2021-01-04", end: "2024-02-29", sentence: "On the development period the ML model was worse than EWMA: QLIKE 18.2% higher (DM p = 0.003)." },
];

export const warningGroups: WarningGroup[] = [
  { group: "Data quality", items: ["3 sessions with zero volume were kept (holidays in the provider's calendar)."] },
  { group: "Forecast uncertainty & calibration", items: ["Realised holdout coverage 76.3% is below the 80% nominal level.", "Intervals widen after volatility spikes; see the rolling coverage chart."] },
  { group: "Model performance", items: ["On the holdout the ML model did **not** beat EWMA (no clear difference, p = 0.412)."] },
  { group: "Regime model", items: [] },
  { group: "Backtest", items: ["Costs are illustrative assumptions, not measured costs."] },
  { group: "Other", items: [] },
];

export const exportFile: ExportFile = {
  name: "predictions_h20",
  label: "Out-of-sample predictions (20 sessions)",
  filename: "SYNTHETIC_DEMO_DATA_SPY_predictions_h20.csv",
  media_type: "text/csv",
  url: "#gallery-export",
};

export const markdownSample = [
  "**Gradient boosting with a gamma (QLIKE) loss.** Trained on the forward realised *variance* `y²`; the forecast is its square root.",
  "",
  "- Every input uses information up to the close of *t* only.",
  "- The last *h* sessions have no observed target:",
  "  - they receive forecasts (inference only);",
  "  - they are never used for training.",
  "",
  "1. Refit every 21 sessions.",
  "2. Calibrate on the previous 252 rows.",
  "",
  "| Metric | Holdout | Development |",
  "| :--- | ---: | ---: |",
  "| QLIKE | 0.1234 | 0.1102 |",
  "| MAE | 0.0231 | 0.0219 |",
  "",
  "See [the methodology](docs/methodology.md) or [scikit-learn](https://scikit-learn.org). A `javascript:` link is dropped: [unsafe](javascript:alert(1)).",
].join("\n");

export const chartRef: ChartRef = {
  id: "rolling_vol",
  title: "Rolling 63-session volatility",
  subtitle: "Simulated strategies, annualised",
  provenance: "simulated",
  alt: "Line chart of rolling 63-session volatility for three simulated strategies; the volatility-targeting rules stay near 10% while buy and hold varies between 8% and 35%.",
  height: 320,
};

/** A small Plotly figure styled like the aqrt_dark template (gallery only). */
export function fixtureFigure(): PlotlyFigure {
  const n = 120;
  const x = Array.from({ length: n }, (_, i) => {
    const d = new Date(Date.UTC(2026, 0, 2 + i));
    return d.toISOString().slice(0, 10);
  });
  const wave = (a: number, b: number, c: number) => x.map((_, i) => a + b * Math.sin(i / c) + 0.01 * Math.cos(i / 3));
  const line = (name: string, y: number[], c: string, dash: string) => ({ type: "scatter", mode: "lines", name, x, y, line: { color: c, width: 2, dash } });
  return {
    data: [
      line("Buy and hold", wave(0.18, 0.06, 9), color.blue, "solid"),
      line("Vol targeting (historical)", wave(0.1, 0.012, 7), color.amber, "dot"),
      line("Vol targeting (ML forecast)", wave(0.1, 0.015, 5), color.teal, "dash"),
    ],
    layout: {
      title: { text: chartRef.title, subtitle: { text: chartRef.subtitle ?? "" } },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
      font: { family: '"Fira Sans", system-ui, sans-serif', size: 12, color: color.text },
      margin: { l: 56, r: 20, t: 14 + 24 + 22 + 24, b: 44 },
      legend: { orientation: "h", yanchor: "bottom", y: 1.01, x: 0, font: { color: color.text_muted, size: 11.5 } },
      xaxis: { gridcolor: color.grid, griddash: "dot", linecolor: color.axis, tickfont: { color: color.text_muted, size: 11 } },
      yaxis: { gridcolor: color.grid, griddash: "dot", tickformat: ".0%", tickfont: { color: color.text_muted, size: 11 } },
      hovermode: "x unified",
      hoverlabel: { bgcolor: color.surface_alt, bordercolor: color.border, font: { color: color.text } },
    },
  };
}

export const runHeader: RunHeader = {
  run_id: "r-fixture-0001",
  is_synthetic: true,
  // The server's wording (src/api/views.py synthetic_banner): the shell strips the ALL-CAPS stamp.
  synthetic_banner:
    "SYNTHETIC DEMO DATA — simulated prices, not real market data. Every number, chart and export of this run comes from a simulator seeded with 7; the label 'SPY' does not refer to the real security.",
  status: {
    ticker: "SPY",
    data_mode: "SYNTHETIC DEMO DATA",
    is_synthetic: true,
    first_session: "2016-01-04",
    last_session: "2026-09-29",
    provider: "Synthetic generator",
    provider_version: "aqrt 0.3.0",
    retrieved_at: "2026-09-30T01:36:42+00:00",
    from_cache: false,
    training_cutoff: "2026-08-28",
    training_cutoff_label_date: "2026-09-28",
    calibration_start: "2025-08-01",
    calibration_end: "2026-07-30",
    latest_model_note: "The latest 20-session forecast comes from a model fitted at the close of 2026-09-29 on rows 2019-01-02 to 2026-08-28.",
    holdout_start: "2024-03-01",
    holdout_end: "2026-08-28",
    run_id: "r-fixture-0001",
    created_at: "2026-09-30T01:36:49+00:00",
    config_hash: "3f2a9c1d",
    horizon: 20,
    model: "gbm_qlike",
    model_label: "Gradient boosting (QLIKE / gamma loss)",
    tier: "full",
    tier_label: "Full analysis",
    currency: null, // synthetic runs have no currency: simulated price units
    exchange: null,
    instrument_type: null,
  },
  tier: {
    tier: "full",
    label: "Full analysis",
    sessions: 2702,
    first_session: "2016-01-04",
    explanation: "Full analysis: 2,702 usable daily sessions, enough for the standard research protocol (about 1,300 are needed).",
    requirements: { full: 1300, short: 558, basic: 63 },
  },
  available_views: ["overview", "forecasts", "regimes", "importance", "backtest", "notes"],
  horizons: [5, 20],
  selected_horizon: 20,
  inputs: {
    mode: "synthetic",
    ticker: "SPY",
    benchmark: "SPY",
    start: "2016-01-01",
    end: "2026-09-30",
    horizon: 20,
    model: "gbm_qlike",
    target_vol_pct: 10,
    commission_bps: 1,
    slippage_bps: 1,
    rebalance_band_pct: 5,
    cash_rate_pct: 0,
    min_train_size: 504,
    calibration_size: 252,
    refit_every: 21,
    holdout_fraction: 0.3,
    n_states: 4,
    tune: true,
    point_model_training: "all_observable",
    synthetic_seed: 7,
  },
  messages: [],
  timings: { total_s: 6.4 },
};

export const runningJob: Job = {
  job_id: "job-fixture",
  status: "running",
  action: "run",
  ticker: "SPY",
  mode: "synthetic",
  progress: 0.42,
  message: "Walk-forward forecasts: refit 9 of 21",
  run_id: null,
  error: null,
  messages: [],
  created_at: "2026-09-30T01:36:40+00:00",
  finished_at: null,
};

// ---------------------------------------------------------------------------------------
// Any stock or ETF: analysis tiers, listings in other currencies, symbol search
// ---------------------------------------------------------------------------------------

/** A short-history analysis (made-up listing "SHRT", about 3 years of history). */
export const shortTier: AnalysisTierInfo = {
  tier: "short",
  label: "Short-history analysis",
  sessions: 764,
  first_session: "2023-09-14",
  explanation:
    "Short-history analysis: SHRT has 764 usable daily sessions (about 3.0 years), fewer than the 1,300 of the full protocol. The same model and test protocol ran on smaller windows, without tuning and without inputs that need more than 60 sessions. Fewer test points, so the results are less reliable.",
  requirements: { full: 1300, short: 558, basic: 63 },
};

/** A basic analysis (made-up London listing "DEMO.L", quoted in pence, about 9 months of history). */
export const basicTier: AnalysisTierInfo = {
  tier: "basic",
  label: "Basic analysis",
  sessions: 187,
  first_session: "2025-12-29",
  explanation:
    "Basic analysis: DEMO.L has 187 usable daily sessions (about 9 months). No machine-learning model could be tested honestly with so little history (a tested model needs about 558 sessions), so this analysis shows recent volatility, simple estimates (EWMA and historical volatility) and the typical move they imply.",
  requirements: { full: 1300, short: 558, basic: 63 },
};

/** The run header of a short-history analysis on market data (US dollars). */
export const shortRunHeader: RunHeader = {
  ...runHeader,
  run_id: "r-fixture-short",
  is_synthetic: false,
  synthetic_banner: null,
  status: {
    ...runHeader.status,
    ticker: "SHRT",
    data_mode: "Market data",
    is_synthetic: false,
    first_session: "2023-09-14",
    provider: "yfinance",
    provider_version: "yfinance 1.7.0",
    from_cache: true,
    run_id: "r-fixture-short",
    tier: "short",
    tier_label: "Short-history analysis",
    currency: "USD",
    exchange: "NasdaqGS",
    instrument_type: "EQUITY",
  },
  tier: shortTier,
  // Regimes could not be fitted (the regime inputs need 252 sessions each).
  available_views: ["overview", "forecasts", "importance", "backtest", "notes"],
  inputs: { ...runHeader.inputs, mode: "market", ticker: "SHRT", start: "2016-01-01", tune: false },
};

/** The run header of a basic analysis of a London listing quoted in pence (GBp). */
export const basicRunHeader: RunHeader = {
  ...runHeader,
  run_id: "r-fixture-basic",
  is_synthetic: false,
  synthetic_banner: null,
  status: {
    ...runHeader.status,
    ticker: "DEMO.L",
    data_mode: "Market data",
    is_synthetic: false,
    first_session: "2025-12-29",
    provider: "yfinance",
    provider_version: "yfinance 1.7.0",
    from_cache: false,
    training_cutoff: null,
    training_cutoff_label_date: null,
    calibration_start: null,
    calibration_end: null,
    holdout_start: null,
    holdout_end: null,
    latest_model_note: "A basic analysis has no machine-learning model.",
    model_label: "No model (basic analysis)",
    run_id: "r-fixture-basic",
    tier: "basic",
    tier_label: "Basic analysis",
    currency: "GBp",
    exchange: "LSE",
    instrument_type: "EQUITY",
  },
  tier: basicTier,
  available_views: ["overview", "notes"],
  inputs: { ...runHeader.inputs, mode: "market", ticker: "DEMO.L", start: "2016-01-01" },
};

/** Built-in tickers (a slice of Meta.options.tickers). */
export const builtinTickers = [
  { symbol: "SPY", name: "SPDR S&P 500 ETF Trust", label: "SPY — SPDR S&P 500 ETF Trust" },
  { symbol: "QQQ", name: "Invesco QQQ Trust", label: "QQQ — Invesco QQQ Trust" },
  { symbol: "AAPL", name: "Apple Inc.", label: "AAPL — Apple Inc." },
  { symbol: "MSFT", name: "Microsoft Corporation", label: "MSFT — Microsoft Corporation" },
  { symbol: "BRK-B", name: "Berkshire Hathaway Inc. (Class B)", label: "BRK-B — Berkshire Hathaway Inc. (Class B)" },
];

/** A search answer mixing the built-in list and online results (made-up names for QA). */
export const searchResponse: TickerSearchResponse = {
  query: "demo",
  source: "mixed",
  note: null,
  results: [
    { symbol: "DEMO.L", name: "Demo Holdings plc", type: "stock", exchange: "LSE", currency: "GBp", in_builtin_list: false },
    { symbol: "DEMO", name: "Demo Corporation", type: "stock", exchange: "NasdaqGS", currency: "USD", in_builtin_list: false },
    { symbol: "DEMF", name: "Demo World Equity UCITS ETF", type: "etf", exchange: "XETRA", currency: "EUR", in_builtin_list: false },
    { symbol: "DEMO.T", name: "Demo Motor Corp.", type: "stock", exchange: "Tokyo", currency: "JPY", in_builtin_list: false },
  ],
};

/** The same kind of answer while Yahoo Finance is unreachable: built-in matches and the server's note. */
export const offlineSearchResponse: TickerSearchResponse = {
  query: "apple",
  source: "builtin",
  note: "Online search is unavailable right now; showing the built-in list. You can still type any symbol.",
  results: [{ symbol: "AAPL", name: "Apple Inc.", type: "stock", exchange: "NasdaqGS", currency: "USD", in_builtin_list: true }],
};

/** Backtest-style money table in the listing currency (units of the initial capital). */
export const moneyTable: Table = {
  id: "fixture_money",
  title: "Costs and final equity",
  caption: "Simulated backtest, made-up values: money columns in the listing currency.",
  provenance: "simulated",
  columns: [
    { key: "strategy", label: "Strategy", kind: "text" },
    { key: "final_equity", label: "Final equity", kind: "currency" },
    { key: "total_costs", label: "Total costs", kind: "currency", digits: 2 },
    { key: "pnl", label: "Profit or loss", kind: "currency", signed: true },
  ],
  rows: [
    { strategy: "Buy and hold", final_equity: 184520.4, total_costs: 0, pnl: 84520.4 },
    { strategy: "Vol targeting (historical)", final_equity: 96410.7, total_costs: 1840.55, pnl: -3589.3 },
  ],
};
