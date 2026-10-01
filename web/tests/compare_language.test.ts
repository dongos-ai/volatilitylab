// Compare view wording and real payloads: no trading instructions anywhere (the same whole-word
// list as src/reporting/glance.py BANNED_PHRASES), the decision-support framing is present, and
// a real market batch (SPY and AAPL, cached end-of-day data, recorded from a private backend)
// renders to the expected display strings.
import { test } from "node:test";
import assert from "node:assert/strict";
import * as copy from "../src/views/compare/compareCopy.ts";
import {
  EMPTY_DRAFT,
  FORECAST_VOL_ESTIMATE_SUB,
  QUICK_ADD_GROUPS,
  SORT_OPTIONS,
  addTickers,
  batchHeadline,
  batchMetaText,
  compareBlockReason,
  currentStepText,
  describeAdd,
  fmtLastClose,
  fmtMove,
  fmtPercentile,
  fmtProbability,
  fmtVol,
  fmtVolRange,
  levelLabel,
  liveStatusText,
  regimeCell,
  sortDescription,
  sortOptionLabel,
  sortRows,
  tickerDraftReducer,
  tierNote,
  volLabel,
  volSubText,
  evidenceSubText,
  currencyUnitText,
} from "../src/views/compare/compareModel.ts";
import { UNIT_SPACE } from "../src/lib/format.ts";
import type { WatchlistBatch } from "../src/api/types.ts";

// Mirror of src/reporting/glance.py BANNED_PHRASES (whole words, case-insensitive; spaces or hyphens).
const BANNED_PHRASES = [
  "buy", "buys", "buying", "sell", "sells", "selling", "hold", "holds", "holding",
  "you should", "you must", "we recommend", "i recommend", "strong buy",
  "go long", "go short", "going long", "going short", "enter", "entering", "exit", "exiting",
  "take profit", "stop loss", "price target", "target price", "bullish", "bearish",
  "outperform", "underperform", "overweight", "underweight",
  "will rise", "will fall", "will go up", "will go down",
];
const BANNED = new RegExp(
  `(?<![A-Za-z])(?:${BANNED_PHRASES.map((p) => p.split(" ").map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("[\\s\\-]+")).join("|")})(?![A-Za-z])`,
  "i",
);

function assertClean(text: string, where: string): void {
  const m = BANNED.exec(text);
  assert.equal(m, null, `${where}: "${m?.[0]}" in: ${text}`);
}

function allStrings(value: unknown, out: string[] = []): string[] {
  if (typeof value === "string") out.push(value);
  else if (Array.isArray(value)) value.forEach((v) => allStrings(v, out));
  else if (value && typeof value === "object") Object.values(value).forEach((v) => allStrings(v, out));
  return out;
}

// Recorded from GET /api/watchlist/{id}/events on a private backend (market mode, cached data).
const MARKET_BATCH: WatchlistBatch = {
  batch_id: "79b73e8ab408",
  status: "done",
  horizon: 20,
  mode: "market",
  progress: 1.0,
  message: "Compared 2 tickers: 2 done.",
  created_at: "2026-09-30T19:48:08+00:00",
  finished_at: "2026-09-30T19:48:18+00:00",
  rows: [
    {
      ticker: "SPY",
      status: "done",
      run_id: "20260930T194808Z-SPY-h20-MKT-785dd96b",
      error: null,
      is_synthetic: false,
      last_session: "2026-09-29",
      last_close: 764.2000122070312,
      trailing_vol_20: 0.10757319480409991,
      forecast_vol: 0.10330026672322087,
      lower: 0.06003557372806653,
      upper: 0.12726354898536546,
      vol_level: "normal",
      forecast_percentile: 33.94607843137255,
      expected_move_pct: 0.029101553311906905,
      regime_display: "S2 · Moderate-vol uptrend, near highs",
      regime_probability: 0.9073625813499395,
      evidence_grade: "mixed",
      evidence_label: "Mixed evidence",
      tier: "full",
      currency: "USD",
    },
    {
      ticker: "AAPL",
      status: "done",
      run_id: "20260930T194813Z-AAPL-h20-MKT-adc54091",
      error: null,
      is_synthetic: false,
      last_session: "2026-09-29",
      last_close: 329.3999938964844,
      trailing_vol_20: 0.23791973504086378,
      forecast_vol: 0.2855734770808539,
      lower: 0.15429095908632678,
      upper: 0.38009026552189923,
      vol_level: "normal",
      forecast_percentile: 67.48366013071896,
      expected_move_pct: 0.08045121306416672,
      regime_display: "S1 · Low-vol uptrend",
      regime_probability: 0.9803391038866824,
      evidence_grade: "mixed",
      evidence_label: "Mixed evidence",
      tier: "full",
      currency: "USD",
    },
  ],
};

test("the banned-phrase check itself works (whole words only)", () => {
  assert.throws(() => assertClean("You should buy now", "probe"));
  assert.throws(() => assertClean("a price-target of 10", "probe"));
  assert.throws(() => assertClean("Go  long here", "probe"));
  assert.doesNotThrow(() => assertClean("thresholds, holdout, entered, buyback-free, exits-free", "probe"));
});

test("fixed wording has no trading instructions and keeps the framing", () => {
  for (const text of allStrings(copy)) assertClean(text, "compareCopy");
  assert.match(copy.FRAMING, /not which way prices will go/);
  assert.match(copy.FRAMING, /not investment advice/);
  assert.match(copy.FRAMING, /End-of-day data, not live/);
  assert.match(copy.SOURCE_NOTES.synthetic, /marked Simulated/);
  assert.match(copy.COLUMN_HELP.move, /either direction/);
  assert.match(copy.COLUMN_HELP.regime, /not a forecast of direction/);
  assert.match(copy.COLUMN_HELP.history, /compared with itself, not with the others/);
  assert.equal(copy.RESULT_CAVEATS.length, 5);
  assert.match(copy.RESULT_CAVEATS[0]!, /not direction/);
  // Plain words first, the technical term second.
  assert.match(copy.COLUMN_HELP.evidence, /final test period, holdout/);
  assert.match(copy.COLUMN_HELP.evidence, /forecast error score \(QLIKE\)/);
});

test("generated wording has no trading instructions either", () => {
  const texts: string[] = [];
  for (const o of SORT_OPTIONS) texts.push(o.label, o.asc, o.desc, sortDescription({ key: o.key, dir: "asc" }), sortDescription({ key: o.key, dir: "desc" }));
  for (const g of QUICK_ADD_GROUPS) texts.push(g.label);
  texts.push(describeAdd(addTickers(["SPY"], ["SPY", "QQQ", "X", "Y"], 3), 3));
  const gates = [
    { tickers: 0, invalid: [], busy: false, batchRunning: false, submitting: false },
    { tickers: 2, invalid: ["A"], busy: false, batchRunning: false, submitting: false },
    { tickers: 2, invalid: [], busy: true, batchRunning: false, submitting: false },
    { tickers: 2, invalid: [], busy: false, batchRunning: true, submitting: false },
  ];
  for (const g of gates) texts.push(compareBlockReason(g) ?? "");
  texts.push(compareBlockReason({ tickers: 1, invalid: [], busy: false, batchRunning: false, submitting: false, pendingName: "toyota motor" }) ?? "");
  texts.push(tickerDraftReducer({ tickers: [], text: "vodafone group", notice: null }, { type: "blur" }).notice ?? "");
  for (const o of SORT_OPTIONS) texts.push(sortOptionLabel(o, true), sortDescription({ key: o.key, dir: "desc" }, true));
  texts.push(FORECAST_VOL_ESTIMATE_SUB);
  let s = EMPTY_DRAFT;
  for (const a of [{ type: "paste", text: "spy qqq" }, { type: "remove", symbol: "SPY" }, { type: "clear" }, { type: "set", tickers: ["DIA"] }] as const) {
    s = tickerDraftReducer(s, a);
    texts.push(s.notice ?? "");
  }
  texts.push(batchHeadline(MARKET_BATCH), liveStatusText(MARKET_BATCH), batchMetaText(MARKET_BATCH));
  const running: WatchlistBatch = {
    ...MARKET_BATCH,
    status: "running",
    progress: 0.3,
    message: "SPY (1 of 2): h=20: tuning fit 16/54",
    rows: [{ ...MARKET_BATCH.rows[0]!, status: "running" }, { ...MARKET_BATCH.rows[1]!, status: "pending" }],
  };
  texts.push(batchHeadline(running), liveStatusText(running), currentStepText(running) ?? "");
  for (const t of texts) assertClean(t, "generated");
  assert.equal(liveStatusText(running), "Comparing 2 tickers: 0 of 2 finished. Now analysing SPY: Training forecasts.");
  assert.equal(currentStepText(running), "Training forecasts (20-trading-day forecast: tuning, fit 16 of 54)");
});

test("a real market batch (SPY, AAPL) renders to the expected display strings", () => {
  const [spy, aapl] = MARKET_BATCH.rows;
  assert.ok(spy && aapl);
  assert.equal(batchHeadline(MARKET_BATCH), "Compared 2 tickers: all analysed");
  assert.equal(batchMetaText(MARKET_BATCH), "Next 20 trading days (about a month) · Market data (end-of-day) · started 2026-09-30 19:48 UTC");
  // SPY: 10.3 % a year, about normal, ±2.9 % over 20 trading days (the brief's example numbers).
  assert.deepEqual(fmtLastClose(spy), { price: "$764.20", unit: "USD" });
  assert.equal(fmtVol(spy.forecast_vol), `10.3${UNIT_SPACE}%`);
  assert.equal(fmtVolRange(spy.lower, spy.upper), `6.0 to 12.7${UNIT_SPACE}%`);
  assert.equal(levelLabel(spy.vol_level), "About normal");
  assert.equal(fmtPercentile(spy.forecast_percentile), "33rd percentile");
  assert.equal(fmtMove(spy.expected_move_pct), `±2.9${UNIT_SPACE}%`);
  assert.equal(fmtProbability(spy.regime_probability), `91${UNIT_SPACE}%`);
  assert.equal(fmtVol(aapl.forecast_vol), `28.6${UNIT_SPACE}%`);
  assert.equal(fmtPercentile(aapl.forecast_percentile), "67th percentile");
  assert.equal(fmtMove(aapl.expected_move_pct), `±8.0${UNIT_SPACE}%`);
  // Sorting by forecast volatility, highest first: AAPL, then SPY; by ticker: AAPL, SPY.
  assert.deepEqual(sortRows(MARKET_BATCH.rows, { key: "forecast_vol", dir: "desc" }).map((r) => r.ticker), ["AAPL", "SPY"]);
  assert.deepEqual(sortRows(MARKET_BATCH.rows, { key: "expected_move_pct", dir: "asc" }).map((r) => r.ticker), ["SPY", "AAPL"]);
  assert.deepEqual(sortRows(MARKET_BATCH.rows, { key: "ticker", dir: "asc" }).map((r) => r.ticker), ["AAPL", "SPY"]);
});

test("any stock or ETF: the copy names any exchange, and tier and currency wording holds no trading language", () => {
  // The ticker help no longer limits the list to US listings; it names other exchanges.
  assert.doesNotMatch(copy.TICKERS_HELP, /\bUS stocks\b/);
  assert.match(copy.TICKERS_HELP, /Any stock or ETF on any exchange/);
  assert.match(copy.TICKERS_HELP, /VOD\.L/);
  assert.match(copy.TICKERS_HELP, /Nothing is substituted/);
  assert.match(copy.COLUMN_HELP.last_close, /listing's own currency/);
  assert.match(copy.COLUMN_HELP.forecast_vol, /simple estimate \(EWMA\) instead, marked as such, with no range/);
  assert.match(copy.COLUMN_HELP.evidence, /Not available: a basic analysis has no model to test/);
  assert.match(copy.TIER_HELP, /Short-history analysis: .* less reliable/);
  assert.match(copy.TIER_HELP, /Basic analysis: too little history to test a model/);
  // Every generated string for each tier (a basic row, a short row without regimes, a full GBp row).
  const rows = [
    { ticker: "CRCL", status: "done" as const, tier: "basic" as const, lower: null, upper: null, regime_display: null, regime_probability: null },
    { ticker: "ARM", status: "done" as const, tier: "short" as const, lower: 0.57, upper: 1.02, regime_display: null, regime_probability: null },
    { ticker: "VOD.L", status: "done" as const, tier: "full" as const, lower: 0.15, upper: 0.39, regime_display: "S1 · Calm", regime_probability: 0.86 },
  ];
  const texts = [
    tierNote(rows) ?? "",
    tierNote(rows.slice(0, 1)) ?? "",
    ...rows.flatMap((r) => [volLabel(r), volSubText(r), regimeCell(r).text, regimeCell(r).sub, evidenceSubText(r) ?? ""]),
    ...["USD", "GBp", "JPY", null].map((c) => currencyUnitText(c, false)),
    currencyUnitText(null, true),
  ];
  for (const t of texts) assertClean(t, "tier/currency wording");
  assert.match(tierNote(rows) ?? "", /^CRCL is a basic analysis|^ARM is a short-history analysis/);
});
