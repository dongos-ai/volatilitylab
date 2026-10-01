// Compare view helpers (src/views/compare/compareModel.ts): the ticker list editor, symbol checks,
// the Compare gate, which comparison to show, progress and status of rows, display strings and
// sorting. Batch messages below were recorded from a live synthetic batch on a private backend.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  COMPARE_DRAFT_KEY,
  EMPTY_DRAFT,
  LEVEL_THRESHOLDS,
  QUICK_ADD_GROUPS,
  SORT_OPTIONS,
  addTickers,
  ariaSort,
  batchHeadline,
  batchMetaText,
  batchPct,
  batchTickersText,
  checkFromValidation,
  compareBlockReason,
  compareButtonLabel,
  currencyUnitText,
  currentStepText,
  dataSourceLabel,
  describeAdd,
  draftTickers,
  evidenceLabel,
  evidenceSubText,
  FORECAST_VOL_ESTIMATE_SUB,
  FORECAST_VOL_MIXED_LABEL,
  findBatch,
  fmtLastClose,
  fmtMove,
  fmtPercentile,
  fmtProbability,
  fmtVolRange,
  groupIncluded,
  hasEstimateRows,
  invalidTickers,
  isEstimateRow,
  knownBatches,
  levelLabel,
  listJoin,
  liveStatusText,
  looksLikeName,
  nameNotice,
  nextHeaderSort,
  normalizeSymbol,
  ordinal,
  parseBatchMessage,
  parseSortValue,
  parseStoredDraft,
  pendingName,
  percentileMarker,
  pickBatchId,
  regimeCell,
  rowFraction,
  rowStatus,
  runningRow,
  sortDescription,
  sortOptionLabel,
  sortRows,
  sortValue,
  splitServerErrors,
  splitTickerText,
  templateSummary,
  tickerDraftReducer,
  tierNote,
  volLabel,
  volSubText,
  type TickerDraft,
  type TickerDraftAction,
} from "../src/views/compare/compareModel.ts";
import type { WatchlistBatch, WatchlistIndex, WatchlistRow } from "../src/api/types.ts";
import { UNIT_SPACE } from "../src/lib/format.ts";

const NNBSP = UNIT_SPACE; // U+202F, the unit space of lib/format.ts

function row(ticker: string, over: Partial<WatchlistRow> = {}): WatchlistRow {
  return {
    ticker,
    status: "done",
    run_id: `run-${ticker}`,
    error: null,
    is_synthetic: false,
    last_session: "2026-09-30",
    last_close: 100,
    trailing_vol_20: 0.15,
    forecast_vol: 0.2,
    lower: 0.15,
    upper: 0.3,
    vol_level: "normal",
    forecast_percentile: 50,
    expected_move_pct: 0.056,
    regime_display: "S1 · Calm uptrend",
    regime_probability: 0.9,
    evidence_grade: "mixed",
    evidence_label: "Mixed evidence",
    tier: "full",
    currency: "USD",
    ...over,
  };
}

const pendingRow = (t: string): WatchlistRow =>
  row(t, {
    status: "pending",
    run_id: null,
    last_session: null,
    last_close: null,
    trailing_vol_20: null,
    forecast_vol: null,
    lower: null,
    upper: null,
    vol_level: null,
    forecast_percentile: null,
    expected_move_pct: null,
    regime_display: null,
    regime_probability: null,
    evidence_grade: null,
    evidence_label: null,
    tier: null,
    currency: null,
  });

function batch(over: Partial<WatchlistBatch> = {}): WatchlistBatch {
  return {
    batch_id: "b1",
    status: "done",
    horizon: 20,
    mode: "market",
    progress: 1,
    message: "Compared 3 tickers: 3 done.",
    created_at: "2026-09-30T19:33:10+00:00",
    finished_at: "2026-09-30T19:33:26+00:00",
    rows: [row("SPY"), row("QQQ"), row("IWM")],
    ...over,
  };
}

const run = (state: TickerDraft, ...actions: TickerDraftAction[]): TickerDraft => actions.reduce((s, a) => tickerDraftReducer(s, a), state);

// ---------------------------------------------------------------------------------------
// Symbols are never rewritten
// ---------------------------------------------------------------------------------------
test("normalizeSymbol upper-cases ASCII only and never substitutes other text", () => {
  assert.equal(normalizeSymbol("  spy "), "SPY");
  assert.equal(normalizeSymbol("brk.b"), "BRK.B");
  assert.equal(normalizeSymbol("brk-b"), "BRK-B");
  assert.equal(normalizeSymbol(""), "");
  assert.equal(normalizeSymbol("   "), "");
  // JavaScript's toUpperCase would give "SPI" and "STRASSE": the server must see the real text.
  assert.equal("spı".toUpperCase(), "SPI");
  assert.equal(normalizeSymbol("spı"), "spı");
  assert.equal(normalizeSymbol("straße"), "straße");
  assert.equal(normalizeSymbol("ÄPL"), "ÄPL");
  assert.equal(normalizeSymbol("^gspc"), "^GSPC"); // invalid, but left for the server to explain
});

test("splitTickerText separates finished symbols from the one being typed", () => {
  assert.deepEqual(splitTickerText("spy, qqq aapl"), { complete: ["SPY", "QQQ"], pending: "aapl" });
  assert.deepEqual(splitTickerText("spy, "), { complete: ["SPY"], pending: "" });
  assert.deepEqual(splitTickerText("spy;qqq;"), { complete: ["SPY", "QQQ"], pending: "" });
  assert.deepEqual(splitTickerText("spy\tqqq\nnvda"), { complete: ["SPY", "QQQ"], pending: "nvda" });
  assert.deepEqual(splitTickerText("sp"), { complete: [], pending: "sp" });
  assert.deepEqual(splitTickerText("spy, qqq aapl", true), { complete: ["SPY", "QQQ", "AAPL"], pending: "" });
  assert.deepEqual(splitTickerText(" , ;  ", true), { complete: [], pending: "" });
});

test("addTickers de-duplicates, keeps order and stops at the limit", () => {
  const a = addTickers(["SPY"], ["qqq", "spy", "QQQ", "aapl"], 10);
  assert.deepEqual(a.tickers, ["SPY", "QQQ", "AAPL"]);
  assert.deepEqual(a.added, ["QQQ", "AAPL"]);
  assert.deepEqual(a.duplicates, ["SPY", "QQQ"]);
  assert.deepEqual(a.dropped, []);

  const full = addTickers(["A", "B", "C"], ["D", "E", "A"], 4);
  assert.deepEqual(full.tickers, ["A", "B", "C", "D"]);
  assert.deepEqual(full.dropped, ["E"]);
  assert.deepEqual(full.duplicates, ["A"]);
  assert.equal(describeAdd(full, 4), "Added D. A is already in the list. Only 4 tickers fit. Not added: E. 4 of 4 tickers.");
  assert.equal(describeAdd(addTickers([], [], 10)), "");
});

test("the ticker editor: typing, separators, paste, Return, Backspace, remove, groups, clear, set", () => {
  let s = run(EMPTY_DRAFT, { type: "input", text: "sp" });
  assert.deepEqual(s, { tickers: [], text: "sp", notice: null });
  s = run(s, { type: "input", text: "spy," });
  assert.deepEqual(s.tickers, ["SPY"]);
  assert.equal(s.text, "");
  assert.equal(s.notice, "Added SPY. 1 of 10 tickers.");

  // Paste: everything becomes chips, including what was already typed.
  s = run(s, { type: "input", text: "qqq" }, { type: "paste", text: "aapl, nvda spy" });
  assert.deepEqual(s.tickers, ["SPY", "QQQ", "AAPL", "NVDA"]);
  assert.equal(s.text, "");
  assert.equal(s.notice, "Added QQQ, AAPL and NVDA. SPY is already in the list. 4 of 10 tickers.");

  // Return / leaving the field commits the typed text.
  s = run(s, { type: "input", text: "msft" }, { type: "commit" });
  assert.deepEqual(s.tickers, ["SPY", "QQQ", "AAPL", "NVDA", "MSFT"]);
  assert.equal(run(s, { type: "commit" }), s, "committing nothing changes nothing");

  // Backspace in an empty input removes the last chip, but not while text is typed.
  const typing = run(s, { type: "input", text: "t" });
  assert.equal(run(typing, { type: "removeLast" }), typing);
  s = run(s, { type: "removeLast" });
  assert.deepEqual(s.tickers, ["SPY", "QQQ", "AAPL", "NVDA"]);
  assert.equal(s.notice, "Removed MSFT. 4 of 10 tickers.");

  s = run(s, { type: "remove", symbol: "QQQ" });
  assert.deepEqual(s.tickers, ["SPY", "AAPL", "NVDA"]);
  assert.equal(run(s, { type: "remove", symbol: "ZZZ" }), s);

  // A group adds what fits (10 at most) and reports the rest.
  s = run(s, { type: "add", symbols: QUICK_ADD_GROUPS[1]!.tickers }, { type: "add", symbols: QUICK_ADD_GROUPS[0]!.tickers });
  assert.deepEqual(s.tickers, ["SPY", "AAPL", "NVDA", "MSFT", "AMZN", "GOOGL", "META", "QQQ", "IWM", "DIA"]);
  assert.equal(s.tickers.length, 10);
  assert.match(s.notice ?? "", /Added QQQ, IWM and DIA\. SPY is already in the list\. 10 of 10 tickers\./);
  const over = run(s, { type: "input", text: "tsla " });
  assert.deepEqual(over.tickers, s.tickers);
  assert.equal(over.notice, "Only 10 tickers fit. Not added: TSLA. 10 of 10 tickers.");

  s = run(s, { type: "clear" });
  assert.deepEqual(s, { tickers: [], text: "", notice: "Removed every ticker. 0 of 10 tickers." });
  assert.equal(run(s, { type: "clear" }), s);

  s = run(s, { type: "set", tickers: ["iwm", "DIA", "iwm"] });
  assert.deepEqual(s.tickers, ["IWM", "DIA"]);
  assert.equal(s.notice, "The list now has IWM and DIA. 2 of 10 tickers.");
  assert.deepEqual(run(EMPTY_DRAFT, { type: "set", tickers: ["spy"], silent: true }), { tickers: ["SPY"], text: "", notice: null });
});

test("draftTickers counts the text still being typed", () => {
  assert.deepEqual(draftTickers({ tickers: ["SPY"], text: "qqq", notice: null }), ["SPY", "QQQ"]);
  assert.deepEqual(draftTickers({ tickers: ["SPY"], text: " spy ", notice: null }), ["SPY"]);
  assert.deepEqual(draftTickers(EMPTY_DRAFT), []);
});

test("quick-add groups are the two named sets", () => {
  assert.deepEqual(
    QUICK_ADD_GROUPS.map((g) => [g.label, [...g.tickers]]),
    [
      ["Index ETFs", ["SPY", "QQQ", "IWM", "DIA"]],
      ["Mega caps", ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META"]],
    ],
  );
  assert.equal(groupIncluded(QUICK_ADD_GROUPS[0]!, ["DIA", "IWM", "QQQ", "SPY", "AAPL"]), true);
  assert.equal(groupIncluded(QUICK_ADD_GROUPS[0]!, ["SPY", "QQQ"]), false);
});

// ---------------------------------------------------------------------------------------
// Checks, server errors and the Compare gate
// ---------------------------------------------------------------------------------------
test("symbol checks and the server's per-ticker errors", () => {
  assert.deepEqual(checkFromValidation({ ok: true, symbol: "SPY", error: null, known_name: "SPDR S&P 500 ETF Trust" }), {
    status: "ok",
    name: "SPDR S&P 500 ETF Trust",
  });
  assert.deepEqual(checkFromValidation({ ok: false, symbol: null, error: "Too long.", known_name: null }), { status: "invalid", error: "Too long." });
  assert.deepEqual(checkFromValidation({ ok: false, symbol: null, error: null, known_name: null }), {
    status: "invalid",
    error: "This is not a valid ticker symbol.",
  });
  assert.deepEqual(
    invalidTickers(["SPY", "SP Y", "X"], { SPY: { status: "ok", name: null }, "SP Y": { status: "invalid", error: "bad" }, X: { status: "checking" } }),
    [{ symbol: "SP Y", error: "bad" }],
  );

  const split = splitServerErrors(
    ["Ticker 2: 'TOOLONGSYMBOL1' is too long.", "Start date: must be before the end date.", "Ticker 9: out of range"],
    ["SPY", "TOOLONGSYMBOL1"],
  );
  assert.deepEqual(split.byTicker, [{ symbol: "TOOLONGSYMBOL1", text: "'TOOLONGSYMBOL1' is too long." }]);
  assert.deepEqual(split.general, ["Start date: must be before the end date.", "Ticker 9: out of range"]);
});

test("compareBlockReason explains why Compare cannot start, most important reason first", () => {
  const ok = { tickers: 3, invalid: [], busy: false, batchRunning: false, submitting: false };
  assert.equal(compareBlockReason(ok), null);
  assert.equal(compareBlockReason({ ...ok, submitting: true, busy: true }), "Sending the request…");
  assert.match(compareBlockReason({ ...ok, busy: true, batchRunning: true }) ?? "", /single-ticker analysis is running.*Compare unlocks when it finishes/);
  assert.equal(compareBlockReason({ ...ok, batchRunning: true }), "A comparison is running. You can start another one when it has finished.");
  assert.equal(compareBlockReason({ ...ok, tickers: 0 }), "Add at least one ticker to compare.");
  assert.equal(compareBlockReason({ ...ok, invalid: ["SP Y"] }), "Remove or correct SP Y first: it is not a valid symbol.");
  assert.equal(compareBlockReason({ ...ok, invalid: ["A!", "B!"] }), "Remove or correct A! and B! first: they are not valid symbols.");
  assert.equal(compareButtonLabel(0), "Compare");
  assert.equal(compareButtonLabel(1), "Compare 1 ticker");
  assert.equal(compareButtonLabel(4), "Compare 4 tickers");
});

test("the stored draft is validated field by field", () => {
  assert.equal(COMPARE_DRAFT_KEY, "aqrt.compare.draft.v1");
  assert.deepEqual(parseStoredDraft({ tickers: ["spy", "SPY", 3, "qqq"], horizon: 5, mode: "synthetic" }), {
    tickers: ["SPY", "QQQ"],
    horizon: 5,
    mode: "synthetic",
  });
  assert.deepEqual(parseStoredDraft({ tickers: "SPY", horizon: 10, mode: "live" }), { tickers: [], horizon: null, mode: null });
  assert.deepEqual(parseStoredDraft(undefined), { tickers: [], horizon: null, mode: null });
  const many = Array.from({ length: 14 }, (_, i) => `T${i}`);
  assert.equal(parseStoredDraft({ tickers: many }).tickers.length, 10);
});

// ---------------------------------------------------------------------------------------
// Which comparison is shown
// ---------------------------------------------------------------------------------------
test("pickBatchId: the requested one, else the running one, else the newest", () => {
  const b1 = batch({ batch_id: "old" });
  const b2 = batch({ batch_id: "new" });
  const running = batch({ batch_id: "run", status: "running", progress: 0.2, finished_at: null });
  const idx: WatchlistIndex = { active: running, recent: [b2, b1] };
  assert.equal(pickBatchId("old", idx), "old");
  assert.equal(pickBatchId("  ", idx), "run");
  assert.equal(pickBatchId(null, idx), "run");
  assert.equal(pickBatchId(undefined, { active: null, recent: [b2, b1] }), "new");
  assert.equal(pickBatchId(undefined, { active: null, recent: [] }), null);
  assert.equal(pickBatchId(undefined, undefined), null);
  assert.equal(pickBatchId("gone", undefined), "gone");
  assert.deepEqual(knownBatches({ active: running, recent: [running, b2, b1] }).map((b) => b.batch_id), ["run", "new", "old"]);
  assert.equal(findBatch(idx, "old"), b1);
  assert.equal(findBatch(idx, "nope"), null);
  assert.equal(findBatch(idx, null), null);
});

test("batch labels", () => {
  assert.equal(batchTickersText(batch()), "SPY, QQQ, IWM");
  const ten = batch({ rows: ["A", "B", "C", "D", "E", "F"].map((t) => row(t)) });
  assert.equal(batchTickersText(ten), "A, B, C, D and 2 more");
  assert.equal(batchTickersText(batch({ rows: ["A", "B", "C", "D", "E"].map((t) => row(t)) })), "A, B, C, D, E");
  assert.equal(dataSourceLabel("synthetic"), "Offline demo (synthetic data)");
  assert.equal(dataSourceLabel("market"), "Market data (end-of-day)");
  assert.equal(
    batchMetaText(batch({ horizon: 5, mode: "synthetic" })),
    "Next 5 trading days · Offline demo (synthetic data) · started 2026-09-30 19:33 UTC",
  );
  assert.equal(listJoin([]), "");
  assert.equal(listJoin(["A"]), "A");
  assert.equal(listJoin(["A", "B", "C"]), "A, B and C");
});

// ---------------------------------------------------------------------------------------
// Progress and status
// ---------------------------------------------------------------------------------------
test("row progress follows the server formula progress = (finished + current fraction) / rows", () => {
  // 4 rows, row 1 running and half done: (1 + 0.5) / 4.
  const b = batch({ status: "running", progress: (1 + 0.5) / 4, rows: [row("A"), row("B", { status: "running" }), pendingRow("C"), pendingRow("D")] });
  assert.equal(rowFraction(b, 1), 0.5);
  assert.equal(rowFraction(b, 0), null);
  assert.equal(rowFraction(b, 2), null);
  assert.equal(rowFraction(b, 9), null);
  assert.deepEqual(rowStatus(b, 1), { tone: "running", label: `Analysing 50${NNBSP}%`, pct: 50 });
  assert.deepEqual(rowStatus(b, 0), { tone: "done", label: "Done", pct: null });
  assert.deepEqual(rowStatus(b, 2), { tone: "waiting", label: "Waiting", pct: null });
  assert.deepEqual(rowStatus(batch({ rows: [row("X", { status: "failed" })] }), 0), { tone: "failed", label: "Failed", pct: null });
  assert.equal(batchPct(b), 38);
  assert.equal(batchPct({ status: "done", progress: 0.97 }), 100);
  assert.equal(batchPct({ status: "failed", progress: 0.5 }), 50);
  assert.equal(batchPct({ status: "running", progress: Number.NaN }), 0);
  assert.equal(batchPct({ status: "running", progress: 1.7 }), 100);
  assert.equal(runningRow(b)?.ticker, "B");
  // Clamped when the numbers overshoot (a row just finished, the next one not marked yet).
  assert.equal(rowFraction(batch({ progress: 0.99, rows: [row("A", { status: "running" })] }), 0), 0.99);
  assert.equal(rowFraction(batch({ progress: 0.2, rows: [row("A"), row("B", { status: "running" })] }), 1), 0);
});

test("batch messages recorded from a live batch map to plain steps", () => {
  assert.deepEqual(parseBatchMessage("QQQ (2 of 3): Walk-forward forecasts, 20-session horizon"), {
    ticker: "QQQ",
    position: 2,
    total: 3,
    step: "Walk-forward forecasts, 20-session horizon",
  });
  assert.deepEqual(parseBatchMessage("BRK.B (1 of 2): starting"), { ticker: "BRK.B", position: 1, total: 2, step: "starting" });
  assert.equal(parseBatchMessage("Comparing 3 tickers (synthetic demo data), one at a time…"), null);
  assert.equal(parseBatchMessage("Compared 3 tickers: 3 done."), null);
  assert.equal(parseBatchMessage(null), null);

  const running = (message: string, mode: "market" | "synthetic" = "synthetic", progress = 0.1): WatchlistBatch =>
    batch({ status: "running", mode, message, progress, rows: [row("DIA", { status: "running" }), pendingRow("IWM"), pendingRow("NVDA")] });
  const cases: [string, string][] = [
    ["DIA (1 of 3): Loading DIA (synthetic demo data)", "Generating simulated prices"],
    ["DIA (1 of 3): Walk-forward forecasts, 5-session horizon", "Training forecasts"],
    ["DIA (1 of 3): h=5: tuning fit 8/60", "Training forecasts (5-trading-day forecast: tuning, fit 8 of 60)"],
    ["DIA (1 of 3): h=5: walk-forward fit 1/174", "Training forecasts (5-trading-day forecast: model fit 1 of 174)"],
    ["DIA (1 of 3): h=5: walk-forward complete", "Training forecasts (5-trading-day forecast: done)"],
    ["DIA (1 of 3): Fitting causal walk-forward regime model", "Finding market regimes"],
    ["DIA (1 of 3): Block permutation importance on the final holdout", "Measuring what the model relies on"],
    ["DIA (1 of 3): Simulating volatility-targeting backtests", "Simulating the backtest"],
    ["DIA (1 of 3): Writing experiment manifest", "Saving results"],
    ["DIA (1 of 3): Research run complete", "Saving results"],
    ["DIA (1 of 3): starting", "Starting"],
    ["DIA (1 of 3): done", "Finished"],
    ["DIA (1 of 3): failed", "Could not be analysed"],
  ];
  for (const [message, expected] of cases) assert.equal(currentStepText(running(message)), expected, message);
  assert.equal(currentStepText(running("SPY (1 of 2): Loading SPY (market data)", "market")), "Downloading prices");
  assert.equal(currentStepText(batch()), null, "nothing runs in a finished batch");
  assert.equal(currentStepText(running("Comparing 3 tickers (synthetic demo data), one at a time…")), null);
});

test("headlines and live status are plain and count rows", () => {
  const b = batch({
    status: "running",
    progress: 0.4,
    message: "IWM (2 of 3): h=20: walk-forward fit 12/48",
    rows: [row("SPY"), row("IWM", { status: "running" }), pendingRow("DIA")],
  });
  assert.equal(batchHeadline(b), "Comparing 3 tickers: 1 of 3 finished");
  // The live region names the step only; the fit counts change too often to announce.
  assert.equal(liveStatusText(b), "Comparing 3 tickers: 1 of 3 finished. Now analysing IWM: Training forecasts.");
  assert.equal(currentStepText(b), "Training forecasts (20-trading-day forecast: model fit 12 of 48)");
  assert.equal(currentStepText(b, false), "Training forecasts");
  assert.equal(batchHeadline(batch({ status: "queued", progress: 0, rows: [pendingRow("SPY")] })), "Waiting to start: 1 ticker");
  assert.equal(batchHeadline(batch()), "Compared 3 tickers: all analysed");
  assert.equal(liveStatusText(batch()), "Compared 3 tickers: all analysed.");
  const mixed = batch({ rows: [row("SPY"), row("ZZZZ", { status: "failed", run_id: null, error: "Ticker not found: ..." })] });
  assert.equal(batchHeadline(mixed), "Compared 2 tickers: 1 analysed, 1 could not be analysed");
  const none = batch({ status: "failed", rows: [row("ZZZZ", { status: "failed" })] });
  assert.equal(batchHeadline(none), "The comparison stopped: the ticker could not be analysed");
  const none2 = batch({ status: "failed", rows: [row("ZZZZ", { status: "failed" }), row("YYYY", { status: "failed" })] });
  assert.equal(batchHeadline(none2), "The comparison stopped: none of the 2 tickers could be analysed");
  const early = batch({ status: "failed", rows: [row("SPY"), row("QQQ", { status: "failed" })] });
  assert.equal(batchHeadline(early), "The comparison stopped early: 1 of 2 analysed");
});

// ---------------------------------------------------------------------------------------
// Display strings (rounding only; the numbers are the API's)
// ---------------------------------------------------------------------------------------
test("percentiles are rounded down so the text never crosses a level threshold", () => {
  assert.deepEqual([1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 100, 101, 111].map(ordinal), [
    "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd", "100th", "101st", "111th",
  ]);
  assert.equal(fmtPercentile(53.056426332288396), "53rd percentile");
  assert.equal(fmtPercentile(74.9), "74th percentile"); // still "About normal" (< 75)
  assert.equal(fmtPercentile(89.99), "89th percentile"); // still "Higher than usual" (< 90)
  assert.equal(fmtPercentile(90), "90th percentile");
  assert.equal(fmtPercentile(0), "0th percentile");
  assert.equal(fmtPercentile(100), "100th percentile");
  assert.equal(fmtPercentile(null), "n/a");
  assert.equal(fmtPercentile(Number.NaN), "n/a");
  assert.equal(percentileMarker(120), 100);
  assert.equal(percentileMarker(-3), 0);
  assert.equal(percentileMarker(null), null);
  assert.deepEqual([...LEVEL_THRESHOLDS], [25, 75, 90]);
});

test("row values: close, range, typical move, probability, level and evidence", () => {
  assert.deepEqual(fmtLastClose(row("SPY", { last_close: 866.6491912742487 })), { price: "$866.65", unit: "USD" });
  assert.deepEqual(fmtLastClose(row("SPY", { last_close: 866.6491912742487, is_synthetic: true })), { price: "866.65", unit: "simulated price units" });
  assert.deepEqual(fmtLastClose(row("SPY", { last_close: null })), { price: "n/a", unit: null });
  assert.equal(fmtVolRange(0.15027660120433892, 0.3003669381299179), `15.0 to 30.0${NNBSP}%`);
  assert.equal(fmtVolRange(null, 0.3), "n/a");
  assert.equal(fmtMove(0.06729318026755056), `±6.7${NNBSP}%`);
  assert.equal(fmtMove(null), "n/a");
  assert.equal(fmtProbability(0.9299842363570295), `93${NNBSP}%`);
  assert.equal(fmtProbability(1), `100${NNBSP}%`);
  assert.equal(fmtProbability(null), "n/a");
  assert.equal(levelLabel("elevated"), "Higher than usual");
  assert.equal(levelLabel(null), "n/a");
  assert.equal(evidenceLabel("weak"), "Weak evidence");
  assert.equal(evidenceLabel("mixed", "Mixed evidence"), "Mixed evidence");
  assert.equal(evidenceLabel(null), "n/a");
  assert.equal(
    templateSummary({ start: "2016-01-01", end: "2026-09-30", model: "gbm_qlike", target_vol_pct: 10 }, "Gradient boosting (QLIKE)"),
    `Other settings come from the research setup: data from 2016-01-01 to 2026-09-30, model Gradient boosting (QLIKE), backtest target 10${NNBSP}% a year.`,
  );
});

// ---------------------------------------------------------------------------------------
// Sorting
// ---------------------------------------------------------------------------------------
test("column headers cycle first direction, other direction, order added", () => {
  let s = nextHeaderSort(null, "forecast_vol");
  assert.deepEqual(s, { key: "forecast_vol", dir: "desc" });
  s = nextHeaderSort(s, "forecast_vol");
  assert.deepEqual(s, { key: "forecast_vol", dir: "asc" });
  assert.equal(nextHeaderSort(s, "forecast_vol"), null);
  assert.deepEqual(nextHeaderSort(s, "ticker"), { key: "ticker", dir: "asc" });
  assert.deepEqual(nextHeaderSort({ key: "ticker", dir: "asc" }, "ticker"), { key: "ticker", dir: "desc" });
  assert.equal(nextHeaderSort({ key: "ticker", dir: "desc" }, "ticker"), null);
  assert.equal(ariaSort({ key: "ticker", dir: "desc" }, "ticker"), "descending");
  assert.equal(ariaSort({ key: "ticker", dir: "asc" }, "ticker"), "ascending");
  assert.equal(ariaSort({ key: "ticker", dir: "asc" }, "forecast_vol"), undefined);
  assert.equal(ariaSort(null, "ticker"), undefined);
});

test("every sortable column sorts, missing values last, ties in the order added", () => {
  const rows = [
    row("AAA", { forecast_vol: 0.2, vol_level: "normal", forecast_percentile: 50, expected_move_pct: 0.05, regime_probability: 0.7, evidence_grade: "mixed" }),
    row("BBB", { forecast_vol: 0.4, vol_level: "high", forecast_percentile: 95, expected_move_pct: 0.11, regime_probability: 0.99, evidence_grade: "weak" }),
    pendingRow("CCC"),
    row("DDD", { forecast_vol: 0.1, vol_level: "low", forecast_percentile: 10, expected_move_pct: 0.03, regime_probability: 0.5, evidence_grade: "stronger" }),
    row("EEE", { forecast_vol: 0.2, vol_level: "normal", forecast_percentile: 60, expected_move_pct: 0.05, regime_probability: 0.7, evidence_grade: "unavailable" }),
  ];
  const order = (key: Parameters<typeof nextHeaderSort>[1], dir: "asc" | "desc") => sortRows(rows, { key, dir }).map((r) => r.ticker).join(" ");
  assert.equal(sortRows(rows, null).map((r) => r.ticker).join(" "), "AAA BBB CCC DDD EEE");
  assert.notEqual(sortRows(rows, null), rows, "a copy, never the input array");
  assert.equal(order("forecast_vol", "desc"), "BBB AAA EEE DDD CCC");
  assert.equal(order("forecast_vol", "asc"), "DDD AAA EEE BBB CCC");
  assert.equal(order("vol_level", "desc"), "BBB AAA EEE DDD CCC");
  assert.equal(order("forecast_percentile", "desc"), "BBB EEE AAA DDD CCC");
  assert.equal(order("expected_move_pct", "asc"), "DDD AAA EEE BBB CCC");
  assert.equal(order("regime_probability", "desc"), "BBB AAA EEE DDD CCC");
  // Evidence: stronger > mixed > weak; "not available" sorts with the missing values.
  assert.equal(order("evidence_grade", "desc"), "DDD AAA BBB CCC EEE");
  assert.equal(order("evidence_grade", "asc"), "BBB AAA DDD CCC EEE");
  assert.equal(order("ticker", "desc"), "EEE DDD CCC BBB AAA");
});

test("sort menu values round-trip and every option describes both directions", () => {
  for (const option of SORT_OPTIONS) {
    for (const dir of ["asc", "desc"] as const) {
      const state = { key: option.key, dir };
      assert.deepEqual(parseSortValue(sortValue(state)), state);
      const text = sortDescription(state);
      assert.ok(text.startsWith("Sorted by "), text);
      assert.ok(text.includes(dir === "desc" ? option.desc : option.asc), text);
      assert.ok(text.endsWith("Rows without a value are listed last."), text);
    }
  }
  assert.equal(parseSortValue(""), null);
  assert.equal(parseSortValue("forecast_vol"), null);
  assert.equal(parseSortValue("nope:asc"), null);
  assert.equal(parseSortValue("forecast_vol:sideways"), null);
  assert.equal(sortValue(null), "");
  assert.equal(sortDescription(null), "In the order added.");
  assert.equal(sortDescription({ key: "forecast_vol", dir: "desc" }), "Sorted by forecast volatility, highest first. Rows without a value are listed last.");
  // With basic rows (simple EWMA estimates) in the batch, the forecast-volatility sort says so.
  assert.equal(
    sortDescription({ key: "forecast_vol", dir: "desc" }, true),
    "Sorted by forecast volatility (simple estimate for basic rows), highest first. Rows without a value are listed last.",
  );
  assert.equal(sortDescription({ key: "expected_move_pct", dir: "desc" }, true), sortDescription({ key: "expected_move_pct", dir: "desc" }));
  const keys = SORT_OPTIONS.map((o) => o.key);
  for (const required of ["forecast_vol", "vol_level", "forecast_percentile", "expected_move_pct", "regime_probability", "evidence_grade"] as const) {
    assert.ok(keys.includes(required), required);
  }
  assert.deepEqual(SORT_OPTIONS.filter((o) => o.detailedOnly).map((o) => o.key), ["trailing_vol_20"]);
});

// ---------------------------------------------------------------------------------------
// Any stock or ETF: the search box, listing currencies and analysis tiers
// ---------------------------------------------------------------------------------------
test("the search box keeps spaces while typing (names), commas still make chips, Return splits lists", () => {
  const typing = (text: string): TickerDraftAction => ({ type: "input", text, keepSpaces: true });
  // A company name with spaces stays one search text.
  let s = run(EMPTY_DRAFT, typing("toyota motor"));
  assert.deepEqual(s, { tickers: [], text: "toyota motor", notice: null });
  // A comma finishes symbols, including a space-separated list typed before it.
  s = run(EMPTY_DRAFT, typing("spy qqq, ia"));
  assert.deepEqual(s.tickers, ["SPY", "QQQ"]);
  assert.equal(s.text, "ia");
  s = run(EMPTY_DRAFT, typing("vod.l; 7203.t;"));
  assert.deepEqual(s.tickers, ["VOD.L", "7203.T"]);
  assert.equal(s.text, "");
  // Return / leaving the field: the typed text is a list, spaces included (as before).
  s = run(EMPTY_DRAFT, typing("aapl msft"), { type: "commit" });
  assert.deepEqual(s.tickers, ["AAPL", "MSFT"]);
  // Without keepSpaces (the former plain input) a space still separates at once.
  assert.deepEqual(run(EMPTY_DRAFT, { type: "input", text: "spy " }).tickers, ["SPY"]);
  assert.equal(splitTickerText("toyota motor", false, true).pending, "toyota motor");
  assert.deepEqual(splitTickerText("toyota motor", true, true).complete, ["TOYOTA", "MOTOR"]);
});

test("a name typed to search is never split into junk chips when leaving the field or pressing Compare", () => {
  const typing = (text: string): TickerDraftAction => ({ type: "input", text, keepSpaces: true });
  // Inner spaces and no comma or semicolon: a name ("toyota motor"), not a list.
  assert.equal(looksLikeName("toyota motor"), true);
  assert.equal(looksLikeName("  toyota   motor  "), true);
  assert.equal(looksLikeName("toyota"), false, "one word is a symbol as typed");
  assert.equal(looksLikeName("VOD.L"), false);
  assert.equal(looksLikeName("spy, qqq aapl"), false, "a comma makes it a list");
  assert.equal(looksLikeName("spy; qqq aapl"), false);
  assert.equal(looksLikeName(""), false);
  assert.equal(looksLikeName("   "), false);
  const notice = '"toyota motor" looks like a name: pick a match from the list, or separate symbols with commas.';
  assert.equal(nameNotice("  toyota   motor "), notice);

  // Leaving the field (Tab, or the mouse-down on Compare) keeps a name in the field, with a notice.
  let s = run(EMPTY_DRAFT, typing("toyota motor"), { type: "blur" });
  assert.deepEqual(s, { tickers: [], text: "toyota motor", notice });
  assert.equal(run(s, { type: "blur" }), s, "leaving again changes nothing");
  // ... while a single symbol or a comma list is added as before.
  s = run(EMPTY_DRAFT, typing("vod.l"), { type: "blur" });
  assert.deepEqual(s, { tickers: ["VOD.L"], text: "", notice: "Added VOD.L. 1 of 10 tickers." });
  s = run(EMPTY_DRAFT, { type: "set", tickers: ["SPY"], silent: true }, { type: "blur" });
  assert.deepEqual(s.tickers, ["SPY"], "nothing typed: nothing happens");
  assert.equal(s.notice, null);

  // The submission does not count the name and is blocked with the same sentence.
  const named: TickerDraft = { tickers: ["SPY"], text: "toyota motor", notice: null };
  assert.deepEqual(draftTickers(named), ["SPY"]);
  assert.equal(pendingName(named), "toyota motor");
  assert.equal(pendingName({ text: "qqq" }), null);
  assert.deepEqual(draftTickers({ tickers: ["SPY"], text: "qqq", notice: null }), ["SPY", "QQQ"]);
  const gate = { tickers: 1, invalid: [], busy: false, batchRunning: false, submitting: false };
  assert.equal(compareBlockReason({ ...gate, pendingName: "toyota motor" }), notice);
  assert.equal(compareBlockReason({ ...gate, tickers: 0, pendingName: "toyota motor" }), notice, "before 'add at least one ticker'");
  assert.equal(compareBlockReason({ ...gate, pendingName: null }), null);
  assert.equal(compareBlockReason({ ...gate, pendingName: "qqq" }), null, "a single symbol is not a name");
  // Running or submitting still comes first.
  assert.equal(compareBlockReason({ ...gate, submitting: true, pendingName: "toyota motor" }), "Sending the request…");

  // Return with the list closed (Escape, then Return) still adds a space-separated list on purpose.
  assert.deepEqual(run(EMPTY_DRAFT, typing("aapl msft"), { type: "commit" }).tickers, ["AAPL", "MSFT"]);
});

test("picking a search result adds the provider's symbol exactly and clears the search text", () => {
  let s = run(EMPTY_DRAFT, { type: "input", text: "vodafone", keepSpaces: true }, { type: "pick", symbol: "VOD.L" });
  assert.deepEqual(s, { tickers: ["VOD.L"], text: "", notice: "Added VOD.L. 1 of 10 tickers." });
  s = run(s, { type: "pick", symbol: "M&M.NS" });
  assert.deepEqual(s.tickers, ["VOD.L", "M&M.NS"], "never rewritten");
  const again = run(s, { type: "input", text: "voda", keepSpaces: true }, { type: "pick", symbol: "VOD.L" });
  assert.deepEqual(again.tickers, ["VOD.L", "M&M.NS"]);
  assert.equal(again.text, "");
  assert.equal(again.notice, "VOD.L is already in the list. 2 of 10 tickers.");
  const full = run(EMPTY_DRAFT, { type: "set", tickers: ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"] }, { type: "pick", symbol: "VOD.L" });
  assert.equal(full.tickers.length, 10);
  assert.equal(full.notice, "Only 10 tickers fit. Not added: VOD.L. 10 of 10 tickers.");
});

test("last closes are in each listing's own currency, with the unit in words", () => {
  const close = (currency: string | null, last_close: number | null = 123.9000015258789, is_synthetic = false) =>
    fmtLastClose(row("X", { currency, last_close, is_synthetic }));
  assert.deepEqual(close("USD", 293.6700134277344), { price: "$293.67", unit: "USD" });
  assert.deepEqual(close("GBp"), { price: "123.90p", unit: "GBp" });
  // A quoted close keeps its precision (Tokyo quotes 0.5-yen ticks), never rounded to whole yen.
  assert.deepEqual(close("JPY", 2845.5), { price: "¥2,845.50", unit: "JPY" });
  assert.deepEqual(close("JPY", 2845), { price: "¥2,845.00", unit: "JPY" });
  assert.deepEqual(close("EUR", 5.5), { price: "€5.50", unit: "EUR" });
  assert.deepEqual(close("XYZ", 5.5), { price: "5.50 XYZ", unit: "XYZ" });
  assert.deepEqual(close(null), { price: "123.90", unit: "currency not reported" });
  assert.deepEqual(close(null, 866.6491912742487, true), { price: "866.65", unit: "simulated price units" });
  assert.deepEqual(close("GBp", null), { price: "n/a", unit: null });
  assert.equal(currencyUnitText("GBp", false), "GBp");
  assert.equal(currencyUnitText("USD", true), "simulated price units");
  assert.equal(currencyUnitText(undefined, false), "currency not reported");
});

// A real market comparison (ARM short, CRCL basic, VOD.L full in GBp, ZZZZQX failed), recorded on
// 2026-09-30 from GET /api/watchlist/{id} on a private backend (port 8311, cached prices to 2026-09-29).
const TIER_ROWS: WatchlistRow[] = [
  row("ARM", {
    last_close: 293.6700134277344, trailing_vol_20: 0.9366676476786949, forecast_vol: 0.5988227667887223, lower: 0.5748232071695825,
    upper: 1.0163915464264321, vol_level: "normal", forecast_percentile: 46.65718349928876, expected_move_pct: 0.16869920305993027,
    regime_display: "S4 · Elevated-vol strong downtrend, in drawdown", regime_probability: 0.9998194958344631, evidence_grade: "weak",
    evidence_label: "Weak evidence", tier: "short", currency: "USD",
  }),
  row("CRCL", {
    last_close: 83.69999694824219, trailing_vol_20: 0.9583198312217887, forecast_vol: 0.8725647605679971, lower: null, upper: null,
    vol_level: "normal", forecast_percentile: 37.62057877813505, expected_move_pct: 0.24581727330673736, regime_display: null,
    regime_probability: null, evidence_grade: "unavailable", evidence_label: "Not available", tier: "basic", currency: "USD",
  }),
  row("VOD.L", {
    last_close: 123.9000015258789, trailing_vol_20: 0.255161753913726, forecast_vol: 0.23718755436503122, lower: 0.14960682356797134,
    upper: 0.393896818063195, vol_level: "normal", forecast_percentile: 55.30272247054043, expected_move_pct: 0.06682002358008582,
    regime_display: "S1 · Elevated-vol strong uptrend, in drawdown", regime_probability: 0.8603725189752275, evidence_grade: "mixed",
    evidence_label: "Mixed evidence", tier: "full", currency: "GBp",
  }),
  { ...pendingRow("ZZZZQX"), status: "failed", error: "No data for this ticker: Yahoo Finance returned no daily price data for 'ZZZZQX' between 2016-01-01 and 2026-09-29." },
];

test("basic rows read as simple estimates; short rows keep their numbers; failed rows are unchanged", () => {
  const [arm, crcl, vod, failed] = TIER_ROWS;
  assert.ok(arm && crcl && vod && failed);
  assert.equal(isEstimateRow(crcl), true);
  assert.equal(isEstimateRow(arm), false);
  assert.equal(volLabel(crcl), "Simple estimate (EWMA)");
  assert.equal(volLabel(vod), "Forecast volatility");
  assert.equal(volSubText(crcl), "simple estimate (EWMA), not a tested forecast; no range");
  assert.equal(volSubText(arm), `range 57.5 to 101.6${NNBSP}%`);
  assert.equal(volSubText(row("X", { lower: null })), "n/a");
  assert.deepEqual(regimeCell(crcl), { text: "Not available", sub: "not part of a basic analysis" });
  assert.deepEqual(regimeCell(vod), { text: "S1 · Elevated-vol strong uptrend, in drawdown", sub: `86${NNBSP}% model probability` });
  assert.deepEqual(regimeCell(row("X", { tier: "short", regime_display: null, regime_probability: null })), {
    text: "Not available",
    sub: "not included: the history is too short for the regime model",
  });
  assert.deepEqual(regimeCell(failed), { text: "n/a", sub: "n/a" });
  assert.equal(evidenceLabel(crcl.evidence_grade, crcl.evidence_label), "Not available");
  assert.equal(evidenceSubText(crcl), "no model to test in a basic analysis");
  assert.equal(evidenceSubText(arm), null);
  assert.deepEqual(fmtLastClose(vod), { price: "123.90p", unit: "GBp" });
  assert.deepEqual(fmtLastClose(failed), { price: "n/a", unit: null });

  // One note names the shorter analyses (failed rows are not mentioned; a full-only batch has none).
  assert.equal(
    tierNote(TIER_ROWS),
    "ARM is a short-history analysis: less reliable, because the model was tested on fewer points. CRCL is a basic analysis: no machine-learning model, so its numbers are simple estimates (EWMA) with no range, regime or evidence.",
  );
  assert.equal(tierNote([vod, failed]), null);
  assert.match(tierNote([crcl, { ...crcl, ticker: "NEWCO" }]) ?? "", /^CRCL and NEWCO are basic analyses: .* their numbers are simple estimates/);
});

test("sorting a mixed-tier comparison puts rows without a value last, in both directions", () => {
  const order = (key: Parameters<typeof nextHeaderSort>[1], dir: "asc" | "desc") => sortRows(TIER_ROWS, { key, dir }).map((r) => r.ticker).join(" ");
  // The basic row's EWMA estimate is a number, so it sorts with the forecasts (its label says what it is).
  assert.equal(order("forecast_vol", "desc"), "CRCL ARM VOD.L ZZZZQX");
  assert.equal(order("forecast_vol", "asc"), "VOD.L ARM CRCL ZZZZQX");
  // No regime and "not available" evidence (basic) sort with the missing values, after the others.
  assert.equal(order("regime_probability", "desc"), "ARM VOD.L CRCL ZZZZQX");
  assert.equal(order("regime_probability", "asc"), "VOD.L ARM CRCL ZZZZQX");
  assert.equal(order("evidence_grade", "desc"), "VOD.L ARM CRCL ZZZZQX");
  assert.equal(order("evidence_grade", "asc"), "ARM VOD.L CRCL ZZZZQX");
  assert.equal(order("forecast_percentile", "desc"), "VOD.L ARM CRCL ZZZZQX");
  assert.equal(order("expected_move_pct", "asc"), "VOD.L ARM CRCL ZZZZQX");
  assert.equal(order("ticker", "asc"), "ARM CRCL VOD.L ZZZZQX");
});

test("the forecast-volatility sort and column name the simple estimates of basic rows", () => {
  const forecast = SORT_OPTIONS.find((o) => o.key === "forecast_vol")!;
  const move = SORT_OPTIONS.find((o) => o.key === "expected_move_pct")!;
  assert.equal(sortOptionLabel(forecast), "Forecast volatility");
  assert.equal(sortOptionLabel(forecast, false), "Forecast volatility");
  assert.equal(sortOptionLabel(forecast, true), FORECAST_VOL_MIXED_LABEL);
  assert.equal(FORECAST_VOL_MIXED_LABEL, "Forecast volatility (simple estimate for basic rows)");
  assert.equal(FORECAST_VOL_ESTIMATE_SUB, "simple estimate (EWMA) for basic rows");
  assert.equal(sortOptionLabel(move, true), move.label, "only the volatility option changes");
  // A basic row counts once it is analysed; pending or failed rows do not.
  assert.equal(hasEstimateRows([row("SPY"), row("CRCL", { tier: "basic" })]), true);
  assert.equal(hasEstimateRows([row("SPY"), row("ARM", { tier: "short" })]), false);
  assert.equal(hasEstimateRows([row("CRCL", { tier: "basic", status: "failed" })]), false);
  assert.equal(hasEstimateRows([]), false);
});
