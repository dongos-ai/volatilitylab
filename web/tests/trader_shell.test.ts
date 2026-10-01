// Shell helpers of the trader usability upgrade: the Simple / Detailed preference, the quick-start
// presets, plain progress steps, watchlist helpers and the compare route.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_VIEW_MODE,
  VIEW_MODE_OPTIONS,
  VIEW_MODE_STORAGE_KEY,
  isViewMode,
  loadViewMode,
  parseViewMode,
  saveViewMode,
} from "../src/lib/viewMode.ts";
import {
  DEFAULT_PRESET_HORIZON,
  EXAMPLE_TICKERS,
  HORIZON_PRESETS,
  horizonFromPreset,
  presetForHorizon,
  presetLabel,
} from "../src/lib/presets.ts";
import {
  PROGRESS_STEPS,
  SYNTHETIC_PRICES_LABEL,
  progressDetail,
  progressStep,
  stepForFraction,
  stepForMessage,
  stepLabels,
} from "../src/lib/progressSteps.ts";
import {
  EVIDENCE_LABELS,
  MAX_WATCHLIST,
  VOL_LEVEL_LABELS,
  batchCounts,
  isBatchTerminal,
  mergeTickers,
  parseTickerList,
  sortWatchlistRows,
} from "../src/lib/watchlist.ts";
import { RUN_VIEWS, VIEWS, buildHash, isRunView, parseHash } from "../src/lib/routes.ts";
import type { WatchlistRow } from "../src/api/types.ts";

// ---------------------------------------------------------------------------------------
// Simple / Detailed preference
// ---------------------------------------------------------------------------------------
function withFakeStorage<T>(initial: Record<string, string>, fn: (store: Map<string, string>) => T, broken = false): T {
  const store = new Map(Object.entries(initial));
  const localStorage = {
    getItem: (k: string) => {
      if (broken) throw new Error("SecurityError");
      return store.has(k) ? (store.get(k) as string) : null;
    },
    setItem: (k: string, v: string) => {
      if (broken) throw new Error("QuotaExceededError");
      store.set(k, v);
    },
    removeItem: (k: string) => void store.delete(k),
  };
  const g = globalThis as unknown as { window?: unknown };
  const previous = g.window;
  g.window = { localStorage };
  try {
    return fn(store);
  } finally {
    g.window = previous;
  }
}

test("first-time visitors get Simple mode; only valid stored values are used", () => {
  assert.equal(DEFAULT_VIEW_MODE, "simple");
  assert.equal(parseViewMode(undefined), "simple");
  assert.equal(parseViewMode(null), "simple");
  assert.equal(parseViewMode("detailed"), "detailed");
  assert.equal(parseViewMode("simple"), "simple");
  assert.equal(parseViewMode("DETAILED"), "simple");
  assert.equal(parseViewMode({ mode: "detailed" }), "simple");
  assert.equal(isViewMode("detailed"), true);
  assert.equal(isViewMode("expert"), false);
  assert.deepEqual(
    VIEW_MODE_OPTIONS.map((o) => o.label),
    ["Simple", "Detailed"],
  );
});

test("the preference round-trips through localStorage and never throws", () => {
  withFakeStorage({}, (store) => {
    assert.equal(loadViewMode(), "simple"); // nothing stored yet
    saveViewMode("detailed");
    assert.equal(store.get(VIEW_MODE_STORAGE_KEY), JSON.stringify("detailed"));
    assert.equal(loadViewMode(), "detailed");
    saveViewMode("simple");
    assert.equal(loadViewMode(), "simple");
  });
  withFakeStorage({ [VIEW_MODE_STORAGE_KEY]: "{not json" }, () => assert.equal(loadViewMode(), "simple"));
  withFakeStorage({ [VIEW_MODE_STORAGE_KEY]: JSON.stringify("detailed") }, () => assert.equal(loadViewMode(), "detailed"));
  // Blocked storage (private mode, policies): default mode, and saving is a silent no-op.
  withFakeStorage(
    {},
    () => {
      assert.equal(loadViewMode(), "simple");
      assert.doesNotThrow(() => saveViewMode("detailed"));
    },
    true,
  );
});

// ---------------------------------------------------------------------------------------
// Quick-start presets
// ---------------------------------------------------------------------------------------
test("presets map to the form's horizons 5 and 20 and nothing else", () => {
  assert.deepEqual(
    HORIZON_PRESETS.map((p) => [p.horizon, p.label]),
    [
      [5, "Next 5 trading days"],
      [20, "Next 20 trading days (about a month)"],
    ],
  );
  assert.equal(horizonFromPreset(5), 5);
  assert.equal(horizonFromPreset("20"), 20);
  assert.equal(horizonFromPreset(" 5 "), 5);
  assert.equal(horizonFromPreset(10), null);
  assert.equal(horizonFromPreset(""), null);
  assert.equal(horizonFromPreset("abc"), null);
  assert.equal(horizonFromPreset(null), null);
  assert.equal(presetForHorizon(5)?.label, "Next 5 trading days");
  assert.equal(presetForHorizon(63), null);
  assert.equal(presetLabel(20), "Next 20 trading days (about a month)");
  assert.equal(presetLabel(20, true), "20 trading days");
  assert.equal(presetLabel(63), "Next 63 trading days");
  assert.equal(DEFAULT_PRESET_HORIZON, 20);
  assert.deepEqual([...EXAMPLE_TICKERS], ["SPY", "QQQ", "AAPL", "NVDA", "MSFT", "TSLA"]);
});

// ---------------------------------------------------------------------------------------
// Plain progress steps
// ---------------------------------------------------------------------------------------
test("pipeline progress messages map to plain steps", () => {
  const cases: [string, string][] = [
    ["Running research for SPY (market data)…", "Downloading prices"],
    ["Downloading fresh data and running research for SPY (market data)…", "Downloading prices"],
    ["Loading SPY (market data)", "Downloading prices"],
    ["Building causal features and forward targets", "Building features"],
    ["Walk-forward forecasts, 20-session horizon", "Training forecasts"],
    ["h=20: tuning fit 3/40", "Training forecasts"],
    ["h=20: walk-forward fit 12/48", "Training forecasts"],
    ["h=5: walk-forward complete", "Training forecasts"],
    ["Fitting causal walk-forward regime model", "Finding market regimes"],
    ["Block permutation importance on the final holdout", "Measuring what the model relies on"],
    ["Simulating volatility-targeting backtests", "Simulating the backtest"],
    ["Writing experiment manifest", "Saving results"],
    ["Research run complete", "Saving results"],
    ["Saving artifacts and recording the run", "Saving results"],
  ];
  for (const [message, label] of cases) {
    assert.equal(progressStep({ message, progress: 0.5, status: "running", mode: "market" }).label, label, message);
  }
  assert.equal(stepForMessage(""), null);
  assert.equal(stepForMessage("Something new"), null);
});

test("synthetic runs generate prices instead of downloading them", () => {
  const step = progressStep({ message: "Loading SPY (synthetic demo data)", progress: 0.01, status: "running", mode: "synthetic" });
  assert.equal(step.label, SYNTHETIC_PRICES_LABEL);
  assert.equal(stepLabels("synthetic")[0], SYNTHETIC_PRICES_LABEL);
  assert.equal(stepLabels("market")[0], "Downloading prices");
  assert.equal(stepLabels().length, 7);
});

test("unknown messages fall back to the progress fraction (pipeline stage shares)", () => {
  assert.equal(PROGRESS_STEPS[stepForFraction(0)]?.id, "prices");
  assert.equal(PROGRESS_STEPS[stepForFraction(0.07)]?.id, "features");
  assert.equal(PROGRESS_STEPS[stepForFraction(0.3)]?.id, "forecasts");
  assert.equal(PROGRESS_STEPS[stepForFraction(0.7)]?.id, "regimes");
  assert.equal(PROGRESS_STEPS[stepForFraction(0.8)]?.id, "importance");
  assert.equal(PROGRESS_STEPS[stepForFraction(0.9)]?.id, "backtest");
  assert.equal(PROGRESS_STEPS[stepForFraction(0.97)]?.id, "saving");
  assert.equal(PROGRESS_STEPS[stepForFraction(1)]?.id, "saving");
  assert.equal(PROGRESS_STEPS[stepForFraction(Number.NaN)]?.id, "prices");
  const s = progressStep({ message: "Research run failed", progress: 0.42, status: "failed" });
  assert.equal(s.id, "forecasts");
  assert.equal(s.phase, "failed");
});

test("percentage, phase and plain detail", () => {
  const s = progressStep({ message: "h=20: walk-forward fit 12/48", progress: 0.3456, status: "running" });
  assert.equal(s.pct, 35);
  assert.equal(s.phase, "working");
  assert.equal(s.detail, "20-trading-day forecast: model fit 12 of 48");
  assert.equal(progressDetail("h=5: tuning fit 3/40"), "5-trading-day forecast: tuning, fit 3 of 40");
  assert.equal(progressDetail("h=20: walk-forward complete"), "20-trading-day forecast: done");
  assert.equal(progressDetail("Building causal features and forward targets"), null);
  assert.equal(progressStep({ message: "", progress: 0, status: "queued" }).phase, "waiting");
  const done = progressStep({ message: "Research complete: r1", progress: 0.99, status: "succeeded" });
  assert.equal(done.pct, 100);
  assert.equal(done.phase, "done");
  assert.equal(progressStep({ message: null, progress: 2, status: "running" }).pct, 100); // clamped
});

// ---------------------------------------------------------------------------------------
// Watchlist helpers
// ---------------------------------------------------------------------------------------
test("pasted ticker lists are split, upper-cased and de-duplicated, never substituted", () => {
  assert.deepEqual(parseTickerList("spy, qqq aapl;NVDA\n msft,,SPY"), ["SPY", "QQQ", "AAPL", "NVDA", "MSFT"]);
  assert.deepEqual(parseTickerList("   "), []);
  assert.deepEqual(parseTickerList("brk-b BRK.B"), ["BRK-B", "BRK.B"]);
  const merged = mergeTickers(["SPY", "QQQ"], ["qqq", "aapl", "", "nvda"], 3);
  assert.deepEqual(merged, { tickers: ["SPY", "QQQ", "AAPL"], dropped: ["NVDA"] });
  assert.equal(MAX_WATCHLIST, 10);
  assert.equal(mergeTickers([], parseTickerList("A B C D E F G H I J K L")).tickers.length, 10);
});

const row = (ticker: string, patch: Partial<WatchlistRow> = {}): WatchlistRow => ({
  ticker,
  status: "done",
  run_id: `run-${ticker}`,
  error: null,
  is_synthetic: false,
  last_session: "2026-09-29",
  last_close: 100,
  trailing_vol_20: 0.2,
  forecast_vol: 0.2,
  lower: 0.15,
  upper: 0.25,
  vol_level: "normal",
  forecast_percentile: 50,
  expected_move_pct: 0.056,
  regime_display: "S1 · Calm",
  regime_probability: 0.8,
  evidence_grade: "mixed",
  evidence_label: "Mixed evidence",
  ...patch,
});

test("watchlist rows sort by value; missing values always last; ties keep batch order", () => {
  const rows = [
    row("AAA", { forecast_vol: 0.3, vol_level: "high", evidence_grade: "weak" }),
    row("BBB", { forecast_vol: null, vol_level: null, status: "failed", error: "No data for this ticker", evidence_grade: null }),
    row("CCC", { forecast_vol: 0.1, vol_level: "low", evidence_grade: "stronger" }),
    row("DDD", { forecast_vol: 0.2, vol_level: "elevated", evidence_grade: "unavailable" }),
    row("EEE", { forecast_vol: 0.2, vol_level: "normal", evidence_grade: "mixed" }),
  ];
  const ids = (list: WatchlistRow[]) => list.map((r) => r.ticker);
  assert.deepEqual(ids(sortWatchlistRows(rows, "forecast_vol", "desc")), ["AAA", "DDD", "EEE", "CCC", "BBB"]);
  assert.deepEqual(ids(sortWatchlistRows(rows, "forecast_vol", "asc")), ["CCC", "DDD", "EEE", "AAA", "BBB"]);
  assert.deepEqual(ids(sortWatchlistRows(rows, "vol_level", "asc")), ["CCC", "EEE", "DDD", "AAA", "BBB"]);
  // "Not available" evidence sorts with the missing values.
  assert.deepEqual(ids(sortWatchlistRows(rows, "evidence_grade", "desc")), ["CCC", "EEE", "AAA", "BBB", "DDD"]);
  assert.deepEqual(ids(sortWatchlistRows(rows, "ticker", "desc")), ["EEE", "DDD", "CCC", "BBB", "AAA"]);
  assert.deepEqual(ids(rows), ["AAA", "BBB", "CCC", "DDD", "EEE"]); // input not mutated
});

test("plain labels, batch status and counts", () => {
  assert.equal(VOL_LEVEL_LABELS.low, "Lower than usual");
  assert.equal(VOL_LEVEL_LABELS.normal, "About normal");
  assert.equal(VOL_LEVEL_LABELS.elevated, "Higher than usual");
  assert.equal(VOL_LEVEL_LABELS.high, "Much higher than usual");
  assert.equal(EVIDENCE_LABELS.unavailable, "Not available");
  assert.equal(isBatchTerminal({ status: "done" }), true);
  assert.equal(isBatchTerminal({ status: "failed" }), true);
  assert.equal(isBatchTerminal({ status: "running" }), false);
  assert.equal(isBatchTerminal(null), false);
  const counts = batchCounts({ rows: [row("A"), row("B", { status: "failed" }), row("C", { status: "pending" }), row("D", { status: "running" })] });
  assert.deepEqual(counts, { pending: 1, running: 1, done: 1, failed: 1 });
});

// ---------------------------------------------------------------------------------------
// Compare route
// ---------------------------------------------------------------------------------------
test("the compare route parses, comes last in the nav and needs no run", () => {
  assert.deepEqual(parseHash("#/compare"), { id: "compare", params: {}, canonical: true });
  assert.equal(parseHash("#/Compare/").id, "compare");
  assert.equal(buildHash("compare"), "#/compare");
  assert.equal(VIEWS[VIEWS.length - 1]?.id, "compare");
  assert.equal(isRunView("compare"), false);
  assert.equal(isRunView("overview"), true);
  assert.deepEqual([...RUN_VIEWS], ["overview", "forecasts", "regimes", "importance", "backtest", "notes"]);
});
