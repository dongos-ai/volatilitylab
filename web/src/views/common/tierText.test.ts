// @ts-nocheck -- node:test types are not part of the app's tsconfig (no @types/node); this file is
// never bundled. Run from web/:  node --test src/views/common/tierText.test.ts
//
// The analysis tier inside the views: the server's tier caveat is recognised wherever it appears
// (it must never be shown as a development / holdout flip), a "not available in this analysis"
// answer is told apart from a real failure, a basic run is never described as a forecast, and the
// downloads name what a tier does not include. Texts are the backend's (src/reporting/summary.py,
// src/api/views.py, src/reporting/manifest.py) as served by a real synthetic run.
import { test } from "node:test";
import assert from "node:assert/strict";
import { isNoModelLabel, isTierCaveat, missingExports, notAvailableMessage, runKindText, splitTierCaveats } from "./tierText.ts";
import { plainLimitations, shortLimitations } from "./summaryText.ts";
import { findTradingInstructions } from "../overview/glance/glanceModel.ts";

const clean = (text) => assert.deepEqual(findTradingInstructions(text), [], text);

const SHORT_CAVEAT =
  "Short-history analysis: SPY has 1,131 usable daily sessions since 2022-06-01 (about 4.5 years); a full analysis needs about 1,300. The model was tested with smaller windows and no hyper-parameter tuning, so there are fewer test points and these results are less reliable.";
const FLIP =
  "The direction of the comparison differs between the development period and the holdout: against the EWMA baseline the ML model's QLIKE was 86.1% higher on the development period (p = 0.222) but 22.2% lower on the holdout (p = 0.100). Neither period alone shows a stable advantage.";
const REGIME_WARNING =
  "State identities may not be comparable across some refits: at 4 of 11 fits a state's mean moved more than 1.50 training standard deviations.";

test("the server's tier caveat is recognised; other caveats are not", () => {
  assert.equal(isTierCaveat(SHORT_CAVEAT), true);
  assert.equal(isTierCaveat("Basic analysis: with only 283 sessions no model could be tested, so these are simple estimates."), true);
  assert.equal(isTierCaveat("  short-history analysis: lower case still counts"), true);
  assert.equal(isTierCaveat("Less reliable: fewer test points"), true);
  assert.equal(isTierCaveat(FLIP), false);
  assert.equal(isTierCaveat(REGIME_WARNING), false);
  assert.equal(isTierCaveat(""), false);
  assert.equal(isTierCaveat(null), false);
});

test("splitTierCaveats keeps every item, in order", () => {
  const items = [SHORT_CAVEAT, REGIME_WARNING, FLIP];
  const { tier, rest } = splitTierCaveats(items);
  assert.deepEqual(tier, [SHORT_CAVEAT]);
  assert.deepEqual(rest, [REGIME_WARNING, FLIP]);
  assert.equal(tier.length + rest.length, items.length);
  assert.deepEqual(splitTierCaveats([]), { tier: [], rest: [] });
});

test("a 404 of kind info is 'not available in this analysis'; real failures are not", () => {
  const body = {
    status: 404,
    error: {
      kind: "info",
      title: "Not available in this analysis",
      text: "Model forecasts and their test results are not available in a basic analysis: a model can only be tested honestly with about 558 sessions.",
      extra: ["NEWCO has 283 usable daily sessions since 2025-09-01 (about 1.1 years)."],
      details: null,
    },
  };
  const msg = notAvailableMessage({ status: 404, body });
  assert.equal(msg.kind, "info");
  assert.equal(msg.title, "Not available in this analysis");
  assert.match(msg.text, /not available in a basic analysis/);
  assert.deepEqual(msg.extra, ["NEWCO has 283 usable daily sessions since 2025-09-01 (about 1.1 years)."]);
  // A title-less answer still gets the plain title.
  assert.equal(notAvailableMessage({ status: 404, body: { error: { kind: "info", text: "Reason." } } }).title, "Not available in this analysis");
  // Unknown run (404 error), a server error, a network error and junk are failures, not tier answers.
  assert.equal(notAvailableMessage({ status: 404, body: { error: { kind: "error", text: "Unknown run" } } }), null);
  assert.equal(notAvailableMessage({ status: 500, body: { error: { kind: "info", text: "x" } } }), null);
  assert.equal(notAvailableMessage({ status: 0, body: null }), null);
  assert.equal(notAvailableMessage(new Error("boom")), null);
  assert.equal(notAvailableMessage(null), null);
  assert.equal(notAvailableMessage({ status: 404, body: { error: { kind: "info", text: "  " } } }), null);
});

test("a basic run is described by its simple estimates, never as a forecast", () => {
  const h = "next 20 trading days (about a month)";
  const basic = runKindText("basic", h, "No model (basic analysis)");
  assert.match(basic, /^computed simple volatility estimates \(EWMA and historical volatility\) for the next 20 trading days/);
  assert.match(basic, /No model was tested: this is a basic analysis$/);
  assert.doesNotMatch(basic, /forecast/i);
  // The model label alone also says "no model" (older headers without a tier).
  assert.equal(runKindText("full", h, "No model (basic analysis)"), basic);
  assert.equal(runKindText("full", h, "Gradient boosting (QLIKE / gamma loss)"), "forecast volatility for the next 20 trading days (about a month) with Gradient boosting (QLIKE / gamma loss)");
  assert.match(runKindText("short", h, "Gradient boosting (QLIKE / gamma loss)"), /as a short-history analysis \(smaller windows, no tuning\)$/);
  assert.equal(isNoModelLabel("No model (basic analysis)"), true);
  assert.equal(isNoModelLabel("Gradient boosting (QLIKE / gamma loss)"), false);
  assert.equal(isNoModelLabel(null), false);
  for (const t of ["full", "short", "basic"]) clean(runKindText(t, h, "Gradient boosting"));
});

const FULL_EXPORTS = ["predictions_h20", "latest_forecast", "metrics", "per_fold", "per_year", "backtest_trades", "backtest_equity", "backtest_metrics", "config", "manifest", "report"];
const BASIC_EXPORTS = ["basic_analysis", "basic_summary", "price_summary", "config", "manifest", "report"];
const BASIC_WHY =
  "basic analysis: No machine-learning model could be tested honestly with 283 sessions of NEWCO; a tested model needs about 558 (about 2.2 years)";

test("the downloads name what a tier does not include, with the manifest's reason", () => {
  assert.deepEqual(missingExports("full", FULL_EXPORTS, null), []);
  assert.deepEqual(missingExports("short", FULL_EXPORTS, {}), []);
  // Basic: no forecast and no backtest files, each with the manifest's reason (sentence case, full stop).
  const notIncluded = { forecasts: BASIC_WHY, forecast_intervals: BASIC_WHY, out_of_sample_evaluation: BASIC_WHY, regimes: BASIC_WHY, importance: BASIC_WHY, backtest: BASIC_WHY };
  const basic = missingExports("basic", BASIC_EXPORTS, notIncluded);
  assert.deepEqual(basic.map((m) => m.group), ["forecasts", "backtest"]);
  assert.equal(basic[0].label, "Forecast and evaluation files");
  assert.equal(basic[0].reason, `B${BASIC_WHY.slice(1)}.`);
  assert.equal(basic[1].label, "Backtest files");
  // Without the manifest the reason is built in and still says why.
  const fallback = missingExports("basic", BASIC_EXPORTS, null);
  assert.match(fallback[0].reason, /basic analysis has no model/);
  assert.match(fallback[1].reason, /needs forecasts from a tested model/);
  // Short run whose backtest could not run: only the backtest files are missing.
  const shortNoBacktest = FULL_EXPORTS.filter((n) => !n.startsWith("backtest_"));
  const short = missingExports("short", shortNoBacktest, { backtest: "Backtest not available: too few out-of-sample forecasts." });
  assert.deepEqual(short.map((m) => [m.group, m.reason]), [["backtest", "Backtest not available: too few out-of-sample forecasts."]]);
  for (const m of [...basic, ...fallback, ...short]) clean(`${m.label}: ${m.reason}`);
});

test("plain limitations lead with the tier's own limitation after synthetic data", () => {
  const basicTitles = ["No tested model", "Short history", "Typical move is one standard deviation", "Single security", "End-of-day data", "Synthetic data"];
  assert.deepEqual(plainLimitations(basicTitles), [
    "the prices are simulated (not a real market)",
    "no model could be tested with this little history",
    "the price history is short, so there are fewer data points",
  ]);
  const shortTitles = ["Short history (less reliable: fewer test points)", "Single-stock selection bias", "Overlapping targets", "Free historical data are not point-in-time"];
  assert.deepEqual(plainLimitations(shortTitles), [
    "the price history is short, so there are fewer data points",
    "this looks at one stock only",
    "free price data can be revised later",
  ]);
  assert.match(shortLimitations(basicTitles), /^6 limitations, for example: /);
  for (const t of [...plainLimitations(basicTitles, 20), ...plainLimitations(shortTitles, 20), shortLimitations(basicTitles)]) clean(t);
});
