// Readability and honesty fixes of the trader review (pure helpers): whole ISO dates, plain run
// labels and provider names, short failure reasons in Compare, plain warning-group lines, the
// short direction-neutral flip note, plain limitations and leading input, one evidence-grade
// mapping everywhere, and help texts that match the grading rule. Every new fixed or generated
// string is also run through the trading-language guard.
import { test } from "node:test";
import assert from "node:assert/strict";
import type { ComparisonVerdict } from "../src/api/types.ts";
import { splitIsoDates } from "../src/lib/isoDates.ts";
import { parseRunId, providerIsMapped, providerName, runLabel } from "../src/lib/runLabel.ts";
import { COPY, GRADE_STYLE, findTradingInstructions, plainWarningLine, testResultsLabel, warningDigest } from "../src/views/overview/glance/glanceModel.ts";
import { evidenceStyle, plainLeadingInput, plainLimitations, shortLimitations } from "../src/views/common/summaryText.ts";
import { FLIP_SHORT, FLIP_TITLE, holdoutNotes, splitHoldoutNotes } from "../src/views/forecasts/holdoutNotes.ts";
import { COLUMN_HELP, FAILURE_ACTIONS, LOST_TEXT } from "../src/views/compare/compareCopy.ts";
import { splitRowError } from "../src/views/compare/compareModel.ts";

const clean = (text: string): void => assert.deepEqual(findTradingInstructions(text), [], text);

test("ISO dates are split out of running text, the text itself unchanged", () => {
  const text = "On the final test period (2024-09-16 to 2026-09-22, n = 504) the model did worse.";
  const parts = splitIsoDates(text);
  assert.deepEqual(
    parts.filter((p) => p.date).map((p) => p.text),
    ["2024-09-16", "2026-09-22"],
  );
  assert.equal(parts.map((p) => p.text).join(""), text);
  assert.deepEqual(splitIsoDates("no dates here"), [{ text: "no dates here", date: false }]);
  assert.deepEqual(splitIsoDates(""), []);
  assert.deepEqual(splitIsoDates("2026-09-30"), [{ text: "2026-09-30", date: true }]);
});

test("run ids read as plain labels; anything else is shown unchanged", () => {
  assert.equal(runLabel("20260930T200551Z-SPY-h20-SYN-390847de"), "SPY, synthetic demo data, 20 trading days");
  assert.equal(runLabel("20260930T193950Z-SPY-h20-MKT-785dd96b"), "SPY, market data, 20 trading days");
  assert.equal(runLabel("20260930T193218Z-AAPL-h5-MKT-dc8892c8"), "AAPL, market data, 5 trading days");
  // Tickers with a hyphen (Yahoo Finance style) keep it.
  assert.deepEqual(parseRunId("20260930T193218Z-BRK-B-h20-MKT-0a1b2c3d"), { ticker: "BRK-B", horizon: 20, synthetic: false });
  assert.equal(runLabel("some-other-id"), "some-other-id");
  assert.equal(runLabel(null), "");
  assert.equal(parseRunId("20260930T193218Z-SPY-h0-MKT-0a1b"), null);
});

test("the data provider is named as a reader knows it", () => {
  assert.equal(providerName("yfinance"), "Yahoo Finance");
  assert.equal(providerName(" YFinance "), "Yahoo Finance");
  assert.equal(providerName("synthetic"), "synthetic");
  assert.equal(providerName(null), "");
  assert.equal(providerIsMapped("yfinance"), true);
  assert.equal(providerIsMapped("synthetic"), false);
});

test("a failed compare row shows a short reason; the full server text is kept for Details", () => {
  // Real batch (SPY, AAPL, ZZZZQX, TSLA): the row error of ZZZZQX (src/api/jobs.py row_error_text).
  const error =
    "No data for this ticker: Yahoo Finance returned no daily price data for 'ZZZZQX' between 2016-01-01 and 2026-09-30. The symbol may be misspelled, delisted or not covered by the free provider, or the provider may be temporarily unavailable; try again later. Check the symbol. VolatilityLab never substitutes a different ticker.";
  const { head, rest } = splitRowError(error);
  assert.equal(head, "No data for this ticker");
  assert.ok(rest?.startsWith("Yahoo Finance returned no daily price data for 'ZZZZQX'"));
  assert.ok(rest?.endsWith("VolatilityLab never substitutes a different ticker."));
  assert.equal(`${head}: ${rest}`, error, "nothing is lost");
  assert.ok(FAILURE_ACTIONS[head]);
  // No ": " (or a colon far into the text): the whole text is the head.
  assert.deepEqual(splitRowError("Not analysed, the comparison stopped."), { head: "Not analysed, the comparison stopped.", rest: null });
  assert.equal(splitRowError(`${"x".repeat(90)}: y`).rest, null);
  assert.deepEqual(splitRowError(null), { head: "", rest: null });
  for (const text of Object.values(FAILURE_ACTIONS)) clean(text);
});

test("warning groups read as one plain line, naming the negative result the items hold", () => {
  const perf = ["Model performance (h=20): on the development period (…) the ML model's mean QLIKE was 40.1% higher than the historical-volatility baseline (…)."];
  assert.equal(plainWarningLine("Model performance", perf), "Where the model did worse than, or no better than, a simple forecast.");
  const below = ["Interval coverage (h=20, dev): Realised coverage 64.9% in the dev segment is 15.1 percentage points below the nominal 80%. …"];
  const above = ["Interval coverage (h=5, holdout): Realised coverage 93.2% in the holdout segment is 13.2 percentage points above the nominal 80%. …"];
  assert.equal(plainWarningLine("Forecast uncertainty & calibration", below), "Where the forecast range held the actual value less often than intended.");
  assert.match(plainWarningLine("Forecast uncertainty & calibration", above), /more often than intended/);
  assert.match(plainWarningLine("Forecast uncertainty & calibration", [...below, ...above]), /less often, or more often/);
  assert.equal(plainWarningLine("Forecast uncertainty & calibration", ["Latest forecast: something else."]), "Notes on how reliable the forecast range is.");
  assert.equal(plainWarningLine("Regime model", ["Regimes: State identities may not be comparable …"]), "Limits on reading the market states over time.");
  for (const g of ["Data quality", "Backtest", "Other", "Something new"]) clean(plainWarningLine(g, ["x"]));
  const digest = warningDigest([
    { group: "Model performance", items: perf },
    { group: "Backtest", items: [] },
  ]);
  assert.deepEqual(
    digest.map((d) => [d.group, d.count, d.plain]),
    [["Model performance", 1, "Where the model did worse than, or no better than, a simple forecast."]],
  );
});

test("the short flip note is direction-neutral and the same on Overview and Forecasts", () => {
  assert.equal(FLIP_SHORT, COPY.flipShort);
  assert.equal(FLIP_TITLE, COPY.flipTitle);
  assert.match(FLIP_SHORT, /better than a simple forecast in one test period and worse in the other/);
  assert.match(FLIP_SHORT, /neither period alone shows a stable advantage/);
  assert.equal(testResultsLabel(20), "See the test results in Forecasts (next 20 trading days)");
  for (const t of [FLIP_SHORT, FLIP_TITLE, testResultsLabel(5)]) clean(t);
});

const verdict = (baseline: string, label: string, improvement: number, pvalue: number, v: string): ComparisonVerdict => ({
  baseline,
  baseline_label: label,
  improvement_pct: improvement,
  pvalue,
  verdict: v,
  n: 504,
  start: "2024-09-16",
  end: "2026-09-22",
  sentence: "",
});

test("the holdout's extra notes (the flip) are split from its main notes; nothing is lost", () => {
  const FLIP = "The result flipped between the two test periods. Against the EWMA baseline …. Neither period alone shows a stable advantage.";
  const verdicts = [verdict("hist", "historical-volatility", 26.1, 0.01, "better"), verdict("ewma", "EWMA", 5.0, 0.3, "no clear difference")];
  const callout = { kind: "info" as const, title: null, text: "No clear advantage …", extra: [FLIP] };
  const { main, extra } = splitHoldoutNotes(callout, verdicts);
  assert.equal(main.length, 1);
  assert.deepEqual(extra.map((m) => m.text), [FLIP]);
  assert.deepEqual(holdoutNotes(callout, verdicts), [...main, ...extra]);
});

test("limitations and the leading input are named in plain words first", () => {
  const titles = [
    "Single-stock selection bias",
    "Overlapping targets",
    "Free historical data are not point-in-time",
    "Adjusted prices are not execution prices",
    "Backtest versus live trading",
    "Interval approximation",
    "Regime identity drift",
    "Importance is predictive, not causal",
    "Optimistic development results",
  ];
  assert.deepEqual(plainLimitations(titles), ["this looks at one stock only", "free price data can be revised later", "a backtest is not live trading"]);
  assert.equal(
    shortLimitations(titles),
    "9 limitations, for example: this looks at one stock only, free price data can be revised later and a backtest is not live trading. Each is explained in the research notes (full evidence).",
  );
  // A synthetic run's own limitation comes first.
  assert.equal(plainLimitations(["Synthetic data", ...titles], 1)[0], "the prices are simulated (not a real market)");
  assert.equal(shortLimitations(["Something new"]), "1 limitation. Each is explained in the research notes (full evidence).");
  assert.equal(
    plainLeadingInput({ feature: "downside_vol_20", group: "volatility", lookback: 20 }),
    "one of the recent volatility inputs, over the last 20 trading days (“downside_vol_20”)",
  );
  assert.equal(plainLeadingInput({ feature: "bench_ret_1", group: "benchmark", lookback: 1 }), "one of the benchmark index inputs (“bench_ret_1”)");
  for (const t of [...plainLimitations(titles, 20), shortLimitations(titles)]) clean(t);
});

test("one evidence-grade mapping everywhere: weak evidence is a cross, never partial strength", () => {
  for (const grade of ["stronger", "mixed", "weak", "unavailable"] as const) assert.deepEqual(evidenceStyle(grade), GRADE_STYLE[grade]);
  assert.deepEqual(evidenceStyle("weak"), { icon: "cross", tone: "negative" });
});

test("compare help texts match the grading rule and the interval's design", () => {
  // A development / holdout flip downgrades "stronger" to "mixed" (src/reporting/glance.py grade_evidence).
  assert.match(COLUMN_HELP.evidence, /Stronger: clearly better than both, and the earlier test period \(development\) agreed/);
  assert.match(COLUMN_HELP.evidence, /Mixed: not clearly better than both, or the two test periods disagreed/);
  assert.match(COLUMN_HELP.evidence, /no smaller forecast error score \(QLIKE\) than the better simple forecast/);
  // The 80 % range is a design level, not a promise; the Forecasts view shows the realised coverage.
  assert.match(COLUMN_HELP.forecast_vol, /designed to contain the outcome about 8 times in 10/);
  assert.match(LOST_TEXT, /Notes & downloads/);
  for (const t of [COLUMN_HELP.evidence, COLUMN_HELP.forecast_vol, LOST_TEXT]) clean(t);
});
