// @ts-nocheck -- node:test types are not part of the app's tsconfig (no @types/node); this file is
// never bundled. Run from web/:  node --test src/views/common/summaryText.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  baselineName,
  boldTitles,
  lowerFirst,
  countWords,
  evidenceStyle,
  factValue,
  firstParagraph,
  formatByColumn,
  lossChangeWords,
  plainGroup,
  rankedRows,
  verdictWords,
  weakPeriodSentence,
} from "./summaryText.ts";

const NNBSP = " ";

test("firstParagraph keeps the text up to the first blank line", () => {
  const md = "Partly — on the holdout the ML model was clearly better than the historical-volatility baseline.\n\n**h = 5 sessions**\n- Holdout ...";
  assert.equal(firstParagraph(md), "Partly — on the holdout the ML model was clearly better than the historical-volatility baseline.");
  assert.equal(firstParagraph("  one line  "), "one line");
  assert.equal(firstParagraph(null), "");
  assert.equal(firstParagraph("a\n  \nb"), "a");
});

test("boldTitles lists the bold lead-ins of a Markdown answer, words unchanged", () => {
  const md = [
    "- **Single-stock selection bias.** All results concern one series.",
    "- **Overlapping targets.** Consecutive targets share h - 1 returns.",
    "- **Backtest versus live trading.** Simulated.",
  ].join("\n");
  assert.deepEqual(boldTitles(md), ["Single-stock selection bias", "Overlapping targets", "Backtest versus live trading"]);
  assert.deepEqual(boldTitles("no bold here"), []);
  assert.deepEqual(boldTitles(null), []);
  assert.equal(lowerFirst("Single-stock selection bias"), "single-stock selection bias");
  assert.equal(lowerFirst("EWMA baseline"), "EWMA baseline");
  assert.equal(lowerFirst(""), "");
});

test("lossChangeWords follows the backend's sign convention (positive = model loss lower)", () => {
  assert.equal(lossChangeWords(26.1234), `26.1${NNBSP}% lower`);
  assert.equal(lossChangeWords(-4.25), `4.3${NNBSP}% higher`);
  assert.equal(lossChangeWords(0), "equal");
  assert.equal(lossChangeWords(null), "not comparable");
  assert.equal(lossChangeWords(Number.NaN), "not comparable");
});

test("verdictWords never upgrades a verdict", () => {
  assert.equal(verdictWords("better"), "clearly better");
  assert.equal(verdictWords("Worse"), "clearly worse");
  assert.equal(verdictWords("no clear difference"), "no clear difference");
  assert.equal(verdictWords(""), "no clear difference");
  assert.equal(verdictWords("something new"), "no clear difference");
});

test("baselineName and plainGroup", () => {
  assert.equal(baselineName({ baseline: "hist", baseline_label: "historical-volatility" }), "historical-volatility");
  assert.equal(baselineName({ baseline: "ewma", baseline_label: "EWMA" }), "EWMA");
  assert.equal(baselineName({ baseline: "har", baseline_label: "HAR" }), "HAR");
  assert.equal(plainGroup("volatility"), "recent volatility");
  assert.equal(plainGroup("Drawdown"), "distance below recent highs (drawdown)");
  assert.equal(plainGroup("brand_new"), "brand_new");
  assert.equal(plainGroup(null), "unnamed");
});

test("countWords and weakPeriodSentence", () => {
  assert.equal(countWords(1, "warning", "warnings"), "1 warning");
  assert.equal(countWords(3, "warning", "warnings"), "3 warnings");
  assert.equal(weakPeriodSentence([]), null);
  assert.match(weakPeriodSentence(["2020 (dev, ...)"]), /^In one calendar year or test fold, the model's forecast error score was worse/);
  assert.match(weakPeriodSentence(["a", "b", "c"]), /^In 3 calendar years or test folds,/);
});

test("evidenceStyle gives every grade an icon (never colour alone)", () => {
  assert.deepEqual(evidenceStyle("stronger"), { icon: "check", tone: "positive" });
  assert.deepEqual(evidenceStyle("mixed"), { icon: "flat", tone: "neutral" });
  // Weak evidence (the model did worse) reads as a cross everywhere, never as partial strength.
  assert.deepEqual(evidenceStyle("weak"), { icon: "cross", tone: "negative" });
  assert.deepEqual(evidenceStyle("unavailable"), { icon: "info", tone: "muted" });
});

test("factValue finds a fact by label", () => {
  const facts = [
    { label: "Run id", value: "20260930T193218Z-SPY-h5-SYN-dc8892c8" },
    { label: "Reproduce", value: "python scripts/run_research.py --config <exported config JSON>" },
    { label: "Empty", value: "  " },
  ];
  assert.equal(factValue(facts, "reproduce"), "python scripts/run_research.py --config <exported config JSON>");
  assert.equal(factValue(facts, "Empty"), null);
  assert.equal(factValue(facts, "missing"), null);
});

test("rankedRows orders by rank and keeps the API's values unchanged", () => {
  const table = {
    id: "groups",
    columns: [
      { key: "group", label: "Group", kind: "text" },
      { key: "rel_increase_pct", label: "Relative increase", kind: "percent_value", digits: 2 },
      { key: "rank", label: "Rank", kind: "int" },
    ],
    rows: [
      { group: "momentum", rel_increase_pct: -2.3866658532591862, rank: 7 },
      { group: "volatility", rel_increase_pct: 45.507766105520176, rank: 1 },
      { group: "drawdown", rel_increase_pct: 11.618369768513972, rank: 2 },
      { group: "broken", rel_increase_pct: null, rank: 3 },
    ],
  };
  const ranked = rankedRows(table, "group", "rel_increase_pct");
  assert.deepEqual(ranked.map((r) => r.name), ["volatility", "drawdown", "momentum"]);
  assert.equal(ranked[0].value, 45.507766105520176);
  assert.equal(formatByColumn(table, "rel_increase_pct", ranked[0].value, { kind: "percent_value", digits: 2 }), `45.51${NNBSP}%`);
  assert.equal(formatByColumn(null, "x", 1.5, { kind: "percent_value", digits: 1 }), `1.5${NNBSP}%`);
  assert.deepEqual(rankedRows(null, "group", "rel_increase_pct"), []);
});
