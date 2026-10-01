// "At a glance" helpers (src/views/overview/glance/glanceModel.ts): the percentile bar, level and
// evidence wording, formatting, the Simple-mode warning digest and the trading-instruction guard.
// The fixture numbers are from real runs of this app (market SPY h=20, market AAPL h=5), recorded
// on 2026-09-30 from GET /api/runs/{id}/glance.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  BANNED_PHRASES,
  COPY,
  GRADE_STYLE,
  LEVEL_BANDS,
  barPosition,
  findTradingInstructions,
  firstSentence,
  fixedCopy,
  fmtAccount,
  fmtPlusMinusPct,
  fmtPlusMinusPrice,
  fmtPrice,
  fmtShares,
  fmtVolYear,
  fmtWeight,
  glanceSubtitle,
  glanceTier,
  glanceTierNote,
  gradeStyle,
  isSimpleEstimate,
  levelForPercentile,
  moveCaveatShort,
  outlookCardLabel,
  outlookMarkerLabel,
  plainWarningLine,
  priceUnitNote,
  percentileWords,
  warningDigest,
  warningTotal,
} from "../src/views/overview/glance/glanceModel.ts";
import { calculate, defaultInputs, parseInputs, ruleWeight } from "../src/views/overview/glance/sizing.ts";
import { hasLandscapeForecast, notAvailableMessage } from "../src/views/overview/landscape.ts";
import { EVIDENCE_LABELS, VOL_LEVEL_LABELS } from "../src/lib/watchlist.ts";
import { NA, UNIT_SPACE } from "../src/lib/format.ts";
import type { GlanceSizing, WarningGroup } from "../src/api/types.ts";

const pct = (s: string): string => s.replace(/ %/g, `${UNIT_SPACE}%`);

test("level bands follow the brief's thresholds exactly (<25, 25-75, 75-90, >=90)", () => {
  const cases: [number, string][] = [
    [0, "low"],
    [24.999, "low"],
    [25, "normal"],
    [74.999, "normal"],
    [75, "elevated"],
    [89.999, "elevated"],
    [90, "high"],
    [100, "high"],
  ];
  for (const [p, level] of cases) assert.equal(levelForPercentile(p)?.level, level, String(p));
  for (const missing of [null, undefined, Number.NaN]) assert.equal(levelForPercentile(missing), null);
  // Same plain words as the watchlist table and the backend.
  for (const band of LEVEL_BANDS) assert.equal(band.label, VOL_LEVEL_LABELS[band.level]);
  // The bands tile 0..100 without gaps.
  assert.equal(LEVEL_BANDS[0]?.from, 0);
  assert.equal(LEVEL_BANDS[LEVEL_BANDS.length - 1]?.to, 100);
  for (let i = 1; i < LEVEL_BANDS.length; i += 1) assert.equal(LEVEL_BANDS[i]?.from, LEVEL_BANDS[i - 1]?.to);
});

test("percentiles are placed on the bar (clamped) and rounded down in words", () => {
  assert.equal(barPosition(33.94607843137255), 33.94607843137255);
  assert.equal(barPosition(-3), 0);
  assert.equal(barPosition(104), 100);
  assert.equal(barPosition(null), null);
  assert.equal(barPosition(Number.POSITIVE_INFINITY), null);
  // Rounded DOWN like the backend's sentences: 74.99 must not read "75 %" (a different level).
  assert.equal(percentileWords(74.99), pct("74 %"));
  assert.equal(percentileWords(33.94607843137255), pct("33 %"));
  assert.equal(percentileWords(89.9), pct("89 %"));
  assert.equal(percentileWords(0), pct("0 %"));
  assert.equal(percentileWords(null), NA);
});

test("evidence grades have an icon and a tone, never colour alone", () => {
  assert.deepEqual(GRADE_STYLE.stronger, { icon: "check", tone: "positive" });
  assert.deepEqual(GRADE_STYLE.mixed, { icon: "flat", tone: "neutral" });
  assert.deepEqual(GRADE_STYLE.weak, { icon: "cross", tone: "negative" });
  assert.deepEqual(GRADE_STYLE.unavailable, { icon: "info", tone: "muted" });
  assert.deepEqual(gradeStyle("something new"), GRADE_STYLE.unavailable);
  const icons = new Set(Object.values(GRADE_STYLE).map((s) => s.icon));
  assert.equal(icons.size, 4, "each grade has its own icon");
  assert.deepEqual(Object.keys(GRADE_STYLE).sort(), Object.keys(EVIDENCE_LABELS).sort());
});

test("move sizes, prices, weights and volatility are formatted with their units", () => {
  // Market SPY, h = 20: sigma 0.029101553311906905 -> "±2.9 %"; price move 22.23940739620283 -> "±$22.24".
  assert.equal(fmtPlusMinusPct(0.029101553311906905), pct("±2.9 %"));
  assert.equal(fmtPlusMinusPct(-0.0169), pct("±1.7 %"));
  assert.equal(fmtPlusMinusPct(null), NA);
  assert.equal(fmtPlusMinusPrice(22.23940739620283, "USD", false), "±$22.24");
  assert.equal(fmtPrice(764.2000122070312, "USD", false), "$764.20");
  assert.equal(fmtPrice(1234.5, "USD", false), "$1,234.50");
  // Synthetic runs: simulated price units, not dollars (the view adds the unit words).
  assert.equal(fmtPlusMinusPrice(58.31958025714492, null, true), "±58.32");
  assert.equal(fmtPrice(866.6491912742487, null, true), "866.65");
  assert.equal(fmtPrice(null, null, true), NA);
  assert.equal(fmtAccount(41864.28458120485), "$41,864");
  assert.equal(fmtShares(48), "48");
  assert.equal(fmtShares(12345), "12,345");
  assert.equal(fmtShares(null), NA);
  assert.equal(fmtWeight(0.9680517115017381), pct("96.8 %"));
  assert.equal(fmtVolYear(0.10330026672322087), pct("10.3 % a year"));
  assert.equal(fmtVolYear(null), NA);
});

// Market SPY, h = 20 (GET /api/runs/20260930T193950Z-SPY-h20-MKT-785dd96b/glance).
const SPY_SIZING: GlanceSizing = {
  target_vol: 0.1,
  max_weight: 1.0,
  forecast_vol: 0.10330026672322087,
  hist_vol: 0.10757319480409991,
  ml_weight: 0.9680517115017381,
  hist_weight: 0.9295996105917339,
  last_close: 764.2000122070312,
  sentence: "",
  caveat: "",
  backtest_sentence: "",
};
// Market AAPL, h = 5 (the sizing uses the 20-session forecast, not the 5-session outlook of 0.26).
const AAPL_SIZING: GlanceSizing = {
  ...SPY_SIZING,
  forecast_vol: 0.2855734770808539,
  hist_vol: 0.23791973504086378,
  ml_weight: 0.35017257562643744,
  hist_weight: 0.4203098157570853,
  last_close: 329.3999938964844,
};

test("at the run's settings the calculator reproduces the API's rule weights (real runs)", () => {
  for (const sizing of [SPY_SIZING, AAPL_SIZING]) {
    const r = calculate(defaultInputs(sizing), sizing);
    assert.deepEqual(r.parsed.errors, {});
    assert.equal(r.ml.weight, sizing.ml_weight);
    assert.equal(r.hist.weight, sizing.hist_weight);
    assert.equal(ruleWeight(sizing.target_vol, sizing.forecast_vol, sizing.max_weight), sizing.ml_weight);
  }
  // SPY on a 100,000 account: 96,805.17 -> floor(96,805.17 / 764.20) = 126 shares (126 * 764.20 = 96,289.20).
  const spy = calculate(defaultInputs(SPY_SIZING), SPY_SIZING);
  assert.ok(Math.abs((spy.ml.notional ?? 0) - 96_805.17115017381) < 1e-6);
  assert.equal(spy.ml.shares, 126);
  // Daily move = 96,805.17 * 0.1033 / sqrt(252) = 629.94 (the target 10 % a year / sqrt(252) of the account, below the cap).
  assert.ok(Math.abs((spy.ml.dailyMove ?? 0) - (100_000 * 0.1) / Math.sqrt(252)) < 1e-6);
  // AAPL: 35,017.26 -> 106 shares at 329.40 (106 * 329.40 = 34,916.40).
  const aapl = calculate(defaultInputs(AAPL_SIZING), AAPL_SIZING);
  assert.equal(aapl.ml.shares, 106);
  assert.equal(aapl.hist.shares, 127); // 42,030.98 / 329.40 = 127.6
});

const GROUPS: WarningGroup[] = [
  { group: "Data quality", items: [] },
  {
    group: "Forecast uncertainty & calibration",
    items: [
      "Interval coverage (h=20, dev): Realised coverage 64.9% in the dev segment is 15.1 percentage points below the nominal 80%. Time dependence (overlapping multi-session targets, volatility clustering) and regime shifts between the calibration and evaluation periods can make actual coverage differ from nominal; coverage is not guaranteed.",
    ],
  },
  {
    group: "Model performance",
    items: [
      "Model performance (h=20): on the development period (2020-03-02 to 2024-08-15, n = 1,123) the ML model's mean QLIKE was 40.1% higher than the historical-volatility baseline (0.4776 vs 0.3408; p = 0.467, verdict: no clear difference), even though development results are optimistic because the hyper-parameters were selected on these rows.",
      "A second item.",
    ],
  },
  { group: "Backtest", items: [] },
];

test("the Simple-mode warning digest keeps every group, its count and its first point", () => {
  const digest = warningDigest(GROUPS);
  assert.deepEqual(
    digest.map((d) => [d.group, d.count]),
    [
      ["Forecast uncertainty & calibration", 1],
      ["Model performance", 2],
    ],
  );
  assert.equal(warningTotal(GROUPS), 3);
  assert.equal(
    digest[0]?.first,
    "Interval coverage (h=20, dev): Realised coverage 64.9% in the dev segment is 15.1 percentage points below the nominal 80%.",
  );
  // A very long first sentence is cut at a clause, never inside the negative result.
  assert.equal(
    digest[1]?.first,
    "Model performance (h=20): on the development period (2020-03-02 to 2024-08-15, n = 1,123) the ML model's mean QLIKE was 40.1% higher than the historical-volatility baseline (0.4776 vs 0.3408; p = 0.467, verdict: no clear difference)…",
  );
  assert.deepEqual(warningDigest([]), []);
  assert.equal(warningTotal([]), 0);
});

test("first sentence: decimals and p-values do not end a sentence", () => {
  assert.equal(firstSentence("Coverage was 64.9% (p = 0.012). Next sentence."), "Coverage was 64.9% (p = 0.012).");
  assert.equal(firstSentence("One line only"), "One line only");
  assert.equal(firstSentence("\n\nFirst line.\nSecond line."), "First line.");
  assert.equal(firstSentence("Ends with **bold**. Then more."), "Ends with **bold**.");
  assert.equal(firstSentence(""), "");
  const long = `${"word ".repeat(80)}end.`;
  const cut = firstSentence(long);
  assert.ok(cut.endsWith("…") && cut.length <= 241, cut);
});

test("the guard finds trading instructions as whole words, like the backend", () => {
  assert.deepEqual(findTradingInstructions("Buy now, then go-long; SELL; enter a position; take  profit"), ["Buy", "go-long", "SELL", "enter", "take  profit"]);
  for (const clean of ["final test period (holdout)", "the threshold", "onMouseEnter", "shareholder", "a centered layout", "exited"]) {
    assert.deepEqual(findTradingInstructions(clean), [], clean);
  }
  assert.ok(BANNED_PHRASES.includes("price target") && BANNED_PHRASES.includes("hold"));
});

test("every fixed string of the glance block and every calculator message is free of trading language", () => {
  const texts = [...fixedCopy()];
  for (const bad of [
    { account: "", targetVolPct: "", maxWeightPct: "" },
    { account: "x", targetVolPct: "x", maxWeightPct: "x" },
    { account: "0", targetVolPct: "0", maxWeightPct: "0" },
    { account: "1e13", targetVolPct: "500", maxWeightPct: "200" },
  ]) {
    texts.push(...Object.values(parseInputs(bad).errors));
  }
  assert.ok(texts.length > 30);
  for (const t of texts) assert.deepEqual(findTradingInstructions(t), [], t);
  assert.equal(COPY.sizingFraming, "What the volatility-targeting rule implies: a mechanical rule output, not a recommendation.");
  // The only move caveat visible without a click names all four limits the brief requires.
  assert.match(COPY.moveCaveatShort, /either direction/);
  assert.match(COPY.moveCaveatShort, /one standard deviation/);
  assert.match(COPY.moveCaveatShort, /more often than a bell curve suggests/);
  assert.match(COPY.moveCaveatShort, /forecast itself can be wrong/);
});

/** Every .ts / .tsx / .css file under `dir` (recursively), except tests and the dev gallery. */
function sourceFiles(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) {
      if (name !== "dev") sourceFiles(path, out);
    } else if (/\.(tsx?|css)$/.test(name) && !/\.test\.tsx?$/.test(name)) {
      out.push(path);
    }
  }
  return out;
}

test("the app's source text (comments removed) contains no trading language", () => {
  // Views, shell, shared components, helpers and app state: every fixed string a reader can see.
  const here = dirname(fileURLToPath(import.meta.url));
  const src = join(here, "..", "src");
  const files = ["views", "shell", "components", "lib", "state"].flatMap((d) => sourceFiles(join(src, d)));
  assert.ok(files.length >= 100, `only ${files.length} files found`);
  assert.ok(files.some((f) => /overview[\\/]glance[\\/]AtAGlance\.tsx$/.test(f)));
  assert.ok(files.some((f) => /shell[\\/]QuickStart\.tsx$/.test(f)));
  assert.ok(files.some((f) => /backtest[\\/]Summary\.tsx$/.test(f)));
  for (const file of files) {
    const source = readFileSync(file, "utf8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/(^|[^:"'`\\])\/\/.*$/gm, "$1")
      // The Return key's DOM name is a key code, not copy.
      .replace(/\.key\s*===\s*"Enter"/g, ".key");
    // The guard's own list is data, not copy.
    const code = file.endsWith("glanceModel.ts") ? source.replace(/export const BANNED_PHRASES[\s\S]*?\];/, "") : source;
    assert.deepEqual(findTradingInstructions(code), [], file);
  }
});

// ---------------------------------------------------------------------------------------
// Any stock or ETF: prices in the listing currency, and the wording of each analysis tier
// ---------------------------------------------------------------------------------------

test("prices are shown in the listing currency, never '$' for a non-USD listing", () => {
  // VOD.L (London, GBp): the real close of 2026-09-29 was 123.90 pence.
  assert.equal(fmtPrice(123.9000015258789, "GBp", false), "123.90p");
  assert.equal(fmtPlusMinusPrice(-8.28, "GBp", false), "±8.28p");
  // A quoted close keeps its precision (Tokyo quotes 0.5-yen ticks): at least two decimals.
  assert.equal(fmtPrice(2845.5, "JPY", false), "¥2,845.50");
  assert.equal(fmtPrice(2845, "JPY", false), "¥2,845.00");
  // A move is an amount, not a quote: the currency's own decimals (none for JPY).
  assert.equal(fmtPlusMinusPrice(82.4, "JPY", false), "±¥82");
  assert.equal(fmtPrice(5.5, "EUR", false), "€5.50");
  assert.equal(fmtPrice(1234.5, "INR", false), "₹1,234.50");
  assert.equal(fmtPrice(1234.5, "XYZ", false), "1,234.50 XYZ"); // unknown code: after the number, never guessed
  assert.equal(fmtPrice(83.69999694824219, "USD", false, 0), "$84");
  // No currency reported: a plain number (the unit is named next to it), never "$".
  assert.equal(fmtPrice(123.9, null, false), "123.90");
  assert.equal(fmtPrice(123.9, undefined, false), "123.90");
  // Synthetic data: simulated price units, whatever code is passed.
  assert.equal(fmtPrice(123.9, "USD", true), "123.90");
  // The calculator's account: whole units in the major currency.
  assert.equal(fmtAccount(41864.28458120485, "GBP"), "£41,864");
  assert.equal(fmtAccount(4_000_000, "JPY"), "¥4,000,000");
  assert.equal(fmtAccount(5000, null), "5,000");
  assert.equal(fmtAccount(null, "GBP"), NA);
});

test("the unit of a price is named when the amount alone does not say it", () => {
  assert.equal(priceUnitNote("GBp", false), "British pence (1/100 of a pound)");
  assert.equal(priceUnitNote("ZAc", false), "South African cents (1/100 of a rand)");
  assert.equal(priceUnitNote("XYZ", false), "XYZ (currency code as reported by the data provider)");
  assert.equal(priceUnitNote(null, false), "price units (currency not reported by the data provider)");
  // "$", "¥", "€" say it; synthetic runs write "simulated price units" next to each amount.
  for (const code of ["USD", "JPY", "EUR", "INR", "CHF"]) assert.equal(priceUnitNote(code, false), null, code);
  assert.equal(priceUnitNote("GBp", true), null);
});

test("tier wording: a basic analysis is a simple estimate, never a forecast", () => {
  assert.equal(glanceTier({ tier: "basic" }), "basic");
  assert.equal(glanceTier({ tier: "short" }), "short");
  assert.equal(glanceTier({ tier: "full" }), "full");
  assert.equal(glanceTier(null), "full", "an older server without tiers");
  assert.equal(glanceTier({ tier: "something" as never }), "full");

  // The outlook's source decides (GlanceOutlook.source), and a basic tier alone is enough.
  assert.equal(isSimpleEstimate({ tier: "basic", outlook: { source: "ewma" } }), true);
  assert.equal(isSimpleEstimate({ tier: "basic", outlook: null }), true);
  assert.equal(isSimpleEstimate({ tier: "full", outlook: { source: "ewma" } }), true);
  assert.equal(isSimpleEstimate({ tier: "short", outlook: { source: "ml" } }), false);
  assert.equal(isSimpleEstimate({ tier: "full", outlook: { source: "ml" } }), false);

  assert.equal(outlookCardLabel(false), "Volatility outlook");
  assert.equal(outlookCardLabel(true), "Volatility: simple estimate");
  assert.equal(outlookMarkerLabel(false), "Forecast");
  assert.equal(outlookMarkerLabel(true), "Simple estimate");
  assert.equal(moveCaveatShort(false), COPY.moveCaveatShort);
  assert.match(moveCaveatShort(true), /simple estimate, not a tested forecast, so there is no range/);
  assert.doesNotMatch(moveCaveatShort(true), /the forecast itself can be wrong/);

  assert.equal(glanceSubtitle(20, false), "The forecast in plain words: how big moves may be over the next 20 trading days, not which way.");
  assert.match(glanceSubtitle(5, true), /^Simple estimates in plain words: .* next 5 trading days, not which way\. No model forecast\.$/);

  // The tier line inside "At a glance": short says less reliable, basic says no model; full has none.
  assert.equal(glanceTierNote("full"), null);
  assert.equal(glanceTierNote(null), null);
  const short = glanceTierNote("short");
  assert.equal(short?.title, "Less reliable: fewer test points");
  assert.match(short?.text ?? "", /fewer test points/);
  const basic = glanceTierNote("basic");
  assert.equal(basic?.title, "No machine-learning model");
  assert.match(basic?.text ?? "", /no model could be tested honestly/);
  assert.match(basic?.text ?? "", /simple estimates \(EWMA and historical volatility\), not tested forecasts/);
  for (const t of [short, basic]) for (const s of [t?.title ?? "", t?.text ?? ""]) assert.deepEqual(findTradingInstructions(s), [], s);
  // Every fixed string above is also in fixedCopy (held to the trading-language guard above).
  const all = fixedCopy();
  for (const s of [basic?.text, short?.text, COPY.sizingFramingEstimate, COPY.moveCaveatShortEstimate, glanceSubtitle(20, true)]) {
    assert.ok(all.includes(s ?? ""), s);
  }
});

test("the 'Analysis tier' warning group reads as one plain line", () => {
  // Real items from src/reporting/summary.py (basic CRCL and short ARM runs, 2026-09-30).
  const basic = [
    "No machine-learning model could be tested honestly with 331 sessions of CRCL; a tested model needs about 558 (about 2.2 years). This basic analysis shows recent volatility and simple estimates.",
  ];
  const short = [
    "Short-history analysis: ARM has 763 usable daily sessions since 2023-09-14 (about 3.0 years); a full analysis needs about 1,300. The model was tested with smaller windows and no hyper-parameter tuning, so there are fewer test points and these results are less reliable.",
  ];
  assert.equal(plainWarningLine("Analysis tier", basic), "Why there is no tested model here, and what the simple estimates can and cannot say.");
  assert.equal(plainWarningLine("Analysis tier", short), "Why this analysis is shorter than a full one, and what it leaves out.");
  assert.deepEqual(
    warningDigest([{ group: "Analysis tier", items: short }]).map((d) => d.plain),
    ["Why this analysis is shorter than a full one, and what it leaves out."],
  );
});

test("Overview: a view part the tier lacks is a plain 'not available' message, not an error", () => {
  // The real 404 body of GET /api/runs/{id}/forecasts on a basic analysis (CRCL, 2026-09-30); the
  // landscape answers the same way when a basic analysis has fewer than 20 sessions to draw.
  const body = {
    status: 404,
    error: {
      kind: "info",
      title: "Not available in this analysis",
      text: "Model forecasts and their test results are not available in a basic analysis: a model can only be tested honestly with about 558 sessions (about 2.2 years) of history; CRCL has 331 usable daily sessions since 2025-06-05 (about 1.3 years).",
      extra: ["CRCL has 331 usable daily sessions since 2025-06-05 (about 1.3 years). ..."],
      details: null,
    },
  };
  const message = notAvailableMessage({ status: 404, body });
  assert.deepEqual(message, { kind: "info", title: "Not available in this analysis", text: body.error.text, extra: [] });
  // Anything else stays an error (with its retry): other statuses, other kinds, no body, not an object.
  assert.equal(notAvailableMessage({ status: 500, body }), null);
  assert.equal(notAvailableMessage({ status: 404, body: { status: 404, error: { ...body.error, kind: "error" } } }), null);
  assert.equal(notAvailableMessage({ status: 404, body: null }), null);
  assert.equal(notAvailableMessage(new Error("offline")), null);
  assert.equal(notAvailableMessage(null), null);
  // A basic analysis's landscape has no forecast (null point); full and short ones do.
  const latest = { date: "2026-09-29", horizon: 20, trailing: {} };
  assert.equal(hasLandscapeForecast({ latest: { ...latest, point: null as never, lower: null as never, upper: null as never, coverage: null as never } }), false);
  assert.equal(hasLandscapeForecast({ latest: { ...latest, point: 0.2372, lower: 0.1496, upper: 0.3939, coverage: 0.8 } }), true);
});

test("a real basic glance (market CRCL, 331 sessions) takes the simple-estimate path and holds no trading language", () => {
  // Recorded from GET /api/runs/{id}/glance on a private backend (port 8311), 2026-09-30.
  const g = {
    tier: "basic" as const,
    currency: "USD",
    headline:
      "CRCL: a simple estimate (EWMA) puts volatility at 87.3 % a year, about normal for CRCL compared with its short history, which means a typical move of about ±24.6 % over the next 20 trading days. Basic analysis: no model could be tested with 331 sessions.",
    outlook: { source: "ewma" as const, source_label: "Simple estimate (EWMA), not a tested model", lower: null, upper: null, coverage: null },
    expected_move: { sigma_pct: 0.24581727330673736, price_move: 20.574905025599133, low_pct: null, high_pct: null },
    evidence: { grade: "unavailable", label: "Not available" },
  };
  assert.equal(isSimpleEstimate(g), true);
  assert.equal(gradeStyle(g.evidence.grade).icon, "info");
  assert.equal(fmtPlusMinusPct(g.expected_move.sigma_pct), pct("±24.6 %"));
  assert.equal(fmtPlusMinusPrice(g.expected_move.price_move, g.currency, false), "±$20.57");
  assert.equal(fmtPlusMinusPct(g.expected_move.low_pct), NA, "no range from a simple estimate");
  for (const s of [g.headline, g.outlook.source_label]) assert.deepEqual(findTradingInstructions(s), [], s);
});
