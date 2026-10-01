// @ts-nocheck -- node:test types are not part of the app's tsconfig (no @types/node); this file is
// never bundled. Run from web/:  node --test src/views/notes/manifestFacts.test.ts
//
// The Notes view's "Analysis tier and listing" facts come from the manifest (src/reporting/manifest.py,
// version 1.1): the tier, the settings the models used, what is not included and why, and the listing
// currency / exchange / type exactly as recorded (the currency code is never rewritten). The
// fixtures are the manifest keys of real synthetic runs (basic NEWCO from 2025-09-01, short SPY from
// 2022-06-01) plus a market listing in pence.
import { test } from "node:test";
import assert from "node:assert/strict";
import { notIncludedFacts, notIncludedOf, parseManifest, tierFacts } from "./manifestFacts.ts";
import { findTradingInstructions } from "../overview/glance/glanceModel.ts";

const clean = (text) => assert.deepEqual(findTradingInstructions(text), [], text);

const WHY =
  "basic analysis: No machine-learning model could be tested honestly with 283 sessions of NEWCO; a tested model needs about 558 (about 2.2 years)";
const REQ = { full: 1300, short: 558, basic: 63 };

const BASIC = {
  manifest_version: "1.1",
  data_mode: "SYNTHETIC DEMO DATA",
  tier: "basic",
  tier_label: "Basic analysis",
  tier_info: { tier: "basic", label: "Basic analysis", sessions: 283, first_session: "2025-09-01", explanation: "...", requirements: REQ },
  effective_config_note: "Basic analysis: no model was fitted; `config` contains the settings of the simple estimates.",
  effective_config_hash: "c074d8c1a3aac59e",
  not_included: { forecasts: WHY, forecast_intervals: WHY, out_of_sample_evaluation: WHY, regimes: WHY, importance: WHY, backtest: WHY },
  data: { is_synthetic: true, currency: null, exchange: null, instrument_type: null },
};

const SHORT = {
  manifest_version: "1.1",
  data_mode: "SYNTHETIC DEMO DATA",
  tier: "short",
  tier_label: "Short-history analysis",
  tier_info: { tier: "short", label: "Short-history analysis", sessions: 1131, first_session: "2022-06-01", explanation: "...", requirements: REQ },
  effective_config_note: "Short-history profile derived from `config`: model.min_train_size = min(config, 252), tune = false.",
  effective_config_hash: "ddacdafdeebe5bbb",
  not_included: {},
  data: { is_synthetic: true, currency: null },
};

const MARKET_GBP = {
  manifest_version: "1.1",
  data_mode: "market",
  tier: "full",
  tier_label: "Full analysis",
  tier_info: { tier: "full", label: "Full analysis", sessions: 2713, first_session: "2015-09-30", explanation: "...", requirements: REQ },
  effective_config_note: "The models used `config` unchanged.",
  effective_config_hash: "0123456789abcdef",
  not_included: {},
  data: { is_synthetic: false, currency: "GBp", exchange: "LSE", instrument_type: "EQUITY" },
};

const HEADER = {
  tier: { tier: "basic", label: "Basic analysis", sessions: 283, first_session: "2025-09-01", explanation: "...", requirements: REQ },
  status: { tier: "basic", tier_label: "Basic analysis", currency: null, exchange: null, instrument_type: null },
  isSynthetic: true,
};

const byLabel = (facts, label) => facts.facts.filter((f) => f.label === label);

test("parseManifest reads JSON objects only", () => {
  assert.deepEqual(parseManifest('{"tier":"basic"}'), { tier: "basic" });
  assert.equal(parseManifest("[1,2]"), null);
  assert.equal(parseManifest("not json"), null);
  assert.equal(parseManifest(""), null);
  assert.equal(parseManifest(undefined), null);
});

test("basic analysis: the tier, no model, everything not included under one reason, simulated units", () => {
  const f = tierFacts(parseManifest(JSON.stringify(BASIC)), HEADER);
  assert.equal(f.source, "manifest");
  assert.deepEqual(f.facts.map((x) => x.label), ["Analysis tier", "Settings used", "Not included", "Price units"]);
  const [tier] = byLabel(f, "Analysis tier");
  assert.equal(tier.value, "Basic analysis");
  assert.equal(tier.sub, "283 sessions (trading days) of usable history since 2025-09-01; a tested model needs about 558 (about 2.2 years).");
  const [settings] = byLabel(f, "Settings used");
  assert.equal(settings.value, "Simple estimates only (no model was fitted)");
  assert.equal(settings.sub, BASIC.effective_config_note);
  assert.equal(settings.markdown, true);
  const [missing] = byLabel(f, "Not included");
  assert.equal(
    missing.value,
    "Model forecasts, forecast ranges, the test on unseen data (out-of-sample evaluation), market regimes, input importance (feature importance) and the backtest",
  );
  assert.equal(missing.sub, `B${WHY.slice(1)}`);
  assert.equal(byLabel(f, "Price units")[0].value, "Simulated price units");
  assert.deepEqual(Object.keys(f.notIncluded), ["forecasts", "forecast_intervals", "out_of_sample_evaluation", "regimes", "importance", "backtest"]);
  for (const x of f.facts) clean(`${x.label}: ${x.value}. ${x.sub ?? ""}`);
});

test("short-history analysis: the profile and its hash; nothing is listed as not included when all ran", () => {
  const f = tierFacts(parseManifest(JSON.stringify(SHORT)), HEADER);
  assert.equal(f.source, "manifest");
  assert.equal(byLabel(f, "Analysis tier")[0].sub, "1,131 sessions (trading days) of usable history since 2022-06-01; the full analysis needs about 1,300 (about 5.2 years).");
  assert.equal(byLabel(f, "Settings used")[0].value, "Short-history profile (smaller windows, no tuning)");
  assert.deepEqual(byLabel(f, "Short-history profile hash").map((x) => [x.value, x.hash]), [["ddacdafdeebe5bbb", true]]);
  assert.deepEqual(byLabel(f, "Not included"), []);
  assert.deepEqual(f.notIncluded, {});
  // A short run whose regimes could not be fitted names them with the pipeline's reason.
  const noRegimes = { ...SHORT, not_included: { regimes: "Market regimes are not included: the regime model needs 253 sessions." } };
  const g = tierFacts(noRegimes, HEADER);
  assert.deepEqual(byLabel(g, "Not included").map((x) => [x.value, x.sub]), [["Market regimes", "Market regimes are not included: the regime model needs 253 sessions."]]);
});

test("market listing: the provider's currency code unchanged, with its plain name, exchange and type", () => {
  const f = tierFacts(MARKET_GBP, HEADER);
  const [currency] = byLabel(f, "Listing currency");
  assert.equal(currency.value, "GBp");
  assert.match(currency.sub, /^British pence \(1\/100 of a pound\), as reported by the data provider\./);
  assert.equal(byLabel(f, "Exchange")[0].value, "LSE");
  assert.deepEqual(byLabel(f, "Instrument type").map((x) => [x.value, x.sub]), [["Stock", "recorded as “EQUITY”"]]);
  assert.equal(byLabel(f, "Settings used")[0].value, "The configuration as given");
  assert.equal(byLabel(f, "Analysis tier")[0].sub, "2,713 sessions (trading days) of usable history since 2015-09-30.");
  // A market run whose provider reported no currency says so; an ETF type needs no "recorded as".
  const noCurrency = tierFacts({ ...MARKET_GBP, data: { is_synthetic: false, currency: null, instrument_type: "ETF" } }, HEADER);
  assert.deepEqual(byLabel(noCurrency, "Listing currency").map((x) => x.value), ["Not reported"]);
  assert.deepEqual(byLabel(noCurrency, "Instrument type").map((x) => [x.value, x.sub]), [["ETF", null]]);
});

test("an older manifest without tier keys: the same facts from the run header", () => {
  const f = tierFacts(parseManifest('{"manifest_version":"1.0","data":{"currency":"USD"}}'), HEADER);
  assert.equal(f.source, "header");
  assert.equal(f.notIncluded, null);
  assert.deepEqual(f.facts.map((x) => [x.label, x.value]), [["Analysis tier", "Basic analysis"], ["Price units", "Simulated price units"]]);
  const usd = tierFacts(null, {
    tier: { ...HEADER.tier, tier: "full", label: "Full analysis", sessions: 2804, first_session: "2016-01-01" },
    status: { tier: "full", tier_label: "Full analysis", currency: "USD", exchange: "NasdaqGS", instrument_type: "EQUITY" },
    isSynthetic: false,
  });
  assert.deepEqual(usd.facts.map((x) => [x.label, x.value]), [["Analysis tier", "Full analysis"], ["Listing currency", "USD"], ["Exchange", "NasdaqGS"], ["Instrument type", "Stock"]]);
  assert.match(byLabel(usd, "Listing currency")[0].sub, /^US Dollar \(USD\)/);
});

test("notIncludedFacts groups components by reason and keeps unknown components readable", () => {
  assert.deepEqual(notIncludedFacts(null), []);
  assert.deepEqual(notIncludedOf({ not_included: { backtest: "Backtest not available: x", odd: 3 } }), { backtest: "Backtest not available: x" });
  assert.deepEqual(
    notIncludedFacts({ importance: "why A", backtest: "why B", something_new: "why A" }).map((x) => [x.value, x.sub]),
    [["Input importance (feature importance) and something new", "Why A"], ["The backtest", "Why B"]],
  );
});
