// The "At a glance" sizing calculator (src/views/overview/glance/sizing.ts): the backtest's
// volatility-targeting rule restated for a chosen account size. Values are checked by hand.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  ACCOUNT_MAX,
  NO_CURRENCY_NOTE,
  accountUnit,
  convertedClose,
  currencySymbol,
  visibleRules,
  DEFAULT_ACCOUNT,
  TRADING_DAYS_PER_YEAR,
  calculate,
  defaultInputs,
  floorShares,
  isDefaultSetting,
  parseInputs,
  parseNumber,
  pctInputValue,
  positionExample,
  ruleResult,
  ruleWeight,
} from "../src/views/overview/glance/sizing.ts";
import { fmtAccount } from "../src/views/overview/glance/glanceModel.ts";

const SQRT_252 = 15.874507866387544; // sqrt(252)

function close(actual: number | null, expected: number, rel = 1e-12): void {
  assert.ok(actual !== null, `expected ${expected}, got null`);
  assert.ok(Math.abs(actual - expected) <= rel * Math.max(1, Math.abs(expected)), `expected ${expected}, got ${actual}`);
}

test("the annualisation constant is 252 sessions", () => {
  assert.equal(TRADING_DAYS_PER_YEAR, 252);
  close(Math.sqrt(TRADING_DAYS_PER_YEAR), SQRT_252, 1e-15);
});

test("rule weight is target / vol, capped at the maximum weight (no leverage)", () => {
  assert.equal(ruleWeight(0.1, 0.2, 1), 0.5);
  assert.equal(ruleWeight(0.1, 0.1, 1), 1);
  assert.equal(ruleWeight(0.1, 0.05, 1), 1); // 2.0 capped at 1
  assert.equal(ruleWeight(0.1, 0.1, 0.8), 0.8); // 1.0 capped at 0.8
  close(ruleWeight(0.1, 0.25, 0.8), 0.4); // below the cap: unchanged
  close(ruleWeight(0.15, 0.3, 1), 0.5);
});

test("rule weight is missing for a missing, zero, negative or non-finite volatility", () => {
  for (const vol of [null, undefined, 0, -0.1, Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.equal(ruleWeight(0.1, vol, 1), null, String(vol));
  }
  // An invalid target or cap gives no weight either (the backend raises; the calculator shows an error).
  for (const target of [null, 0, -0.1, Number.NaN]) assert.equal(ruleWeight(target, 0.2, 1), null, String(target));
  for (const cap of [null, 0, -1, 1.5, Number.NaN]) assert.equal(ruleWeight(0.1, 0.2, cap), null, String(cap));
});

test("position example matches the hand-checked backend case (glance.position_example)", () => {
  // 100,000 account, weight 0.5, close 123, vol 0.2:
  // notional 50,000; 406 * 123 = 49,938 <= 50,000 < 407 * 123 = 50,061; 50,000 * 0.2 / sqrt(252) = 629.940788348712
  const out = positionExample(100_000, 0.5, 123, 0.2);
  assert.equal(out.notional, 50_000);
  assert.equal(out.shares, 406);
  close(out.dailyMove, 629.940788348712);
  assert.deepEqual(positionExample(100_000, null, 123, 0.2), { notional: null, shares: null, dailyMove: null });
  assert.equal(positionExample(100_000, 0.5, null, 0.2).shares, null);
  assert.equal(positionExample(100_000, 0.5, 0, 0.2).shares, null);
  assert.equal(positionExample(100_000, 0.5, 123, null).dailyMove, null);
});

test("whole shares are rounded down, without losing a share to binary rounding", () => {
  assert.equal(floorShares(406.5), 406);
  assert.equal(floorShares(0.999), 0);
  assert.equal(floorShares(57), 57);
  // 57 % of $10,000 at $100 is 57 shares, although 0.57 * 10000 / 100 = 56.99999999999999.
  assert.equal((57 / 100) * 10_000 / 100, 56.99999999999999);
  assert.equal(floorShares((57 / 100) * 10_000 / 100), 57);
  const r = calculate({ account: "10000", targetVolPct: "10", maxWeightPct: "57" }, { forecast_vol: 0.05, hist_vol: 0.05, last_close: 100 });
  assert.equal(r.ml.weight, 0.57);
  assert.equal(r.ml.shares, 57);
});

test("the calculator gives both rules side by side (hand-checked)", () => {
  // target 10 %, cap 100 %, account 100,000, close 123
  // ML: vol 0.2 -> weight 0.5 -> 50,000 -> 406 shares -> daily 629.940788348712
  // Hist: vol 0.125 -> weight 0.8 -> 80,000 -> 650 shares (650 * 123 = 79,950) -> daily 80,000 * 0.125 / sqrt(252) = 10,000 / sqrt(252)
  const r = calculate({ account: "100,000", targetVolPct: "10", maxWeightPct: "100" }, { forecast_vol: 0.2, hist_vol: 0.125, last_close: 123 });
  assert.deepEqual(r.parsed.errors, {});
  assert.equal(r.ml.weight, 0.5);
  assert.equal(r.ml.capped, false);
  assert.equal(r.ml.notional, 50_000);
  assert.equal(r.ml.shares, 406);
  close(r.ml.dailyMove, 629.940788348712);
  assert.equal(r.hist.weight, 0.8);
  assert.equal(r.hist.notional, 80_000);
  assert.equal(r.hist.shares, 650);
  close(r.hist.dailyMove, 10_000 / SQRT_252);
  close(r.hist.dailyMove, 629.940788348712);
});

test("the cap sets the weight when target / vol is above it, and says so", () => {
  // target 10 %, vol 5 % -> 2.0, capped at 100 %: the whole 100,000 -> 400 shares at 250;
  // daily move 100,000 * 0.05 / sqrt(252) = 5,000 / 15.874507866387544 = 314.970394174356
  const full = calculate({ account: "100000", targetVolPct: "10", maxWeightPct: "100" }, { forecast_vol: 0.05, hist_vol: 0.1, last_close: 250 });
  assert.equal(full.ml.weight, 1);
  assert.equal(full.ml.capped, true);
  assert.equal(full.ml.notional, 100_000);
  assert.equal(full.ml.shares, 400);
  close(full.ml.dailyMove, 5_000 / SQRT_252);
  close(full.ml.dailyMove, 314.970394174356);
  // Exactly at the cap (target / vol = 1): the weight is the cap, but the cap did not bind.
  assert.equal(full.hist.weight, 1);
  assert.equal(full.hist.capped, false);
  // A lower cap of 80 %: 80,000 -> 320 shares.
  const capped = calculate({ account: "100000", targetVolPct: "10", maxWeightPct: "80" }, { forecast_vol: 0.05, hist_vol: 0.25, last_close: 250 });
  assert.equal(capped.ml.weight, 0.8);
  assert.equal(capped.ml.capped, true);
  assert.equal(capped.ml.notional, 80_000);
  assert.equal(capped.ml.shares, 320);
  close(capped.hist.weight, 0.4);
  assert.equal(capped.hist.capped, false);
});

test("a missing historical volatility leaves that rule empty and the model rule intact", () => {
  const r = calculate({ account: "50000", targetVolPct: "10", maxWeightPct: "100" }, { forecast_vol: 0.2, hist_vol: null, last_close: 100 });
  assert.equal(r.hist.missing, "vol");
  assert.equal(r.hist.weight, null);
  assert.equal(r.hist.notional, null);
  assert.equal(r.hist.shares, null);
  assert.equal(r.hist.dailyMove, null);
  assert.equal(r.ml.missing, null);
  assert.equal(r.ml.weight, 0.5);
  assert.equal(r.ml.notional, 25_000);
  assert.equal(r.ml.shares, 250);
  // A missing last close: weight, value and daily move still shown, shares not.
  const noClose = calculate({ account: "50000", targetVolPct: "10", maxWeightPct: "100" }, { forecast_vol: 0.2, hist_vol: 0.2, last_close: null });
  assert.equal(noClose.ml.notional, 25_000);
  assert.equal(noClose.ml.shares, null);
  close(noClose.ml.dailyMove, 5_000 / SQRT_252);
  // Zero, negative or non-finite volatility behaves like a missing one.
  for (const vol of [0, -0.2, Number.NaN, Number.POSITIVE_INFINITY]) {
    const x = ruleResult(parseInputs({ account: "1000", targetVolPct: "10", maxWeightPct: "100" }), vol, 10);
    assert.equal(x.missing, "vol", String(vol));
    assert.equal(x.weight, null);
  }
});

test("zero, negative, empty or unreadable inputs give a plain message and no numbers", () => {
  const cases: [string, string, string, string[]][] = [
    ["0", "10", "100", ["account"]],
    ["-5000", "10", "100", ["account"]],
    ["", "10", "100", ["account"]],
    ["abc", "10", "100", ["account"]],
    [String(ACCOUNT_MAX * 10), "10", "100", ["account"]],
    ["100000", "0", "100", ["targetVolPct"]],
    ["100000", "-3", "100", ["targetVolPct"]],
    ["100000", "150", "100", ["targetVolPct"]],
    ["100000", "ten", "100", ["targetVolPct"]],
    ["100000", "10", "0", ["maxWeightPct"]],
    ["100000", "10", "120", ["maxWeightPct"]],
    ["100000", "10", "", ["maxWeightPct"]],
    ["0", "0", "0", ["account", "targetVolPct", "maxWeightPct"]],
  ];
  for (const [account, targetVolPct, maxWeightPct, fields] of cases) {
    const r = calculate({ account, targetVolPct, maxWeightPct }, { forecast_vol: 0.2, hist_vol: 0.2, last_close: 100 });
    assert.deepEqual(Object.keys(r.parsed.errors).sort(), [...fields].sort(), `${account} / ${targetVolPct} / ${maxWeightPct}`);
    for (const message of Object.values(r.parsed.errors)) assert.ok(typeof message === "string" && message.length > 5);
    for (const rule of [r.ml, r.hist]) {
      assert.equal(rule.missing, "inputs");
      assert.equal(rule.weight, null);
      assert.equal(rule.notional, null);
      assert.equal(rule.shares, null);
      assert.equal(rule.dailyMove, null);
    }
  }
  // The upper limits themselves are allowed: 100 % a year and a 100 % weight.
  const edge = parseInputs({ account: String(ACCOUNT_MAX), targetVolPct: "100", maxWeightPct: "100" });
  assert.deepEqual(edge.errors, {});
  assert.equal(edge.targetVol, 1);
  assert.equal(edge.maxWeight, 1);
});

test("numbers are read from what people type", () => {
  assert.equal(parseNumber("100,000"), 100_000);
  assert.equal(parseNumber("$1,000.50"), 1000.5);
  assert.equal(parseNumber(" 12 % "), 12);
  assert.equal(parseNumber("7.5"), 7.5);
  assert.equal(parseNumber(".5"), 0.5);
  assert.equal(parseNumber("1e5"), 100_000);
  assert.equal(parseNumber("−5"), -5);
  assert.equal(parseNumber("1_000"), 1000);
  for (const bad of ["", "   ", "abc", "12abc", "1.2.3", "--5", "Infinity", "NaN", "1e999"]) {
    assert.equal(parseNumber(bad), null, bad);
  }
  const parsed = parseInputs({ account: "$250,000", targetVolPct: "12.5 %", maxWeightPct: "75" });
  assert.equal(parsed.account, 250_000);
  assert.equal(parsed.targetVol, 0.125);
  assert.equal(parsed.maxWeight, 0.75);
});

test("the calculator starts from the run's backtest settings", () => {
  assert.deepEqual(defaultInputs({ target_vol: 0.1, max_weight: 1 }), { account: String(DEFAULT_ACCOUNT), targetVolPct: "10", maxWeightPct: "100" });
  assert.equal(pctInputValue(0.07), "7"); // 0.07 * 100 = 7.000000000000001 in floating point
  assert.equal(pctInputValue(0.075), "7.5");
  assert.equal(pctInputValue(null), "");
  assert.equal(pctInputValue(Number.NaN), "");
  // A cap above 1 would be leverage: the calculator starts at 100 %.
  assert.equal(defaultInputs({ target_vol: 0.12, max_weight: 1.5 }, 25_000).maxWeightPct, "100");
  assert.equal(defaultInputs({ target_vol: 0.12, max_weight: 1.5 }, 25_000).account, "25000");
  const parsed = parseInputs(defaultInputs({ target_vol: 0.1, max_weight: 0.8 }));
  assert.equal(isDefaultSetting(parsed, { target_vol: 0.1, max_weight: 0.8 }), true);
  assert.equal(isDefaultSetting(parseInputs({ account: "1", targetVolPct: "12", maxWeightPct: "80" }), { target_vol: 0.1, max_weight: 0.8 }), false);
  assert.equal(isDefaultSetting(parseInputs({ account: "1", targetVolPct: "", maxWeightPct: "80" }), { target_vol: 0.1, max_weight: 0.8 }), false);
});

// ---------------------------------------------------------------------------------------
// Any stock or ETF: the account currency, minor units and the basic tier (hand-checked values)
// ---------------------------------------------------------------------------------------

test("the account is in the listing's major currency; pence, cents and agorot are converted and said so", () => {
  const usd = accountUnit("USD", false);
  assert.deepEqual([usd.currency, usd.prefix, usd.suffix, usd.priceDivisor, usd.note], ["USD", "$", "", 1, null]);
  assert.equal(usd.words, "US Dollar (USD)");

  // GBp (British pence): the account is in pounds, prices are divided by 100, the note says so.
  for (const code of ["GBp", "GBX"]) {
    const gbp = accountUnit(code, false);
    assert.deepEqual([gbp.currency, gbp.listingCurrency, gbp.prefix, gbp.suffix, gbp.priceDivisor], ["GBP", code, "£", "", 100], code);
    assert.match(gbp.note ?? "", /British pence \(1\/100 of a pound\)/);
    assert.match(gbp.note ?? "", /converted to pounds \(GBP\): 100 pence = 1 pound/);
  }
  const zac = accountUnit("ZAc", false);
  assert.deepEqual([zac.currency, zac.priceDivisor], ["ZAR", 100]);
  assert.equal(zac.prefix, null, "Intl writes ZAR as a code, so it goes after the number");
  assert.equal(zac.suffix, "ZAR");
  const ila = accountUnit("ILA", false);
  assert.deepEqual([ila.currency, ila.priceDivisor, ila.prefix], ["ILS", 100, "₪"]);

  // Other ISO codes: their own symbol, or the code after the number when the symbol is the code.
  assert.equal(accountUnit("JPY", false).prefix, "¥");
  assert.equal(accountUnit("EUR", false).prefix, "€");
  assert.equal(accountUnit("CAD", false).prefix, "CA$");
  assert.deepEqual([accountUnit("CHF", false).prefix, accountUnit("CHF", false).suffix], [null, "CHF"]);
  assert.equal(currencySymbol("INR"), "₹");
  assert.equal(currencySymbol("SEK"), null);

  // A code the browser does not know: kept as reported, after the number, never converted.
  const xyz = accountUnit("XYZ", false);
  assert.deepEqual([xyz.currency, xyz.prefix, xyz.suffix, xyz.priceDivisor, xyz.note], ["XYZ", null, "XYZ", 1, null]);

  // Synthetic data: simulated price units (even if a code were sent); no currency reported: price units, said so.
  const syn = accountUnit("USD", true);
  assert.deepEqual([syn.currency, syn.prefix, syn.suffix, syn.priceDivisor, syn.note], [null, null, "simulated price units", 1, null]);
  const none = accountUnit(null, false);
  assert.deepEqual([none.currency, none.prefix, none.suffix, none.priceDivisor], [null, null, "price units", 1]);
  assert.equal(none.note, NO_CURRENCY_NOTE);
  assert.equal(accountUnit(undefined, false).note, NO_CURRENCY_NOTE);
  assert.equal(accountUnit("  ", false).note, NO_CURRENCY_NOTE);
});

test("share counts convert a pence price to pounds before counting (122.70p is £1.227)", () => {
  const inputs = { account: "10000", targetVolPct: "10", maxWeightPct: "100" };
  const sizing = { forecast_vol: null, hist_vol: 0.2, last_close: 122.7 };
  const gbp = accountUnit("GBp", false);
  const r = calculate(inputs, sizing, gbp.priceDivisor);
  // weight = 0.1 / 0.2 = 0.5; notional = £5,000; shares = floor(5000 / 1.227) = 4,074 (1.227 × 4,075 = 5,000.025 > 5,000).
  assert.equal(r.hist.weight, 0.5);
  assert.equal(r.hist.notional, 5000);
  assert.equal(r.hist.shares, 4074);
  close(r.hist.dailyMove, 1000 / SQRT_252); // £62.99 a day, about one standard deviation
  // Without the conversion the count would be 100 times too small (floor(5000 / 122.7) = 40).
  assert.equal(calculate(inputs, sizing).hist.shares, 40);
  // No model forecast in a basic analysis: the model rule gives nothing.
  assert.equal(r.ml.weight, null);
  assert.equal(r.ml.missing, "vol");
  assert.equal(fmtAccount(r.hist.notional, gbp.currency), "£5,000");
  assert.equal(fmtAccount(r.hist.dailyMove, gbp.currency, 2), "£62.99");
  assert.equal(convertedClose(122.7, gbp), "£1.23");
  assert.equal(convertedClose(122.7, accountUnit("USD", false)), null, "nothing converted, nothing said");
  assert.equal(convertedClose(null, gbp), null);

  // JPY: no minor unit, no decimals. weight 0.1 / 0.25 = 0.4; ¥4,000,000 at ¥2,845 -> 1,405 shares.
  const jpy = accountUnit("JPY", false);
  const j = calculate({ account: "10,000,000", targetVolPct: "10", maxWeightPct: "100" }, { forecast_vol: 0.25, hist_vol: 0.25, last_close: 2845 }, jpy.priceDivisor);
  assert.equal(j.ml.shares, 1405);
  assert.equal(fmtAccount(j.ml.notional, jpy.currency), "¥4,000,000");

  // A divisor that is not a positive number is ignored (never divides by 0).
  for (const bad of [0, -100, Number.NaN]) assert.equal(calculate(inputs, sizing, bad).hist.shares, 40);
});

test("a basic analysis shows the historical-volatility rule only", () => {
  assert.deepEqual(visibleRules("basic"), ["hist"]);
  assert.deepEqual(visibleRules("short"), ["ml", "hist"]);
  assert.deepEqual(visibleRules("full"), ["ml", "hist"]);
  assert.deepEqual(visibleRules(undefined), ["ml", "hist"]);
});

test("amounts typed with a currency symbol are read", () => {
  assert.equal(parseNumber("£10,000"), 10_000);
  assert.equal(parseNumber("€5 000"), 5000);
  assert.equal(parseNumber("¥1,000,000"), 1_000_000);
  assert.equal(parseNumber("₹2,50,000"), 250_000);
  assert.equal(parseNumber("CHF 1000"), null, "letters are not read as a number");
});
