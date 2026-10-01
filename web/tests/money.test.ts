// Money in the listing's own currency (src/lib/money.ts): ISO codes via Intl, minor units (GBp
// pence, ZAc, ILA) as quoted and converted only on request, unknown codes after the number,
// synthetic runs as simulated price units, missing values as n/a.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  MINUS,
  NA,
  NBSP,
  SIMULATED_UNITS,
  UNKNOWN_UNITS,
  currencyInfo,
  currencyLabel,
  formatMoney,
  formatPrice,
  isIsoCurrency,
  isMinorUnitCurrency,
  moneyDigits,
  toMajorUnits,
} from "../src/lib/money.ts";

test("US dollars: symbol, two decimals, thousands separators, true minus sign", () => {
  assert.equal(formatMoney(1234.5, "USD"), "$1,234.50");
  assert.equal(formatMoney(-1234.5, "USD"), `${MINUS}$1,234.50`);
  assert.equal(formatMoney(1000, "USD", { digits: 0, signed: true }), "+$1,000");
  assert.equal(formatMoney(0.001, "USD", { signed: true }), "$0.00", "a value that rounds to zero carries no sign");
  assert.equal(formatMoney(-0.001, "USD"), "$0.00");
  assert.equal(currencyLabel("USD"), "US Dollar (USD)");
  assert.equal(moneyDigits("USD"), 2);
});

test("euros and Indian rupees use their own symbols", () => {
  assert.equal(formatMoney(1234.5, "EUR"), "€1,234.50");
  assert.equal(formatMoney(1234.5, "INR"), "₹1,234.50");
  assert.equal(currencyLabel("EUR"), "Euro (EUR)");
  assert.equal(currencyLabel("INR"), "Indian Rupee (INR)");
  // Dollar currencies other than USD are never shown as a bare "$".
  assert.equal(formatMoney(5, "CAD"), "CA$5.00");
});

test("Japanese yen has no decimals", () => {
  assert.equal(moneyDigits("JPY"), 0);
  assert.equal(formatMoney(1234.5, "JPY"), "¥1,235");
  assert.equal(formatMoney(1234.5, "JPY", { digits: 2 }), "¥1,234.50", "explicit digits win");
  assert.equal(currencyInfo("JPY").digits, 0);
});

test("quoted prices keep their precision (at least two decimals); other amounts use the currency's own", () => {
  // A Tokyo close quoted with a 0.5-yen tick is not rounded to whole yen.
  assert.equal(formatPrice(2845.5, "JPY"), "¥2,845.50");
  assert.equal(formatMoney(2845.5, "JPY"), "¥2,846");
  assert.equal(formatPrice(764.2000122070312, "USD"), "$764.20");
  assert.equal(formatPrice(122.7, "GBp"), "122.70p");
  // A currency with more decimals keeps them (KWD has 3).
  assert.equal(moneyDigits("KWD"), 3);
  assert.equal(formatPrice(12.3456, "KWD"), formatMoney(12.3456, "KWD"));
  assert.match(formatPrice(12.3456, "KWD"), /12\.346$/);
  assert.equal(formatPrice(2845.5, "JPY", { digits: 0 }), "¥2,846", "explicit digits win");
  assert.equal(formatPrice(19.5, null, { synthetic: true }), "19.50");
  assert.equal(formatPrice(null, "JPY"), NA);
  assert.equal(formatPrice(-1.5, "JPY", { signed: true }), `${MINUS}¥1.50`);
});

test("British pence (GBp) are shown as quoted, never as dollars or silently as pounds", () => {
  assert.equal(formatMoney(122.7, "GBp"), "122.70p");
  assert.equal(formatMoney(-12.5, "GBp", { digits: 1 }), `${MINUS}12.5p`);
  assert.equal(currencyLabel("GBp"), "British pence (1/100 of a pound)");
  assert.equal(currencyLabel("GBX"), "British pence (1/100 of a pound)");
  // "GBP" (pounds) and "GBp" (pence) differ only by case.
  assert.equal(formatMoney(122.7, "GBP"), "£122.70");
  assert.equal(isMinorUnitCurrency("GBp"), true);
  assert.equal(isMinorUnitCurrency("GBP"), false);
  const info = currencyInfo("GBp");
  assert.equal(info.kind, "minor");
  assert.equal(info.iso, "GBP");
  assert.equal(info.divisor, 100);
  assert.equal(info.needsExplanation, true);
  assert.equal(currencyInfo("USD").needsExplanation, false);
});

test("minor units convert to the major currency only on request, and say so", () => {
  const pounds = toMajorUnits(12270, "GBp");
  assert.equal(pounds.value, 122.7);
  assert.equal(pounds.currency, "GBP");
  assert.equal(pounds.converted, true);
  assert.equal(pounds.divisor, 100);
  assert.match(pounds.note ?? "", /British pence .* converted to pounds \(GBP\): 100 pence = 1 pound/);
  assert.equal(formatMoney(pounds.value, pounds.currency), "£122.70");
  assert.deepEqual(
    [toMajorUnits(500, "ZAc").currency, toMajorUnits(500, "ZAc").value, toMajorUnits(500, "ILA").currency, toMajorUnits(500, "ILA").value],
    ["ZAR", 5, "ILS", 5],
  );
  // Anything else is returned unchanged.
  assert.deepEqual(toMajorUnits(10, "USD"), { value: 10, currency: "USD", converted: false, divisor: 1, note: null });
  assert.deepEqual(toMajorUnits(null, "GBp").value, null);
  assert.equal(toMajorUnits(10, null).currency, null);
  assert.equal(formatMoney(12345, "ZAc"), "12,345.00c");
  assert.equal(currencyLabel("ZAc"), "South African cents (1/100 of a rand)");
});

test("an unknown code is written after the number, never guessed", () => {
  assert.equal(isIsoCurrency("XYZ"), false);
  assert.equal(formatMoney(1234.5, "XYZ"), `1,234.50${NBSP}XYZ`);
  assert.equal(formatMoney(-2, "XYZ"), `${MINUS}2.00${NBSP}XYZ`);
  assert.match(currencyLabel("XYZ"), /^XYZ \(currency code as reported by the data provider\)$/);
  assert.equal(currencyInfo("XYZ").needsExplanation, true);
  // Malformed codes are unknown too.
  assert.equal(formatMoney(3, "us$"), `3.00${NBSP}us$`);
});

test("missing values are n/a (never 0); synthetic runs are simulated price units", () => {
  for (const v of [null, undefined, Number.NaN, Number.POSITIVE_INFINITY, "12"]) assert.equal(formatMoney(v, "USD"), NA);
  assert.equal(formatMoney(null, null), NA);
  assert.equal(formatMoney(19.5, null, { synthetic: true }), "19.50");
  assert.equal(formatMoney(19.5, "USD", { synthetic: true }), "19.50", "synthetic wins over any code");
  assert.equal(currencyLabel(null, { synthetic: true }), SIMULATED_UNITS);
  assert.equal(SIMULATED_UNITS, "simulated price units");
  // A market run without a currency (older cached runs): a plain number and a plain note.
  assert.equal(formatMoney(19.5, null), "19.50");
  assert.equal(currencyLabel(null), UNKNOWN_UNITS);
  assert.equal(currencyLabel(""), UNKNOWN_UNITS);
});
