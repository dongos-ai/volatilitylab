// Run with: npm test  (node --test with built-in TypeScript type stripping; no extra packages)
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  MINUS,
  NA,
  UNIT_SPACE,
  compareCells,
  directionOfText,
  fmtBps,
  fmtCurrency,
  fmtDate,
  fmtDateTimeUtc,
  fmtFractionPct,
  fmtInt,
  fmtNumber,
  fmtPValue,
  fmtPercentValue,
  fmtVol,
  formatCell,
  formatValue,
} from "../src/lib/format.ts";

const pct = (s: string): string => s.replace(" %", `${UNIT_SPACE}%`);

test("missing values are n/a, never zero", () => {
  for (const v of [null, undefined, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    assert.equal(formatValue(v as never, "number").text, NA);
    assert.equal(formatValue(v as never, "number").missing, true);
  }
  assert.equal(fmtVol(null), NA);
  assert.equal(formatValue("n/a", "vol").missing, true);
});

test("numbers, integers and currency", () => {
  assert.equal(fmtNumber(1234.567), "1,234.57");
  assert.equal(fmtNumber(-0.5, 1), `${MINUS}0.5`);
  assert.equal(fmtInt(1234567.4), "1,234,567");
  assert.equal(fmtCurrency(-1234.5), `${MINUS}$1,235`);
  assert.equal(fmtCurrency(1000, 0, true), "+$1,000");
});

test("percentages and volatility", () => {
  assert.equal(fmtFractionPct(0.1234), pct("12.34 %"));
  assert.equal(fmtPercentValue(25.8), pct("25.8 %"));
  assert.equal(fmtVol(0.2), pct("20.0 %"));
  assert.equal(fmtVol(0.18765, 2), pct("18.77 %"));
  assert.equal(fmtBps(5), `5.0${UNIT_SPACE}bps`);
});

test("signed values carry an explicit sign and a direction glyph", () => {
  const up = formatCell(0.0123, { kind: "fraction_pct", signed: true, digits: 1 });
  assert.equal(up.text, pct("+1.2 %"));
  assert.equal(up.direction, "up");
  assert.equal(up.glyph, "▲");
  const down = formatCell(-0.0123, { kind: "fraction_pct", signed: true, digits: 1 });
  assert.equal(down.text, pct(`${MINUS}1.2 %`));
  assert.equal(down.direction, "down");
  assert.equal(down.glyph, "▼");
  const zero = formatCell(0, { kind: "number", signed: true });
  assert.equal(zero.text, "0.00");
  assert.equal(zero.direction, "none");
  assert.equal(zero.glyph, "");
  // Unsigned negative values still show the minus sign, but no glyph.
  const plain = formatCell(-3, { kind: "number" });
  assert.equal(plain.text, `${MINUS}3.00`);
  assert.equal(plain.glyph, "");
});

test("p-values", () => {
  assert.equal(fmtPValue(0.0004), `<${UNIT_SPACE}0.001`);
  assert.equal(fmtPValue(0.0412), "0.041");
  // near the 0.05 verdict threshold the side of the threshold must be visible
  assert.equal(fmtPValue(0.0497), "0.0497");
  assert.equal(fmtPValue(0.0503), "0.0503");
  assert.equal(fmtPValue(0.05), "0.050");
  assert.equal(formatCell(0.5, { kind: "pvalue" }).direction, "none");
});

test("dates and timestamps", () => {
  assert.equal(fmtDate("2024-08-15"), "2024-08-15");
  assert.equal(fmtDate("2024-08-15T00:00:00"), "2024-08-15");
  assert.equal(fmtDate(null), NA);
  assert.equal(fmtDate("NaT"), NA);
  assert.equal(fmtDateTimeUtc("2026-09-30T01:36:42+00:00"), "2026-09-30 01:36 UTC");
  assert.equal(fmtDateTimeUtc("2026-09-30T03:36:42+02:00"), "2026-09-30 01:36 UTC");
  assert.equal(fmtDateTimeUtc("not a date"), "not a date");
});

test("booleans and strings pass through", () => {
  assert.equal(formatCell(true, { kind: "bool" }).text, "yes");
  assert.equal(formatCell(false, { kind: "text" }).text, "no");
  assert.equal(formatCell("already formatted", { kind: "number" }).text, "already formatted");
});

test("direction of display strings", () => {
  assert.equal(directionOfText("+1.2%"), "up");
  assert.equal(directionOfText("-0.4%"), "down");
  assert.equal(directionOfText(`${MINUS}0.4%`), "down");
  assert.equal(directionOfText("12.3% lower QLIKE"), "none");
});

test("sorting keeps missing values last", () => {
  const values = [3, null, -1, 2];
  assert.deepEqual([...values].sort((a, b) => compareCells(a, b, "asc")), [-1, 2, 3, null]);
  assert.deepEqual([...values].sort((a, b) => compareCells(a, b, "desc")), [3, 2, -1, null]);
});
