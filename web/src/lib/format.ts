/**
 * Display formatters. Pure functions (no DOM, no React), runnable under `node --test`.
 *
 * Rules
 * - The API sends full-precision numbers; rounding happens here, for display only.
 * - Missing values (null, NaN, +/-inf) show as "n/a"; never as 0.
 * - Negative numbers use the true minus sign U+2212. `signed` values (gains/losses) always carry
 *   an explicit "+" or minus sign AND a direction (`up` / `down`) that components render as an
 *   icon, so direction is never shown by colour alone.
 * - Units follow the value after a narrow no-break space ("12.34 %", "5.0 bps").
 */
import type { Cell, Column, ColumnKind } from "../api/types.ts";

export const NA = "n/a";
export const MINUS = "−";
/** Narrow no-break space between a number and its unit. */
export const UNIT_SPACE = " ";

export type Direction = "up" | "down" | "none";

export interface Formatted {
  /** Display text (sign included). */
  text: string;
  /** Sign direction of a numeric value (`none` for zero, text and missing values). */
  direction: Direction;
  /** "▲" / "▼" for signed non-zero values, otherwise "". Components render it as an icon. */
  glyph: string;
  /** True when the value is missing and `text` is "n/a". */
  missing: boolean;
  /** True when the cell held a number (right-align it). */
  numeric: boolean;
}

export interface FormatOptions {
  digits?: number | null;
  signed?: boolean;
}

/** Default decimals per column kind (a column's `digits` overrides it). */
export const DEFAULT_DIGITS: Readonly<Record<ColumnKind, number>> = {
  text: 0,
  int: 0,
  number: 2,
  fraction_pct: 2,
  percent_value: 1,
  vol: 1,
  bps: 1,
  currency: 0,
  date: 0,
  bool: 0,
  pvalue: 3,
};

/** A finite number, or null (NaN, +/-inf, non-numbers). */
export function toFiniteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

const formatters = new Map<string, Intl.NumberFormat>();
function numberFormat(digits: number, grouping: boolean): Intl.NumberFormat {
  const key = `${digits}:${grouping ? 1 : 0}`;
  let nf = formatters.get(key);
  if (nf === undefined) {
    nf = new Intl.NumberFormat("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
      useGrouping: grouping,
    });
    formatters.set(key, nf);
  }
  return nf;
}

function clampDigits(digits: number | null | undefined, fallback: number): number {
  if (digits === null || digits === undefined || !Number.isFinite(digits)) return fallback;
  return Math.min(Math.max(Math.round(digits), 0), 10);
}

/** Magnitude with fixed decimals and thousands separators (no sign). */
function magnitude(x: number, digits: number, grouping = true): string {
  return numberFormat(digits, grouping).format(Math.abs(x));
}

function withSign(x: number, body: string, signed: boolean): string {
  if (x < 0) return MINUS + body;
  if (signed && x > 0) return "+" + body;
  return body;
}

export function direction(x: number | null): Direction {
  if (x === null || x === 0) return "none";
  return x > 0 ? "up" : "down";
}

export function fmtNumber(value: unknown, digits = 2, signed = false): string {
  const x = toFiniteNumber(value);
  return x === null ? NA : withSign(x, magnitude(x, clampDigits(digits, 2)), signed);
}

export function fmtInt(value: unknown, signed = false): string {
  const x = toFiniteNumber(value);
  if (x === null) return NA;
  const r = Math.round(x);
  return withSign(r, magnitude(r, 0), signed);
}

/** 0.1234 -> "12.34 %" (a fraction shown as a percentage). */
export function fmtFractionPct(value: unknown, digits = 2, signed = false): string {
  const x = toFiniteNumber(value);
  return x === null ? NA : withSign(x, magnitude(x * 100, clampDigits(digits, 2)) + UNIT_SPACE + "%", signed);
}

/** 25.8 -> "25.8 %" (the value is already in percent units). */
export function fmtPercentValue(value: unknown, digits = 1, signed = false): string {
  const x = toFiniteNumber(value);
  return x === null ? NA : withSign(x, magnitude(x, clampDigits(digits, 1)) + UNIT_SPACE + "%", signed);
}

/** Annualised volatility decimal -> percentage: 0.2 -> "20.0 %". */
export function fmtVol(value: unknown, digits = 1): string {
  return fmtFractionPct(value, clampDigits(digits, 1), false);
}

export function fmtBps(value: unknown, digits = 1, signed = false): string {
  const x = toFiniteNumber(value);
  return x === null ? NA : withSign(x, magnitude(x, clampDigits(digits, 1)) + UNIT_SPACE + "bps", signed);
}

/**
 * Money, US dollars, 0 decimals by default: -1234.5 -> "−$1,235". Only for amounts known to be in
 * US dollars: prices and amounts of a listing use lib/money.ts `formatMoney(value, currency)`
 * (the listing's own currency, pence as quoted, simulated price units on synthetic runs).
 */
export function fmtCurrency(value: unknown, digits = 0, signed = false): string {
  const x = toFiniteNumber(value);
  return x === null ? NA : withSign(x, "$" + magnitude(x, clampDigits(digits, 0)), signed);
}

/** p-value: < 0.001 shown as "< 0.001", otherwise 3 decimals. */
export function fmtPValue(value: unknown, digits = 3): string {
  const x = toFiniteNumber(value);
  if (x === null) return NA;
  if (x < 0.001) return "<" + UNIT_SPACE + "0.001";
  // Near the 0.05 verdict threshold, add decimals until the side of the threshold is visible
  // (0.0497 rather than "0.050", which would read as not below 0.05).
  let d = clampDigits(digits, 3);
  while (d < 6 && x !== 0.05 && Number(x.toFixed(d)) === 0.05) d += 1;
  return magnitude(x, d, false);
}

export function fmtBool(value: unknown): string {
  if (value === true) return "yes";
  if (value === false) return "no";
  return value === null || value === undefined ? NA : String(value);
}

const ISO_DATE = /^(\d{4}-\d{2}-\d{2})/;

/** ISO date "YYYY-MM-DD" (a timestamp is cut to its date part); "n/a" when missing. */
export function fmtDate(value: unknown): string {
  if (value === null || value === undefined) return NA;
  const text = String(value).trim();
  if (text === "" || /^(nat|nan|none|null)$/i.test(text)) return NA;
  const m = ISO_DATE.exec(text);
  return m && m[1] !== undefined ? m[1] : text;
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : String(n);
}

/** ISO-8601 timestamp -> "2026-09-30 01:36 UTC"; unparseable text is returned unchanged. */
export function fmtDateTimeUtc(value: unknown): string {
  if (value === null || value === undefined) return NA;
  const text = String(value).trim();
  if (text === "") return NA;
  const hasZone = /(Z|[+-]\d{2}:?\d{2})$/i.test(text);
  const date = new Date(hasZone || !/T/.test(text) ? text : `${text}Z`);
  if (Number.isNaN(date.getTime())) return text;
  return (
    `${date.getUTCFullYear()}-${pad2(date.getUTCMonth() + 1)}-${pad2(date.getUTCDate())} ` +
    `${pad2(date.getUTCHours())}:${pad2(date.getUTCMinutes())} UTC`
  );
}

/** Seconds -> "4.2 s" / "2 min 05 s". */
export function fmtDuration(seconds: unknown): string {
  const x = toFiniteNumber(seconds);
  if (x === null) return NA;
  if (x < 60) return `${magnitude(x, 1)}${UNIT_SPACE}s`;
  const m = Math.floor(x / 60);
  const s = Math.round(x - m * 60);
  return `${m}${UNIT_SPACE}min ${pad2(s)}${UNIT_SPACE}s`;
}

function missing(text = NA): Formatted {
  return { text, direction: "none", glyph: "", missing: true, numeric: false };
}

function glyphFor(dir: Direction, signed: boolean): string {
  if (!signed) return "";
  return dir === "up" ? "▲" : dir === "down" ? "▼" : "";
}

/** Format one value of a numeric kind (the value is known to be finite). */
function formatNumber(x: number, kind: ColumnKind, digits: number, signed: boolean): string {
  switch (kind) {
    case "int":
      return fmtInt(x, signed);
    case "fraction_pct":
      return fmtFractionPct(x, digits, signed);
    case "percent_value":
      return fmtPercentValue(x, digits, signed);
    case "vol":
      return signed ? fmtFractionPct(x, digits, true) : fmtVol(x, digits);
    case "bps":
      return fmtBps(x, digits, signed);
    case "currency":
      return fmtCurrency(x, digits, signed);
    case "pvalue":
      return fmtPValue(x, digits);
    case "number":
    case "text":
    case "date":
    case "bool":
      return fmtNumber(x, digits, signed);
  }
}

/**
 * Format a value by its kind. Strings in numeric columns (e.g. a backend "n/a") are passed
 * through unchanged; booleans become yes / no.
 */
export function formatValue(value: Cell | undefined, kind: ColumnKind, options: FormatOptions = {}): Formatted {
  const signed = options.signed === true;
  const digits = clampDigits(options.digits, DEFAULT_DIGITS[kind]);
  if (value === null || value === undefined) return missing();
  if (typeof value === "boolean") {
    return { text: fmtBool(value), direction: "none", glyph: "", missing: false, numeric: false };
  }
  if (typeof value === "string") {
    const text = kind === "date" ? fmtDate(value) : value;
    const isNa = text.trim() === "" || text.trim().toLowerCase() === NA;
    return isNa ? missing() : { text, direction: "none", glyph: "", missing: false, numeric: false };
  }
  const x = toFiniteNumber(value);
  if (x === null) return missing();
  if (kind === "bool") return { text: fmtBool(x !== 0), direction: "none", glyph: "", missing: false, numeric: false };
  if (kind === "date" || kind === "text") {
    return { text: String(value), direction: "none", glyph: "", missing: false, numeric: kind === "text" };
  }
  const dir = kind === "pvalue" ? "none" : direction(x);
  return {
    text: formatNumber(x, kind, digits, signed),
    direction: dir,
    glyph: glyphFor(dir, signed),
    missing: false,
    numeric: true,
  };
}

/** Format a table cell by its column (kind, digits, signed). */
export function formatCell(value: Cell | undefined, column: Pick<Column, "kind" | "digits" | "signed">): Formatted {
  return formatValue(value, column.kind, { digits: column.digits ?? null, signed: column.signed === true });
}

/** Direction implied by a display string's leading sign ("+1.2%" -> up, "−0.4%" / "-0.4%" -> down). */
export function directionOfText(text: string): Direction {
  const t = text.trim();
  if (t.startsWith("+")) return "up";
  if (t.startsWith("-") || t.startsWith(MINUS)) return /^[-−]\s*0(\.0+)?\s*%?$/.test(t) ? "none" : "down";
  return "none";
}

/** Numeric sort key of a cell (null for missing / non-numeric). */
export function sortKey(value: Cell | undefined): number | string | null {
  if (value === null || value === undefined) return null;
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (typeof value === "boolean") return value ? 1 : 0;
  const t = value.trim();
  return t === "" || t.toLowerCase() === NA ? null : t.toLowerCase();
}

/** Compare two cells for sorting; missing values always sort last. */
export function compareCells(a: Cell | undefined, b: Cell | undefined, dir: "asc" | "desc"): number {
  const ka = sortKey(a);
  const kb = sortKey(b);
  if (ka === null && kb === null) return 0;
  if (ka === null) return 1;
  if (kb === null) return -1;
  let cmp: number;
  if (typeof ka === "number" && typeof kb === "number") cmp = ka - kb;
  else cmp = String(ka).localeCompare(String(kb), "en", { numeric: true });
  return dir === "asc" ? cmp : -cmp;
}
