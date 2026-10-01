/**
 * Money in the listing's own currency. Pure functions (no DOM, no React), runnable under
 * `node --test` (tests/money.test.ts).
 *
 * The API passes the data provider's currency code unchanged (StatusStrip.currency,
 * GlanceView.currency, WatchlistRow.currency, TickerSearchResult.currency): ISO 4217 codes such as
 * "USD", "EUR", "JPY", "INR", and three MINOR-UNIT codes Yahoo Finance uses for prices quoted in
 * 1/100 of the currency: "GBp" (British pence), "ZAc" (South African cents) and "ILA" (Israeli
 * agorot). Synthetic runs have no currency (null): their prices are simulated price units.
 *
 * Rules
 * - ISO codes use Intl.NumberFormat (en-US, currency symbol that is never ambiguous: "$" only for
 *   USD, "CA$", "A$", "HK$" ...) with the currency's own decimals (JPY 0, USD 2, KWD 3).
 * - Minor units are shown as quoted, with a suffix: 122.7 GBp -> "122.70p", never "$122.70" and
 *   never silently converted. `toMajorUnits` converts explicitly (GBp -> GBP / 100) when a
 *   calculation needs the major currency, and says so in its `note`.
 * - A code Intl does not know is shown after the number ("1,234.50 XYZ"), never guessed.
 * - Synthetic / missing currency: a plain number; `currencyLabel` names the unit
 *   ("simulated price units").
 * - Missing values show as "n/a", never 0. Negative values use the true minus sign U+2212, and
 *   `signed` adds an explicit "+" (the caller adds the direction icon, as with lib/format.ts).
 * - Quoted prices (last close) use `formatPrice`: at least two decimals in every currency, so a
 *   Tokyo close of 2,845.5 yen reads "¥2,845.50", never "¥2,846". Other amounts (moves, account
 *   sizes) use `formatMoney` with the currency's own decimals.
 */

export const NA = "n/a";
export const MINUS = "−";
/** No-break space between a number and a currency code written after it. */
export const NBSP = " ";

/** Unit words for synthetic runs (their prices are simulated, not money). */
export const SIMULATED_UNITS = "simulated price units";
/** Unit words when a market run reports no currency (older cached runs). */
export const UNKNOWN_UNITS = "price units (currency not reported by the data provider)";

interface MinorUnit {
  /** ISO 4217 code of the major currency. */
  iso: string;
  /** Suffix after the number, as the quote is usually written ("122.70p"). */
  suffix: string;
  /** Plain words, used in tooltips and unit lines. */
  label: string;
  /** Plural of the minor unit and singular of the major unit, for conversion notes. */
  minorPlural: string;
  major: string;
}

/**
 * Minor-unit codes (exact case: "GBp" is pence, "GBP" is pounds). "GBX" is the other common
 * spelling of pence.
 */
const MINOR_UNITS: Readonly<Record<string, MinorUnit>> = {
  GBp: { iso: "GBP", suffix: "p", label: "British pence (1/100 of a pound)", minorPlural: "pence", major: "pound" },
  GBX: { iso: "GBP", suffix: "p", label: "British pence (1/100 of a pound)", minorPlural: "pence", major: "pound" },
  ZAc: { iso: "ZAR", suffix: "c", label: "South African cents (1/100 of a rand)", minorPlural: "cents", major: "rand" },
  ILA: { iso: "ILS", suffix: `${NBSP}ag.`, label: "Israeli agorot (1/100 of a shekel)", minorPlural: "agorot", major: "shekel" },
};

export type CurrencyKind = "iso" | "minor" | "unknown" | "synthetic" | "none";

export interface CurrencyInfo {
  /** The code as the provider reported it (trimmed), or null. */
  code: string | null;
  kind: CurrencyKind;
  /** ISO 4217 code of the (major) currency, or null for unknown / synthetic / missing. */
  iso: string | null;
  /** 100 for minor-unit codes (value / divisor = amount in `iso`), 1 otherwise. */
  divisor: number;
  /** Default decimals (the currency's own; 2 for minor units and plain numbers). */
  digits: number;
  /** Plain words: "US Dollar (USD)", "British pence (1/100 of a pound)", "simulated price units". */
  label: string;
  /** Short unit text for tight spaces: "USD", "GBp", "units". */
  short: string;
  /** The reader should be told what the unit is (minor units, unknown codes, synthetic, missing). */
  needsExplanation: boolean;
}

export interface MoneyOptions {
  /** Decimals; default: the currency's own (JPY 0, USD 2; 2 for minor units and plain numbers). */
  digits?: number | null;
  /** Gains / losses: explicit "+" for positive values. */
  signed?: boolean;
  /** The value comes from synthetic demo data (no currency: simulated price units). */
  synthetic?: boolean;
}

function toFinite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function clampDigits(digits: number | null | undefined, fallback: number): number {
  if (digits === null || digits === undefined || !Number.isFinite(digits)) return fallback;
  return Math.min(Math.max(Math.round(digits), 0), 10);
}

let supported: ReadonlySet<string> | null | undefined;
/** ISO codes the runtime's Intl knows (null when Intl cannot list them). */
function supportedCurrencies(): ReadonlySet<string> | null {
  if (supported !== undefined) return supported;
  try {
    const list = (Intl as unknown as { supportedValuesOf?: (key: string) => string[] }).supportedValuesOf?.("currency");
    supported = list ? new Set(list) : null;
  } catch {
    supported = null;
  }
  return supported;
}

/** True for a three-letter upper-case code Intl can format as a currency. */
export function isIsoCurrency(code: string | null | undefined): code is string {
  if (typeof code !== "string" || !/^[A-Z]{3}$/.test(code)) return false;
  const list = supportedCurrencies();
  if (list) return list.has(code);
  try {
    new Intl.NumberFormat("en-US", { style: "currency", currency: code });
    return true;
  } catch {
    return false;
  }
}

/** True for the minor-unit codes (GBp / GBX, ZAc, ILA). */
export function isMinorUnitCurrency(code: string | null | undefined): boolean {
  return typeof code === "string" && Object.prototype.hasOwnProperty.call(MINOR_UNITS, code.trim());
}

const currencyFormatters = new Map<string, Intl.NumberFormat>();
function currencyFormat(iso: string, digits: number): Intl.NumberFormat {
  const key = `${iso}:${digits}`;
  let nf = currencyFormatters.get(key);
  if (nf === undefined) {
    nf = new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: iso,
      currencyDisplay: "symbol",
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
    currencyFormatters.set(key, nf);
  }
  return nf;
}

const plainFormatters = new Map<number, Intl.NumberFormat>();
function plainFormat(digits: number): Intl.NumberFormat {
  let nf = plainFormatters.get(digits);
  if (nf === undefined) {
    nf = new Intl.NumberFormat("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: true });
    plainFormatters.set(digits, nf);
  }
  return nf;
}

/** The currency's own decimals (USD 2, JPY 0, KWD 3); 2 when unknown. */
export function moneyDigits(currency: string | null | undefined): number {
  const code = typeof currency === "string" ? currency.trim() : "";
  if (isIsoCurrency(code)) {
    try {
      return new Intl.NumberFormat("en-US", { style: "currency", currency: code }).resolvedOptions().maximumFractionDigits ?? 2;
    } catch {
      return 2;
    }
  }
  return 2;
}

function isoName(iso: string): string {
  try {
    const names = new Intl.DisplayNames(["en"], { type: "currency" });
    const name = names.of(iso);
    return name && name !== iso ? `${name} (${iso})` : iso;
  } catch {
    return iso;
  }
}

/** Everything the UI needs to know about a currency code (see CurrencyInfo). */
export function currencyInfo(currency: string | null | undefined, synthetic = false): CurrencyInfo {
  const code = typeof currency === "string" && currency.trim() !== "" ? currency.trim() : null;
  if (synthetic) {
    return { code, kind: "synthetic", iso: null, divisor: 1, digits: 2, label: SIMULATED_UNITS, short: "units", needsExplanation: true };
  }
  if (code === null) {
    return { code: null, kind: "none", iso: null, divisor: 1, digits: 2, label: UNKNOWN_UNITS, short: "units", needsExplanation: true };
  }
  const minor = MINOR_UNITS[code];
  if (minor) {
    return { code, kind: "minor", iso: minor.iso, divisor: 100, digits: 2, label: minor.label, short: code, needsExplanation: true };
  }
  if (isIsoCurrency(code)) {
    return { code, kind: "iso", iso: code, divisor: 1, digits: moneyDigits(code), label: isoName(code), short: code, needsExplanation: false };
  }
  return {
    code,
    kind: "unknown",
    iso: null,
    divisor: 1,
    digits: 2,
    label: `${code} (currency code as reported by the data provider)`,
    short: code,
    needsExplanation: true,
  };
}

/**
 * Plain words for the unit of a price or amount: "US Dollar (USD)", "British pence (1/100 of a
 * pound)", "simulated price units" (synthetic), or a note that the currency was not reported.
 */
export function currencyLabel(currency: string | null | undefined, options: { synthetic?: boolean } = {}): string {
  return currencyInfo(currency, options.synthetic === true).label;
}

/**
 * Format money in its listing currency.
 *   formatMoney(1234.5, "USD")   -> "$1,234.50"
 *   formatMoney(1234.5, "JPY")   -> "¥1,235"          (the currency's own decimals)
 *   formatMoney(122.7, "GBp")    -> "122.70p"          (pence as quoted; see toMajorUnits)
 *   formatMoney(1234.5, "XYZ")   -> "1,234.50 XYZ"     (unknown code after the number)
 *   formatMoney(19.5, null, { synthetic: true }) -> "19.50" (simulated price units)
 *   formatMoney(null, "USD")     -> "n/a"
 */
export function formatMoney(value: unknown, currency: string | null | undefined, options: MoneyOptions = {}): string {
  const x = toFinite(value);
  if (x === null) return NA;
  const info = currencyInfo(currency, options.synthetic === true);
  const digits = clampDigits(options.digits, info.digits);
  const magnitude = Math.abs(x);
  let body: string;
  if (info.kind === "iso" && info.iso) body = currencyFormat(info.iso, digits).format(magnitude);
  else if (info.kind === "minor") body = plainFormat(digits).format(magnitude) + (MINOR_UNITS[info.code ?? ""]?.suffix ?? "");
  else if (info.kind === "unknown") body = `${plainFormat(digits).format(magnitude)}${NBSP}${info.code}`;
  else body = plainFormat(digits).format(magnitude);
  // A value that rounds to zero carries no sign ("$0.00", not "−$0.00").
  const rounded = Number(magnitude.toFixed(digits));
  if (rounded === 0) return body;
  if (x < 0) return MINUS + body;
  if (options.signed === true && x > 0) return "+" + body;
  return body;
}

/**
 * A quoted PRICE (a last close, a trade price) in its listing currency, keeping the quote's
 * precision: at least two decimals, more when the currency has more (KWD 3). Prices are never
 * rounded to the currency's minor unit, because exchanges quote finer ticks than that (Tokyo quotes
 * 0.5-yen and 0.1-yen ticks, and adjusted closes carry decimals in any currency):
 *   formatPrice(2845.5, "JPY")  -> "¥2,845.50"   (formatMoney gives "¥2,846")
 *   formatPrice(122.7, "GBp")   -> "122.70p"
 *   formatPrice(764.2, "USD")   -> "$764.20"
 * Amounts that are not quotes (moves, account sizes, notionals, costs) keep `formatMoney` and the
 * currency's own decimals. `digits` still overrides.
 */
export function formatPrice(value: unknown, currency: string | null | undefined, options: MoneyOptions = {}): string {
  return formatMoney(value, currency, { ...options, digits: options.digits ?? Math.max(moneyDigits(currency), 2) });
}

export interface MajorAmount {
  /** The amount in the major currency (null when the input was missing). */
  value: number | null;
  /** Currency of `value`: the major ISO code for minor units, otherwise the input code unchanged. */
  currency: string | null;
  /** True when a minor-unit value was divided by `divisor`. */
  converted: boolean;
  divisor: number;
  /** Plain sentence stating the conversion (null when nothing was converted). */
  note: string | null;
}

/**
 * Convert a minor-unit amount to the major currency (GBp -> GBP / 100, ZAc -> ZAR / 100,
 * ILA -> ILS / 100) for calculations that need the major unit (e.g. an account size in pounds).
 * Any other code is returned unchanged with converted = false.
 */
export function toMajorUnits(value: unknown, currency: string | null | undefined): MajorAmount {
  const x = toFinite(value);
  const code = typeof currency === "string" && currency.trim() !== "" ? currency.trim() : null;
  const minor = code ? MINOR_UNITS[code] : undefined;
  if (!minor) return { value: x, currency: code, converted: false, divisor: 1, note: null };
  return {
    value: x === null ? null : x / 100,
    currency: minor.iso,
    converted: true,
    divisor: 100,
    note: `Prices are quoted in ${minor.label}; amounts here are converted to ${minor.major}s (${minor.iso}): 100 ${minor.minorPlural} = 1 ${minor.major}.`,
  };
}
