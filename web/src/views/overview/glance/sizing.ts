/**
 * The sizing calculator's arithmetic (pure; tested in web/tests/glance_sizing.test.ts).
 *
 * It restates the backtest's volatility-targeting rule for an account size the reader types in.
 * It is a mechanical rule output, never a recommendation, and it predicts nothing: the only
 * inputs are the run's volatility numbers (GlanceSizing, from src/reporting/glance.py) and the
 * three values the reader chooses.
 *
 * Definitions (the trader brief, same as glance.rule_weight / glance.position_example):
 *   weight     = min(target_vol / vol, max_weight)       no leverage: max_weight <= 1
 *                (no weight when vol is missing, not finite or not positive)
 *   notional   = weight * account
 *   shares     = floor(notional / last_close)            whole shares, rounded down
 *   daily move = notional * vol / sqrt(252)              about one standard deviation, one day
 *
 * `shares` absorbs binary rounding before the floor (see `floorShares`): 57 % of $10,000 at $100
 * is 57 shares, although 0.57 * 10000 / 100 is 56.99999999999999 in floating point.
 *
 * Currency (`accountUnit`): the account size and every amount are in the listing's MAJOR currency.
 * Prices quoted in a minor unit (GBp pence, ZAc cents, ILA agorot) are divided by 100 before the
 * share count (122.70p is £1.227), and the calculator states that conversion. Synthetic runs use
 * simulated price units; a market run whose currency was not reported uses the price's own units.
 *
 * A basic analysis has no tested model forecast (GlanceSizing.forecast_vol is null): only the
 * historical-volatility rule is shown (`visibleRules`).
 */
import type { AnalysisTier, GlanceSizing } from "../../../api/types.ts";
import { currencyInfo, formatMoney, toMajorUnits } from "../../../lib/money.ts";

/** Sessions per year (the annualisation convention of the whole pipeline). */
export const TRADING_DAYS_PER_YEAR = 252;

/** Account size the calculator starts from (a round example, not a suggestion). */
export const DEFAULT_ACCOUNT = 100_000;

/** Upper limits of the three inputs (they keep the numbers readable; no leverage). */
export const ACCOUNT_MAX = 1_000_000_000_000;
export const TARGET_VOL_MAX_PCT = 100;
export const MAX_WEIGHT_MAX_PCT = 100;

export type CalculatorField = "account" | "targetVolPct" | "maxWeightPct";

/** What the reader typed (kept as text so a half-typed value never jumps). */
export interface CalculatorInputs {
  account: string;
  targetVolPct: string;
  maxWeightPct: string;
}

export interface ParsedInputs {
  /** Account size in the account currency (null when invalid). */
  account: number | null;
  /** Target volatility as an annual decimal (10 % -> 0.1). */
  targetVol: number | null;
  /** Maximum weight as a decimal in (0, 1]. */
  maxWeight: number | null;
  /** Plain messages per invalid field. */
  errors: Partial<Record<CalculatorField, string>>;
}

export interface RuleResult {
  /** The volatility the rule divides by (annual decimal), or null when it is missing. */
  vol: number | null;
  /** min(target / vol, max weight), or null. */
  weight: number | null;
  /** True when target / vol was above the maximum weight, so the cap set the weight. */
  capped: boolean;
  notional: number | null;
  shares: number | null;
  dailyMove: number | null;
  /** Why the rule gives no numbers: "vol" (volatility missing) or "inputs" (an input is invalid). */
  missing: "vol" | "inputs" | null;
}

export interface CalculatorResult {
  parsed: ParsedInputs;
  /** The rule with the model's forecast (GlanceSizing.forecast_vol). */
  ml: RuleResult;
  /** The rule with recent historical volatility (GlanceSizing.hist_vol). */
  hist: RuleResult;
}

const finite = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);

/**
 * A number from what the reader typed: spaces, thousands separators, currency symbols ("$", "£",
 * "€", "¥", "₹" ...), "%" and "_" are ignored and a typographic minus counts as "-". Empty or
 * unreadable text gives null.
 */
export function parseNumber(text: string): number | null {
  const cleaned = text.replace(/[\s,_%\p{Sc}]/gu, "").replace(/−/g, "-");
  if (cleaned === "" || !/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(cleaned)) return null;
  const x = Number(cleaned);
  return Number.isFinite(x) ? x : null;
}

/** A percentage decimal as a short input value: 0.1 -> "10", 0.075 -> "7.5" (no binary noise). */
export function pctInputValue(decimal: number | null | undefined): string {
  if (!finite(decimal)) return "";
  return String(Number((decimal * 100).toFixed(6)));
}

/** The calculator's starting values: the run's backtest settings and the example account size. */
export function defaultInputs(sizing: Pick<GlanceSizing, "target_vol" | "max_weight">, account = DEFAULT_ACCOUNT): CalculatorInputs {
  return {
    account: String(account),
    targetVolPct: pctInputValue(sizing.target_vol),
    maxWeightPct: pctInputValue(Math.min(sizing.max_weight, 1)),
  };
}

/** Parse and check the three inputs; each invalid one gets a short plain message. */
export function parseInputs(inputs: CalculatorInputs): ParsedInputs {
  const errors: Partial<Record<CalculatorField, string>> = {};

  let account: number | null = null;
  const a = parseNumber(inputs.account);
  if (inputs.account.trim() === "") errors.account = "Type an account size.";
  else if (a === null) errors.account = "Use digits only, for example 100000.";
  else if (a <= 0) errors.account = "The account size must be above 0.";
  else if (a > ACCOUNT_MAX) errors.account = "Use an account size of at most 1,000,000,000,000.";
  else account = a;

  let targetVol: number | null = null;
  const t = parseNumber(inputs.targetVolPct);
  if (inputs.targetVolPct.trim() === "") errors.targetVolPct = "Type a target volatility in % a year.";
  else if (t === null) errors.targetVolPct = "Use a number of % a year, for example 10.";
  else if (t <= 0) errors.targetVolPct = "The target volatility must be above 0 % a year.";
  else if (t > TARGET_VOL_MAX_PCT) errors.targetVolPct = `Use at most ${TARGET_VOL_MAX_PCT} % a year.`;
  else targetVol = t / 100;

  let maxWeight: number | null = null;
  const m = parseNumber(inputs.maxWeightPct);
  if (inputs.maxWeightPct.trim() === "") errors.maxWeightPct = "Type a maximum weight in % of the account.";
  else if (m === null) errors.maxWeightPct = "Use a number of % of the account, for example 100.";
  else if (m <= 0) errors.maxWeightPct = "The maximum weight must be above 0 %.";
  else if (m > MAX_WEIGHT_MAX_PCT) errors.maxWeightPct = "The maximum weight is at most 100 % (no borrowing, no leverage).";
  else maxWeight = m / 100;

  return { account, targetVol, maxWeight, errors };
}

/**
 * The volatility-targeting weight min(target / vol, max weight). Null when `vol` is missing, not
 * finite or not positive (the backtest's "no signal"), or when the target or the cap is invalid.
 */
export function ruleWeight(targetVol: number | null, vol: number | null | undefined, maxWeight: number | null): number | null {
  if (!finite(targetVol) || targetVol <= 0) return null;
  if (!finite(maxWeight) || maxWeight <= 0 || maxWeight > 1) return null;
  if (!finite(vol) || vol <= 0) return null;
  return Math.min(targetVol / vol, maxWeight);
}

/** floor(x), tolerant of binary rounding just below a whole number (56.99999999999999 -> 57). */
export function floorShares(x: number): number {
  return Math.floor(x + 1e-9 * Math.max(1, Math.abs(x)));
}

/** What a weight means for an account (notional, whole shares, approximate one-sd daily move). */
export function positionExample(
  account: number | null,
  weight: number | null,
  lastClose: number | null | undefined,
  vol: number | null | undefined,
): { notional: number | null; shares: number | null; dailyMove: number | null } {
  const notional = finite(account) && finite(weight) ? weight * account : null;
  const shares = notional !== null && finite(lastClose) && lastClose > 0 ? floorShares(notional / lastClose) : null;
  const dailyMove = notional !== null && finite(vol) ? (notional * vol) / Math.sqrt(TRADING_DAYS_PER_YEAR) : null;
  return { notional, shares, dailyMove };
}

/** One rule's outputs for the parsed inputs. */
export function ruleResult(parsed: ParsedInputs, vol: number | null | undefined, lastClose: number | null | undefined): RuleResult {
  const v = finite(vol) && vol > 0 ? vol : null;
  const inputsOk = parsed.account !== null && parsed.targetVol !== null && parsed.maxWeight !== null;
  if (v === null || !inputsOk) {
    return { vol: v, weight: null, capped: false, notional: null, shares: null, dailyMove: null, missing: v === null ? "vol" : "inputs" };
  }
  const weight = ruleWeight(parsed.targetVol, v, parsed.maxWeight);
  const capped = weight !== null && parsed.targetVol !== null && parsed.maxWeight !== null && parsed.targetVol / v > parsed.maxWeight;
  const { notional, shares, dailyMove } = positionExample(parsed.account, weight, lastClose, v);
  return { vol: v, weight, capped, notional, shares, dailyMove, missing: null };
}

/**
 * Both rules side by side: the model's forecast and recent historical volatility.
 * `priceDivisor` converts the listing's price into the account currency (AccountUnit.priceDivisor:
 * 100 for pence, cents and agorot; 1 otherwise) before whole shares are counted.
 */
export function calculate(
  inputs: CalculatorInputs,
  sizing: Pick<GlanceSizing, "forecast_vol" | "hist_vol" | "last_close">,
  priceDivisor = 1,
): CalculatorResult {
  const parsed = parseInputs(inputs);
  const divisor = finite(priceDivisor) && priceDivisor > 0 ? priceDivisor : 1;
  const close = finite(sizing.last_close) ? sizing.last_close / divisor : null;
  return {
    parsed,
    ml: ruleResult(parsed, sizing.forecast_vol, close),
    hist: ruleResult(parsed, sizing.hist_vol, close),
  };
}

export type RuleKey = "ml" | "hist";

/**
 * The rules the calculator shows. A basic analysis has no tested model forecast, so only the
 * historical-volatility rule; a full or short-history analysis shows both side by side (a missing
 * model forecast there reads "No volatility available", as before).
 */
export function visibleRules(tier: AnalysisTier | null | undefined): RuleKey[] {
  return tier === "basic" ? ["hist"] : ["ml", "hist"];
}

// ---------------------------------------------------------------------------------------
// The account's currency
// ---------------------------------------------------------------------------------------

/** What the calculator's account size and amounts are measured in. */
export interface AccountUnit {
  /** Code the amounts are formatted with (the major ISO code for minor units); null: plain numbers. */
  currency: string | null;
  /** The listing's code as reported ("GBp"), or null. */
  listingCurrency: string | null;
  synthetic: boolean;
  /** Listing prices ÷ this = amounts in `currency` (100 for pence, cents and agorot). */
  priceDivisor: number;
  /** Symbol before the input ("$", "£", "¥", "€", "CA$"); null when the unit is written after it. */
  prefix: string | null;
  /** Words after the input ("CHF", "simulated price units"); "" when the prefix says it. */
  suffix: string;
  /** Plain words for the unit ("US Dollar (USD)", "British Pound (GBP)", "simulated price units"). */
  words: string;
  /** How the calculator's amounts relate to the quoted prices, or null when nothing needs saying. */
  note: string | null;
}

/** "$" for USD, "£" for GBP, "¥" for JPY, "CA$" for CAD; null when Intl's symbol is just the code. */
export function currencySymbol(iso: string): string | null {
  try {
    const parts = new Intl.NumberFormat("en-US", { style: "currency", currency: iso, currencyDisplay: "symbol" }).formatToParts(1);
    const symbol = parts.find((p) => p.type === "currency")?.value?.trim() ?? "";
    if (symbol === "" || /^[A-Z]{3}$/.test(symbol)) return null;
    return symbol;
  } catch {
    return null;
  }
}

export const NO_CURRENCY_NOTE =
  "The data provider did not report this listing's currency, so amounts here are in the same units as its price.";

/**
 * The calculator's account unit for a listing currency (GlanceView.currency, the provider's code):
 * - ISO code: that currency ("USD" -> "$", "JPY" -> "¥", "CHF" written after the number);
 * - minor unit: the major currency, prices ÷ 100, with the conversion stated
 *   ("GBp" -> "£": "Prices are quoted in British pence ...; amounts here are converted to pounds");
 * - an unknown code: that code after the number, no conversion;
 * - synthetic data: simulated price units; no currency reported: the price's own units.
 */
export function accountUnit(listingCurrency: string | null | undefined, synthetic: boolean): AccountUnit {
  const code = typeof listingCurrency === "string" && listingCurrency.trim() !== "" ? listingCurrency.trim() : null;
  const info = currencyInfo(code, synthetic);
  const base = { listingCurrency: code, synthetic };
  switch (info.kind) {
    case "synthetic":
      return { ...base, currency: null, priceDivisor: 1, prefix: null, suffix: "simulated price units", words: info.label, note: null };
    case "none":
      return { ...base, currency: null, priceDivisor: 1, prefix: null, suffix: "price units", words: "price units", note: NO_CURRENCY_NOTE };
    case "minor": {
      const major = toMajorUnits(1, code);
      const iso = major.currency ?? info.iso ?? "";
      const symbol = currencySymbol(iso);
      return {
        ...base,
        currency: iso,
        priceDivisor: major.divisor,
        prefix: symbol,
        suffix: symbol ? "" : iso,
        words: currencyInfo(iso).label,
        note: major.note,
      };
    }
    case "iso": {
      const symbol = currencySymbol(info.iso ?? code ?? "");
      return { ...base, currency: info.iso, priceDivisor: 1, prefix: symbol, suffix: symbol ? "" : (info.iso ?? ""), words: info.label, note: null };
    }
    default:
      return { ...base, currency: code, priceDivisor: 1, prefix: null, suffix: code ?? "", words: info.label, note: null };
  }
}

/** The listing's last close in the account unit ("£1.23" for 122.70p), or null when nothing is converted. */
export function convertedClose(lastClose: number | null | undefined, unit: AccountUnit): string | null {
  if (unit.priceDivisor === 1 || !finite(lastClose) || unit.currency === null) return null;
  return formatMoney(lastClose / unit.priceDivisor, unit.currency);
}

/** True when the inputs are the run's own settings (then the backend's sentences describe them). */
export function isDefaultSetting(parsed: ParsedInputs, sizing: Pick<GlanceSizing, "target_vol" | "max_weight">): boolean {
  if (parsed.targetVol === null || parsed.maxWeight === null) return false;
  return Math.abs(parsed.targetVol - sizing.target_vol) < 1e-9 && Math.abs(parsed.maxWeight - Math.min(sizing.max_weight, 1)) < 1e-9;
}
