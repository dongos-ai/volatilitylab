/**
 * Pure helpers and fixed wording of the "At a glance" block (tested in web/tests/glance_*.test.ts).
 *
 * No number is computed here from market data: every value comes from GET /api/runs/{id}/glance
 * (src/reporting/glance.py). These helpers only place values on the percentile bar, choose icons
 * and words for them, format them, and shorten the grouped warnings for Simple mode.
 *
 * Decision support, never a trade signal: `findTradingInstructions` ports the backend's
 * BANNED_PHRASES check so the tests can hold every fixed string of this block to the same rule.
 *
 * Analysis tiers (web/src/api/types.ts AnalysisTier): a full or short-history analysis has a
 * tested ML forecast; a basic analysis has none, so its outlook is the simple EWMA estimate
 * (GlanceOutlook.source "ewma") and every word here says "simple estimate", never "forecast".
 * Money is in the listing currency (lib/money.ts), never "$" for a non-USD listing.
 */
import type { AnalysisTier, EvidenceGrade, GlanceView, VolLevel, WarningGroup } from "../../../api/types.ts";
import { NA, UNIT_SPACE, fmtFractionPct, fmtNumber, toFiniteNumber } from "../../../lib/format.ts";
import { currencyInfo, formatMoney, formatPrice } from "../../../lib/money.ts";
import { BASIC_TIER_CAVEAT, SHORT_TIER_CAVEAT, isTier } from "../../../lib/tier.ts";

// ---------------------------------------------------------------------------------------
// Volatility level and the percentile bar
// ---------------------------------------------------------------------------------------

export interface LevelBand {
  level: VolLevel;
  /** Percentile range [from, to) within the stock's own history of 20-day volatility. */
  from: number;
  to: number;
  label: string;
  /** Short tick label under the bar. */
  short: string;
}

/** The brief's level thresholds (glance.classify_vol_level): <25 low, 25-75 normal, 75-90 elevated, >=90 high. */
export const LEVEL_BANDS: readonly LevelBand[] = [
  { level: "low", from: 0, to: 25, label: "Lower than usual", short: "Lower" },
  { level: "normal", from: 25, to: 75, label: "About normal", short: "Normal" },
  { level: "elevated", from: 75, to: 90, label: "Higher than usual", short: "Higher" },
  { level: "high", from: 90, to: 100, label: "Much higher than usual", short: "Much higher" },
];

/** Tick positions under the bar (the thresholds plus both ends). */
export const LEVEL_TICKS: readonly number[] = [0, 25, 75, 90, 100];

/** The level band a percentile falls in (same thresholds as the backend), or null when missing. */
export function levelForPercentile(p: number | null | undefined): LevelBand | null {
  const x = toFiniteNumber(p);
  if (x === null) return null;
  if (x < 25) return LEVEL_BANDS[0] ?? null;
  if (x < 75) return LEVEL_BANDS[1] ?? null;
  if (x < 90) return LEVEL_BANDS[2] ?? null;
  return LEVEL_BANDS[3] ?? null;
}

/** Position of a percentile on the bar, 0..100 (clamped), or null when missing. */
export function barPosition(p: number | null | undefined): number | null {
  const x = toFiniteNumber(p);
  if (x === null) return null;
  return Math.min(100, Math.max(0, x));
}

/**
 * "48 %" for a percentile of 48.9: rounded DOWN, like the backend's sentences, so the text never
 * crosses a level threshold (74.6 reads "74 %", still "About normal").
 */
export function percentileWords(p: number | null | undefined): string {
  const x = toFiniteNumber(p);
  return x === null ? NA : `${Math.floor(x)}${UNIT_SPACE}%`;
}

// ---------------------------------------------------------------------------------------
// Evidence grade
// ---------------------------------------------------------------------------------------

export type GradeTone = "positive" | "neutral" | "negative" | "muted";

export interface GradeStyle {
  /** An Icon name (components/Icon.tsx), so the grade never depends on colour alone. */
  icon: "check" | "flat" | "cross" | "info";
  tone: GradeTone;
}

export const GRADE_STYLE: Readonly<Record<EvidenceGrade, GradeStyle>> = {
  stronger: { icon: "check", tone: "positive" },
  mixed: { icon: "flat", tone: "neutral" },
  weak: { icon: "cross", tone: "negative" },
  unavailable: { icon: "info", tone: "muted" },
};

export function gradeStyle(grade: string): GradeStyle {
  return (GRADE_STYLE as Record<string, GradeStyle | undefined>)[grade] ?? GRADE_STYLE.unavailable;
}

// ---------------------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------------------

/** A move size in either direction: 0.0291 -> "±2.9 %". */
export function fmtPlusMinusPct(x: number | null | undefined, digits = 1): string {
  const v = toFiniteNumber(x);
  return v === null ? NA : `±${fmtFractionPct(Math.abs(v), digits)}`;
}

/**
 * A quoted price (the last close) in the listing currency (lib/money.ts formatPrice): "$19.50",
 * "122.70p" (pence as quoted), "¥2,845.50" (a quote keeps at least two decimals, never rounded to
 * whole yen), "1,234.50 XYZ"; on synthetic runs a plain number, because their prices are simulated
 * price units (the caller shows the unit words next to it). `digits` overrides. Never "$" for a
 * non-USD listing.
 */
export function fmtPrice(x: number | null | undefined, currency: string | null | undefined, synthetic: boolean, digits?: number): string {
  return formatPrice(x, currency, { synthetic, digits });
}

/**
 * A price move in either direction (an amount, not a quote: the currency's own decimals, lib/money.ts
 * formatMoney): "±$19.50", "±8.28p" (pence), "±¥82" (yen), "±19.50" (synthetic units).
 */
export function fmtPlusMinusPrice(x: number | null | undefined, currency: string | null | undefined, synthetic: boolean, digits?: number): string {
  const v = toFiniteNumber(x);
  return v === null ? NA : `±${formatMoney(Math.abs(v), currency, { synthetic, digits })}`;
}

/**
 * Words for the price unit when the amount alone does not say it: pence and other minor units
 * ("British pence (1/100 of a pound)"), a code the browser does not know, or a currency the
 * provider did not report. Null for ISO currencies ("$", "¥" say it) and for synthetic runs (they
 * write "simulated price units" next to each amount).
 */
export function priceUnitNote(currency: string | null | undefined, synthetic: boolean): string | null {
  if (synthetic) return null;
  const info = currencyInfo(currency);
  return info.needsExplanation ? info.label : null;
}

/**
 * Money in the calculator's account currency (whole units by default): 50000 -> "$50,000",
 * "£50,000" (a pence listing's account is in pounds, sizing.ts accountUnit), "¥50,000"; a plain
 * number when the unit has no currency (synthetic data, or a currency the provider did not report).
 */
export function fmtAccount(x: number | null | undefined, currency: string | null | undefined = "USD", digits = 0): string {
  return formatMoney(x, currency, { digits });
}

/** Whole shares with separators: 1234 -> "1,234"; missing -> "n/a". */
export function fmtShares(x: number | null | undefined): string {
  const v = toFiniteNumber(x);
  return v === null ? NA : fmtNumber(v, 0);
}

/** Weight as % of the account: 0.972 -> "97.2 %". */
export function fmtWeight(x: number | null | undefined): string {
  return fmtFractionPct(x, 1);
}

/** "10.3 % a year" (annualised volatility, the unit used everywhere in plain text). */
export function fmtVolYear(x: number | null | undefined, digits = 1): string {
  const v = toFiniteNumber(x);
  return v === null ? NA : `${fmtFractionPct(v, digits)} a year`;
}

// ---------------------------------------------------------------------------------------
// Grouped warnings, shortened for Simple mode (every item stays in Detailed mode)
// ---------------------------------------------------------------------------------------

export interface WarningDigestItem {
  group: string;
  count: number;
  /** First sentence of the group's first item (Markdown kept), shortened only when very long. */
  first: string;
  /** The group in one fixed plain line (plainWarningLine). */
  plain: string;
}

const MAX_FIRST_CHARS = 240;

/** The first sentence of a Markdown item (first line; cut at a word boundary if very long). */
export function firstSentence(text: string, maxChars = MAX_FIRST_CHARS): string {
  const line = (text.split(/\r?\n/).find((l) => l.trim() !== "") ?? "").trim();
  // A sentence ends at ". ", "! " or "? " followed by an upper-case letter, a digit or markup.
  const match = /^(.+?[.!?])\s+(?=[A-Z0-9*_`(\[])/.exec(line);
  const sentence = match?.[1] ?? line;
  if (sentence.length <= maxChars) return sentence;
  const cut = sentence.slice(0, maxChars);
  // Prefer ending at a clause ("...no clear difference), even though" -> "...no clear difference)…").
  let at = -1;
  for (const sep of [", ", "; ", ") "]) {
    const i = cut.lastIndexOf(sep);
    const end = sep === ") " ? i + 1 : i;
    if (i > maxChars * 0.6 && end > at) at = end;
  }
  if (at < 0) {
    const space = cut.lastIndexOf(" ");
    at = space > maxChars * 0.6 ? space : maxChars;
  }
  return `${cut.slice(0, at).replace(/[\s,;:]+$/, "")}…`;
}

/** Non-empty groups in their order, with their item count and the first sentence of the first item. */
export function warningDigest(groups: readonly WarningGroup[]): WarningDigestItem[] {
  return groups
    .filter((g) => g.items.length > 0)
    .map((g) => ({ group: g.group, count: g.items.length, first: firstSentence(g.items[0] ?? ""), plain: plainWarningLine(g.group, g.items) }));
}

export function warningTotal(groups: readonly WarningGroup[]): number {
  return groups.reduce((n, g) => n + g.items.length, 0);
}

// ---------------------------------------------------------------------------------------
// Fixed wording (plain words first; never an instruction)
// ---------------------------------------------------------------------------------------

export const COPY = {
  title: "At a glance",
  horizonLabel: "Forecast period",
  outlookLabel: "Volatility outlook",
  moveLabel: "Typical move",
  regimeLabel: "Market state (regime)",
  evidenceLabel: "Does the model beat simple forecasts?",
  moveCaveatShort:
    "Size only, in either direction. About one standard deviation: bigger moves happen regularly, more often than a bell curve suggests, and the forecast itself can be wrong.",
  moveCaveatMore: "Read the full caveat",
  evidenceDetails: "Test details",
  evidenceLink: "See the full test results in Forecasts",
  barCaption: "Where this sits in the stock's own history of 20-day volatility",
  forecastMarker: "Forecast",
  trailingMarker: "Last 20 trading days",
  sizingTitle: "Sizing calculator",
  sizingFraming: "What the volatility-targeting rule implies: a mechanical rule output, not a recommendation.",
  sizingHow: "How the rule works",
  sizingBacktest: "How this rule did in this run's backtest",
  sizingReset: "Reset to this run's settings",
  mlRule: "Model-forecast rule",
  histRule: "Historical-volatility rule",
  caveatsTitle: "Keep in mind",
  cardsLabel: "Summary cards",
  findingsLabel: "Measured key findings",
  dataLabel: "Landscape values and data notes",
  warningsShowAll: "All warnings and caveats",
  flipTitle: "The result changed between the two test periods",
  flipShort:
    "The model looked better than a simple forecast in one test period and worse in the other, so neither period alone shows a stable advantage.",
  // Basic analysis (no model): simple estimates, never called forecasts.
  horizonLabelEstimate: "Period",
  estimateLabel: "Volatility: simple estimate",
  estimatePeriod: "Not a tested forecast",
  estimateMarker: "Simple estimate",
  estimateSource: "What this is",
  estimateBarCaption: "Where this sits in the stock's own short history of 20-day volatility",
  moveCaveatShortEstimate:
    "Size only, in either direction. About one standard deviation from a simple estimate, not a tested forecast, so there is no range: bigger moves happen regularly, more often than a bell curve suggests.",
  notAvailable: "Not available",
  evidenceNoModel: "No tested model in this analysis",
  regimeNoModel: "Not part of this analysis",
  sizingFramingEstimate:
    "What the volatility-targeting rule implies with recent historical volatility: a mechanical rule output, not a recommendation. There is no model forecast here, so only this rule is shown.",
  sizingNoBacktest: "Backtest: not part of this analysis",
  accountNote: "Any example amount; it stays in this browser tab.",
} as const;

// ---------------------------------------------------------------------------------------
// Analysis tiers (full / short-history / basic)
// ---------------------------------------------------------------------------------------

/** The glance's tier; "full" for an older server that does not send one. */
export function glanceTier(g: Pick<GlanceView, "tier"> | null | undefined): AnalysisTier {
  const t = g?.tier;
  return isTier(t) ? t : "full";
}

/**
 * True when the outlook is the simple EWMA estimate of a basic analysis (GlanceOutlook.source
 * "ewma"), not a tested ML forecast: the block then says "simple estimate", shows no range and no
 * model rule.
 */
export function isSimpleEstimate(g: { tier?: GlanceView["tier"] | null; outlook?: Pick<GlanceView["outlook"], "source"> | null }): boolean {
  return g.outlook?.source === "ewma" || glanceTier({ tier: g.tier ?? "full" }) === "basic";
}

/** The block's subtitle: what it shows, in plain words (size of moves, never direction). */
export function glanceSubtitle(horizon: number, estimate: boolean): string {
  const days = fmtNumber(horizon, 0);
  return estimate
    ? `Simple estimates in plain words: how big recent moves were and the typical move that implies over the next ${days} trading days, not which way. No model forecast.`
    : `The forecast in plain words: how big moves may be over the next ${days} trading days, not which way.`;
}

export interface GlanceTierNote {
  tier: Exclude<AnalysisTier, "full">;
  /** The tier's caveat, in words ("Less reliable: fewer test points"). */
  title: string;
  /** One sentence on what that means for the numbers in this block. */
  text: string;
}

/**
 * The tier line shown inside "At a glance" for a short-history or basic analysis (the full callout
 * with what is included sits at the top of Overview); null for a full analysis.
 */
export function glanceTierNote(tier: AnalysisTier | null | undefined): GlanceTierNote | null {
  if (tier === "short") {
    return {
      tier,
      title: SHORT_TIER_CAVEAT,
      text: "The model was tested on a shorter history than in a full analysis, so the forecast, its range and the evidence below rest on fewer test points.",
    };
  }
  if (tier === "basic") {
    return {
      tier,
      title: BASIC_TIER_CAVEAT,
      text: "With this little history no model could be tested honestly. The numbers below are simple estimates (EWMA and historical volatility), not tested forecasts.",
    };
  }
  return null;
}

/** Heading of the outlook card: "Volatility outlook", or the simple estimate's own name. */
export function outlookCardLabel(estimate: boolean): string {
  return estimate ? COPY.estimateLabel : COPY.outlookLabel;
}

/** Marker name on the percentile bar ("Forecast" or "Simple estimate"). */
export function outlookMarkerLabel(estimate: boolean): string {
  return estimate ? COPY.estimateMarker : COPY.forecastMarker;
}

/** The typical-move card's short caveat (a simple estimate has no forecast range). */
export function moveCaveatShort(estimate: boolean): string {
  return estimate ? COPY.moveCaveatShortEstimate : COPY.moveCaveatShort;
}

/** The button that opens Forecasts at the run's horizon ("See the test results in Forecasts (next 20 trading days)"). */
export function testResultsLabel(horizon: number): string {
  return `See the test results in Forecasts (next ${fmtNumber(horizon, 0)} trading days)`;
}

// ---------------------------------------------------------------------------------------
// Warning groups in plain words (Simple mode; every item stays in Detailed mode)
// ---------------------------------------------------------------------------------------

/**
 * One fixed plain line per warning group (src/reporting/summary.py WARNING_GROUP_KEYS). A
 * negative result is named whenever the group's items contain one; the wording follows the items
 * (e.g. a range that held the outcome less often, or more often, than intended), never guesses.
 */
export function plainWarningLine(group: string, items: readonly string[]): string {
  const all = items.join("\n");
  switch (group) {
    case "Model performance":
      return /higher than|\bworse\b|no evaluable|cannot be assessed/i.test(all)
        ? "Where the model did worse than, or no better than, a simple forecast."
        : "Notes on how the model's test results should be read.";
    case "Forecast uncertainty & calibration": {
      const below = /percentage points below/i.test(all);
      const above = /percentage points above/i.test(all);
      if (below && above) return "Where the forecast range held the actual value less often, or more often, than intended.";
      if (below) return "Where the forecast range held the actual value less often than intended.";
      if (above) return "Where the forecast range held the actual value more often than intended (it was wider than needed).";
      return "Notes on how reliable the forecast range is.";
    }
    case "Analysis tier":
      return /no (machine-learning )?model|basic analysis/i.test(all)
        ? "Why there is no tested model here, and what the simple estimates can and cannot say."
        : "Why this analysis is shorter than a full one, and what it leaves out.";
    case "Regime model":
      return "Limits on reading the market states over time.";
    case "Data quality":
      return "Notes on the price data.";
    case "Backtest":
      return "Notes on the simulated trading test (backtest).";
    default:
      return "Other notes on this run.";
  }
}

/** One line under the calculator's outputs: the arithmetic in words. */
export const SIZING_FORMULA =
  "Weight = target volatility ÷ volatility, capped at the maximum weight. Shares are whole shares, rounded down. " +
  "Daily move ≈ position × volatility ÷ √252: about one standard deviation, up or down.";

/** Shown when neither rule hits the cap: both then aim at the same risk, by design. */
export const SAME_RISK_NOTE =
  "Below the cap both rules give the same typical daily move (target volatility × account ÷ √252): that is what targeting volatility means. " +
  "They differ in how much of the account they use.";

/** Row labels of the calculator's output table. */
export const SIZING_ROWS = {
  vol: "Volatility used",
  weight: "Weight (% of account)",
  notional: "Position value",
  shares: "Shares at the last close",
  sharesSynthetic: "Shares at the last simulated close",
  daily: "Typical daily move",
  dailySub: "About 1 standard deviation, up or down",
} as const;

// ---------------------------------------------------------------------------------------
// Trading-instruction guard (port of glance.BANNED_PHRASES, whole words, case-insensitive)
// ---------------------------------------------------------------------------------------

export const BANNED_PHRASES: readonly string[] = [
  "buy", "buys", "buying", "sell", "sells", "selling", "hold", "holds", "holding",
  "you should", "you must", "we recommend", "i recommend", "strong buy",
  "go long", "go short", "going long", "going short", "enter", "entering", "exit", "exiting",
  "take profit", "stop loss", "price target", "target price", "bullish", "bearish",
  "outperform", "underperform", "overweight", "underweight",
  "will rise", "will fall", "will go up", "will go down",
];

const escapeRe = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const BANNED_RE = new RegExp(
  `(?<![A-Za-z])(?:${BANNED_PHRASES.map((p) => p.split(" ").map(escapeRe).join("[\\s\\-]+")).join("|")})(?![A-Za-z])`,
  "gi",
);

/** Banned words or phrases found in `text` (empty when there are none). */
export function findTradingInstructions(text: string): string[] {
  return [...String(text ?? "").matchAll(BANNED_RE)].map((m) => m[0]);
}

/** Every fixed string of this block (the tests run them through the guard). */
export function fixedCopy(): string[] {
  const tierNotes = (["short", "basic"] as const).flatMap((t) => {
    const note = glanceTierNote(t);
    return note ? [note.title, note.text] : [];
  });
  return [
    ...Object.values(COPY),
    SIZING_FORMULA,
    SAME_RISK_NOTE,
    ...Object.values(SIZING_ROWS),
    ...LEVEL_BANDS.flatMap((b) => [b.label, b.short]),
    ...tierNotes,
    glanceSubtitle(20, true),
    glanceSubtitle(20, false),
  ];
}
