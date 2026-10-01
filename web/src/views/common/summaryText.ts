/**
 * Plain-language helpers for the "In short" summaries at the top of the views (pure; tested in
 * summaryText.test.ts). They only pick, count or word what the API sent: no number is
 * recomputed, and every figure is the pipeline's value formatted for display (lib/format).
 */
import type { Cell, Column, ComparisonVerdict, EvidenceGrade, Fact, Table } from "../../api/types.ts";
import { fmtPercentValue, formatCell, toFiniteNumber } from "../../lib/format.ts";
import { gradeStyle, type GradeStyle } from "../overview/glance/glanceModel.ts";

/** The first paragraph of a Markdown answer (text up to the first blank line), trimmed. */
export function firstParagraph(markdown: string | null | undefined): string {
  const text = (markdown ?? "").trim();
  if (text === "") return "";
  return (text.split(/\n\s*\n/, 1)[0] ?? "").trim();
}

/**
 * The bold lead-ins of a Markdown list ("- **Single-stock selection bias.** All results ...") in
 * order, without their final full stop: ["Single-stock selection bias", ...]. Words unchanged.
 */
export function boldTitles(markdown: string | null | undefined): string[] {
  const out: string[] = [];
  for (const m of (markdown ?? "").matchAll(/\*\*([^*\n]+?)\*\*/g)) {
    const title = (m[1] ?? "").trim().replace(/[.:]$/, "").trim();
    if (title !== "") out.push(title);
  }
  return out;
}

/** "Single-stock selection bias" -> "single-stock selection bias" (an all-caps word such as "EWMA" is kept). */
export function lowerFirst(text: string): string {
  if (text === "") return "";
  const first = text.split(/\s+/, 1)[0] ?? "";
  if (first.length > 1 && first === first.toUpperCase()) return text;
  return text.charAt(0).toLowerCase() + text.slice(1);
}

/**
 * The model's change in mean loss against a baseline in words, as the backend's describe_change:
 * improvement_pct > 0 means the model's loss was LOWER (better). "26.1 % lower", "4.2 % higher".
 */
export function lossChangeWords(improvementPct: number | null | undefined): string {
  const x = toFiniteNumber(improvementPct);
  if (x === null) return "not comparable";
  if (x > 0) return `${fmtPercentValue(Math.abs(x), 1)} lower`;
  if (x < 0) return `${fmtPercentValue(Math.abs(x), 1)} higher`;
  return "equal";
}

/** A verdict in plain words: "better" -> "clearly better", "worse" -> "clearly worse", else "no clear difference". */
export function verdictWords(verdict: string | null | undefined): string {
  const v = (verdict ?? "").trim().toLowerCase();
  if (v === "better") return "clearly better";
  if (v === "worse") return "clearly worse";
  return "no clear difference";
}

/** Short names of the simple forecasts the model is compared with. */
export function baselineName(verdict: Pick<ComparisonVerdict, "baseline" | "baseline_label">): string {
  if (verdict.baseline === "hist") return "historical-volatility";
  if (verdict.baseline === "ewma") return "EWMA";
  return verdict.baseline_label || verdict.baseline;
}

/** Plain words for the feature groups of src/features/engineering.py (unknown groups keep their name). */
export const GROUP_WORDS: Readonly<Record<string, string>> = {
  volatility: "recent volatility",
  drawdown: "distance below recent highs (drawdown)",
  trend: "trend (price against its moving averages)",
  range: "daily price range",
  volume: "trading volume",
  returns: "recent daily returns",
  momentum: "momentum (recent price change)",
  benchmark: "the benchmark index",
};

export function plainGroup(group: string | null | undefined): string {
  const key = (group ?? "").trim().toLowerCase();
  return GROUP_WORDS[key] ?? (key === "" ? "unnamed" : key);
}

/**
 * Plain restatements of the research notes' limitation headings (src/reporting/narrative.py), in
 * the order that matters most to a reader (for a short-history or basic analysis the tier's own
 * limitation comes first after synthetic data). Only headings that are present are used.
 */
const PLAIN_LIMITATIONS: readonly { match: RegExp; text: string }[] = [
  { match: /^synthetic data/i, text: "the prices are simulated (not a real market)" },
  // Short-history and basic analyses (their research notes lead with these headings).
  { match: /^no tested model/i, text: "no model could be tested with this little history" },
  { match: /^short history/i, text: "the price history is short, so there are fewer data points" },
  { match: /single-stock/i, text: "this looks at one stock only" },
  { match: /^single security/i, text: "this looks at one security only" },
  { match: /typical move is one standard deviation/i, text: "the typical move is one standard deviation, and larger moves happen" },
  { match: /^end-of-day data/i, text: "the data are end-of-day, not live" },
  { match: /point-in-time/i, text: "free price data can be revised later" },
  { match: /backtest versus live/i, text: "a backtest is not live trading" },
  { match: /adjusted prices/i, text: "adjusted prices are not prices anyone could have traded at" },
  { match: /overlapping targets/i, text: "the tests overlap, so they are less independent than they look" },
  { match: /interval/i, text: "the 80 % range is an approximation" },
  { match: /regime identity/i, text: "market states can change meaning when the model is refitted" },
  { match: /predictive, not causal/i, text: "input importance is not cause and effect" },
  { match: /optimistic development/i, text: "results on the development period are optimistic" },
];

/** Up to `max` plain examples for the limitation headings present (most important first). */
export function plainLimitations(titles: readonly string[], max = 3): string[] {
  const out: string[] = [];
  for (const item of PLAIN_LIMITATIONS) {
    if (out.length >= max) break;
    if (titles.some((t) => item.match.test(t))) out.push(item.text);
  }
  return out;
}

/** "a, b and c" (an Oxford-free plain list). */
export function listWords(items: readonly string[]): string {
  if (items.length <= 1) return items[0] ?? "";
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** Simple-mode limitations line (Notes "In short"): the count and up to three plain examples. */
export function shortLimitations(titles: readonly string[]): string {
  const n = titles.length;
  const examples = plainLimitations(titles, 3);
  const count = `${n} ${n === 1 ? "limitation" : "limitations"}`;
  const lead = examples.length > 0 ? `${count}, for example: ${listWords(examples)}.` : `${count}.`;
  return `${lead} Each is explained in the research notes (full evidence).`;
}

/**
 * The leading input in plain words first, its id second (Model inputs "In short", Simple mode):
 * "one of the recent volatility inputs, over the last 20 trading days (“downside_vol_20”)".
 */
export function plainLeadingInput(lead: { feature: string; group: string; lookback: number }): string {
  const group = plainGroup(lead.group).replace(/^the\s+/i, "");
  const days = Number.isInteger(lead.lookback) && lead.lookback > 1 ? `, over the last ${lead.lookback} trading days` : "";
  return `one of the ${group} inputs${days} (“${lead.feature}”)`;
}

/** "1 warning" / "3 warnings". */
export function countWords(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`;
}

/** Capitalise the first letter only. */
export function capitalise(text: string): string {
  return text === "" ? "" : text.charAt(0).toUpperCase() + text.slice(1);
}

/**
 * One sentence about the calendar years and validation folds in which the model's QLIKE was worse
 * than the better baseline of that period (ForecastsView.years.weak_periods), or null when there
 * were none. The items are the backend's own; only their number is stated here.
 */
export function weakPeriodSentence(weak: readonly string[]): string | null {
  const n = weak.length;
  if (n === 0) return null;
  const where = n === 1 ? "one calendar year or test fold" : `${n} calendar years or test folds`;
  return `In ${where}, the model's forecast error score was worse than the better simple forecast for that period.`;
}

/**
 * Icon and tone of an evidence grade (the label text always accompanies it). One mapping for the
 * whole app: the glance's GRADE_STYLE (stronger check, mixed dash, weak cross, not available info).
 */
export function evidenceStyle(grade: EvidenceGrade): GradeStyle {
  return gradeStyle(grade);
}

/** The display value of the fact with this label (exact, case-insensitive), or null. */
export function factValue(facts: readonly Fact[], label: string): string | null {
  const want = label.trim().toLowerCase();
  const fact = facts.find((f) => f.label.trim().toLowerCase() === want);
  return fact && fact.value.trim() !== "" ? fact.value : null;
}

export interface RankedRow {
  row: Record<string, Cell>;
  name: string;
  value: number;
}

/**
 * Rows of an importance table ordered by their `rank` column (then by table order), with the
 * numeric `key` value. Rows without a finite value are skipped. Nothing is recomputed.
 */
export function rankedRows(table: Table | null | undefined, nameKey: string, key: string): RankedRow[] {
  if (!table) return [];
  const out = table.rows
    .map((row, i) => ({ row, i, name: String(row[nameKey] ?? ""), value: toFiniteNumber(row[key]), rank: toFiniteNumber(row.rank) }))
    .filter((r): r is typeof r & { value: number } => r.value !== null && r.name !== "");
  out.sort((a, b) => (a.rank ?? Number.POSITIVE_INFINITY) - (b.rank ?? Number.POSITIVE_INFINITY) || a.i - b.i);
  return out.map(({ row, name, value }) => ({ row, name, value }));
}

/** A cell formatted by its table column (or a plain percent value when the column is missing). */
export function formatByColumn(table: Table | null | undefined, key: string, value: Cell | undefined, fallback: Pick<Column, "kind" | "digits">): string {
  const column = table?.columns.find((c) => c.key === key) ?? { key, label: key, ...fallback };
  return formatCell(value, column).text;
}
