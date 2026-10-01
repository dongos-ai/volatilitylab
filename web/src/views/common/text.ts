/**
 * Display-only text helpers shared by the views (pure; tested in text.test.ts). They change case
 * or split a backend string for layout, never its words or numbers.
 */

/** Capitalise the first letter of a backend phrase ("walk-forward forecasts" -> "Walk-forward forecasts"). */
export function sentenceCase(text: string | null | undefined): string {
  const t = (text ?? "").trim();
  return t === "" ? "" : t.charAt(0).toUpperCase() + t.slice(1);
}

/**
 * Split a backend title of the form "Title (detail)" into its parts; the last parenthetical is
 * the detail ("Development period (optimistic: used for tuning) (2020-01-16 to 2024-09-10, n = 1,170)").
 */
export function splitTitle(text: string | null | undefined): { title: string; detail: string | null } {
  const t = (text ?? "").trim();
  const match = /^(.*\S)\s+\(([^()]+)\)$/.exec(t);
  if (!match || match[1] === undefined || match[2] === undefined) return { title: t, detail: null };
  return { title: match[1], detail: match[2] };
}

/**
 * A backend label that opens with an ALL-CAPS stamp and a colon ("RETROSPECTIVE (in-sample): posteriors
 * ...") as a sentence-case lead and the rest: { lead: "Retrospective (in-sample):", rest: "posteriors ..." }.
 * Only the letter case of the stamp changes. Text without such a stamp comes back as { lead: null, rest }.
 */
export function leadAndRest(text: string | null | undefined): { lead: string | null; rest: string } {
  const t = (text ?? "").trim();
  const match = /^([A-Z][A-Z-]{2,}(?:\s+[A-Z][A-Z-]{2,})*)(\s*\([^()]*\))?:\s*(.*)$/s.exec(t);
  if (!match || match[1] === undefined || match[3] === undefined) return { lead: null, rest: t };
  const stamp = match[1].toLowerCase();
  const lead = `${stamp.charAt(0).toUpperCase()}${stamp.slice(1)}${match[2] ?? ""}:`;
  return { lead, rest: match[3] };
}

/** "a", "a and b", "a, b and c". */
export function joinAnd(items: readonly string[]): string {
  if (items.length <= 1) return items[0] ?? "";
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/**
 * A backend sentence that opens with a bracketed label ("[SYNTHETIC DEMO DATA] h = 5, holdout ...")
 * as { label: "Synthetic demo data", rest: "h = 5, holdout ..." }: the label is kept (shown as a tag
 * next to the sentence), only its letter case changes. Text without such a label: { label: null, rest }.
 */
export function splitLabelPrefix(text: string | null | undefined): { label: string | null; rest: string } {
  const t = (text ?? "").trim();
  const match = /^\[([^\]]{2,60})\]\s*(.*)$/s.exec(t);
  if (!match || match[1] === undefined || match[2] === undefined) return { label: null, rest: t };
  const raw = match[1].trim();
  const label = raw === raw.toUpperCase() ? sentenceCase(raw.toLowerCase()) : raw;
  return { label, rest: match[2] };
}
