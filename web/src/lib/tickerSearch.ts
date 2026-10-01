/**
 * Ticker search: the pure part (no DOM, no React), runnable under `node --test`
 * (tests/ticker_search.test.ts). The hook is `useTickerSearch` in api/hooks.ts and the combobox
 * is `TickerSearchInput` in components/.
 *
 * - Built-in matches (Meta.options.tickers) are ranked here and shown at once.
 * - Online matches come from GET /api/tickers/search (built-in list first, then Yahoo Finance
 *   stocks and ETFs; `source` says which answered). They are appended after the built-in
 *   matches, so what is already on screen never moves; a built-in row only gains its type,
 *   exchange and currency when the server knows them.
 * - A symbol is never rewritten: a suggestion carries the provider's spelling, and typing any
 *   other symbol stays possible (it is checked with GET /api/tickers/validate).
 */
import type { TickerSearchResponse, TickerSearchResult } from "../api/types.ts";

/** Meta.options.tickers entries. */
export interface BuiltinTicker {
  symbol: string;
  name: string;
  label?: string;
}

export type TickerType = TickerSearchResult["type"];

/** One row of the suggestion list. */
export interface TickerSuggestion {
  symbol: string;
  name: string;
  /** "stock" | "etf"; null while unknown (a built-in row before the server's answer). */
  type: TickerType | null;
  exchange: string | null;
  currency: string | null;
  /** In the built-in list (a convenience, not a recommendation). */
  builtin: boolean;
}

/** Debounce before the online request (ms). */
export const SEARCH_DEBOUNCE_MS = 250;
/** The server accepts at most 40 characters. */
export const SEARCH_MAX_QUERY = 40;
/** Default number of results requested (the server accepts 1..20). */
export const SEARCH_LIMIT = 10;
/** Suggestions shown for an empty query (the built-in list, as before). */
export const MAX_EMPTY_SUGGESTIONS = 60;

/** Shown when the server's search endpoint cannot be reached (the server sends its own note otherwise). */
export const SEARCH_OFFLINE_NOTE =
  "Online search is unavailable right now; showing the built-in list. You can still type any symbol.";

/** Shown when nothing matches. */
export const SEARCH_NO_MATCH =
  "No match found. You can still type any symbol (for example VOD.L for Vodafone in London); it is checked when the analysis runs.";

/** The server's form of a query: trimmed, inner spaces collapsed, at most 40 characters. */
export function normaliseQuery(text: string): string {
  return text.trim().replace(/\s+/g, " ").slice(0, SEARCH_MAX_QUERY);
}

/** Case-folded symbol where '.' and '-' are equivalent (BRK.B finds BRK-B, as on the server). */
function foldSymbol(text: string): string {
  return text.trim().toUpperCase().replace(/\./g, "-");
}

/**
 * Rank of a built-in ticker for a query (lower is better; -1 = no match): exact symbol, symbol
 * prefix, name prefix, symbol substring, name substring.
 */
export function rankBuiltin(option: BuiltinTicker, query: string): number {
  const q = query.trim();
  if (q === "") return 0;
  const qs = foldSymbol(q);
  const ql = q.toLowerCase();
  const symbol = foldSymbol(option.symbol);
  const name = option.name.toLowerCase();
  if (symbol === qs) return 0;
  if (symbol.startsWith(qs)) return 1;
  if (name.startsWith(ql)) return 2;
  if (symbol.includes(qs)) return 3;
  if (name.includes(ql)) return 4;
  return -1;
}

export function fromBuiltin(option: BuiltinTicker): TickerSuggestion {
  return { symbol: option.symbol, name: option.name, type: null, exchange: null, currency: null, builtin: true };
}

/** A search result as a suggestion. The symbol is kept exactly; runs of spaces in the name are collapsed for display. */
export function fromSearchResult(result: TickerSearchResult): TickerSuggestion {
  return {
    symbol: result.symbol,
    name: (result.name ?? "").replace(/\s+/g, " ").trim(),
    type: result.type === "etf" || result.type === "stock" ? result.type : null,
    exchange: result.exchange ?? null,
    currency: result.currency ?? null,
    builtin: result.in_builtin_list === true,
  };
}

/**
 * Built-in matches for a query, best first (ties keep the list order). An empty query returns
 * the list itself (up to MAX_EMPTY_SUGGESTIONS), unless `emptyShowsAll` is false.
 */
export function builtinMatches(
  options: readonly BuiltinTicker[] | undefined,
  query: string,
  limit = SEARCH_LIMIT,
  emptyShowsAll = true,
): TickerSuggestion[] {
  const list = options ?? [];
  const q = normaliseQuery(query);
  if (q === "") return emptyShowsAll ? list.slice(0, MAX_EMPTY_SUGGESTIONS).map(fromBuiltin) : [];
  return list
    .map((option, pos) => ({ option, pos, rank: rankBuiltin(option, q) }))
    .filter((x) => x.rank >= 0)
    .sort((a, b) => a.rank - b.rank || a.pos - b.pos)
    .slice(0, Math.max(0, limit))
    .map((x) => fromBuiltin(x.option));
}

/**
 * True when a (possibly older) online result still fits the query: symbol prefix or substring
 * (folded), or name substring. Used to keep earlier online results on screen while the next
 * answer is on its way, so the list does not flicker while typing.
 */
export function matchesQuery(suggestion: TickerSuggestion, query: string): boolean {
  const q = normaliseQuery(query);
  if (q === "") return false;
  return foldSymbol(suggestion.symbol).includes(foldSymbol(q)) || suggestion.name.toLowerCase().includes(q.toLowerCase());
}

/**
 * Built-in matches first (their order never changes), then online results not already listed.
 * A built-in row takes the type, exchange and currency the server reports for the same symbol.
 * Symbols compare exactly (the provider's spelling, never folded or rewritten).
 */
export function mergeSuggestions(
  local: readonly TickerSuggestion[],
  online: readonly TickerSuggestion[],
  maxOnline = 20,
): TickerSuggestion[] {
  const bySymbol = new Map(online.map((s) => [s.symbol, s]));
  const merged = local.map((s) => {
    const o = bySymbol.get(s.symbol);
    return o ? { ...s, type: o.type ?? s.type, exchange: o.exchange ?? s.exchange, currency: o.currency ?? s.currency } : s;
  });
  const seen = new Set(merged.map((s) => s.symbol));
  let added = 0;
  for (const s of online) {
    if (seen.has(s.symbol) || added >= maxOnline) continue;
    seen.add(s.symbol);
    merged.push(s);
    added += 1;
  }
  return merged;
}

/** "Stock" / "ETF" (text, never colour alone); "" when unknown. */
export function typeLabel(type: TickerType | null | undefined): string {
  if (type === "etf") return "ETF";
  if (type === "stock") return "Stock";
  return "";
}

/**
 * The provider's instrument type (StatusStrip.instrument_type) in plain words: "EQUITY" -> "Stock",
 * "ETF" -> "ETF"; any other value is shown as reported; null when missing.
 */
export function instrumentTypeLabel(providerType: string | null | undefined): string | null {
  if (typeof providerType !== "string" || providerType.trim() === "") return null;
  const t = providerType.trim().toUpperCase();
  if (t === "EQUITY" || t === "STOCK") return "Stock";
  if (t === "ETF") return "ETF";
  return providerType.trim();
}

/** Accessible name of an option: "VOD.L, Vodafone Group Plc, stock, LSE". */
export function suggestionAccessibleName(s: TickerSuggestion): string {
  const parts = [s.symbol, s.name];
  const type = typeLabel(s.type);
  if (type) parts.push(type === "ETF" ? "ETF" : "stock");
  if (s.exchange) parts.push(s.exchange);
  return parts.filter((p) => p && p.trim() !== "").join(", ");
}

/** One line under a picked suggestion: "Vodafone Group Plc · Stock · LSE". */
export function suggestionSummary(s: TickerSuggestion): string {
  return [s.name, typeLabel(s.type), s.exchange].filter((p): p is string => typeof p === "string" && p.trim() !== "").join(" · ");
}

export type SearchStatus = "idle" | "searching" | "done" | "unavailable";

/**
 * The note to show under the suggestions: the server's own note (e.g. online search unavailable
 * or turned off), or the client's when the research server could not be reached. A "builtin"
 * answer without a note is complete (the built-in matches filled the list), so it gets none.
 */
export function searchNote(status: SearchStatus, response: Pick<TickerSearchResponse, "note"> | null): string | null {
  if (status === "unavailable") return SEARCH_OFFLINE_NOTE;
  return response?.note ?? null;
}

/**
 * Polite screen-reader summary of the list ("7 suggestions."; "3 suggestions. Searching online for
 * more." while the online answer is on its way), empty while searching with nothing listed yet.
 */
export function searchAnnouncement(count: number, status: SearchStatus, note: string | null): string {
  if (status === "searching" && count === 0) return "";
  const head = count === 0 ? SEARCH_NO_MATCH : `${count} ${count === 1 ? "suggestion" : "suggestions"}.`;
  const more = status === "searching" ? " Searching online for more." : "";
  return `${head}${more}${note ? ` ${note}` : ""}`;
}

const ASCII_ONLY = /^[\x20-\x7E]*$/;

/**
 * Typed text as the server would read it as a symbol: trimmed, upper-cased only when it is plain
 * ASCII (the server's normalize_ticker; "ß" is never turned into "SS"). For messages only: the
 * field's text is never rewritten.
 */
export function typedSymbol(text: string): string {
  const t = text.trim();
  return ASCII_ONLY.test(t) ? t.toUpperCase() : t;
}

/** True when `typed` is one of the listed symbols (case-insensitive, exact otherwise). */
export function isListedSymbol(items: readonly Pick<TickerSuggestion, "symbol">[], typed: string): boolean {
  const t = typed.trim().toUpperCase();
  return t !== "" && items.some((s) => s.symbol.toUpperCase() === t);
}

/**
 * Enter with the suggestions open and no row highlighted: the row to highlight first when what was
 * typed is not one of the listed symbols (a name being searched, such as "toyota", is never run
 * or added as a symbol by accident), else null (Enter goes to the host with the text as typed).
 * Nothing is highlighted for an empty field or an empty list.
 */
export function enterHighlight(items: readonly TickerSuggestion[], typed: string): TickerSuggestion | null {
  if (typed.trim() === "" || items.length === 0 || isListedSymbol(items, typed)) return null;
  return items[0] ?? null;
}

/**
 * What the Return key announces when it highlights the first match instead of using the typed
 * text. The copy says "Return", never "Enter" (a trading word the language guard rejects).
 */
export function firstMatchAnnouncement(typed: string, first: TickerSuggestion): string {
  return `No listed symbol ${typedSymbol(typed)}. First match highlighted: ${suggestionAccessibleName(first)}. Press Return to pick it, or Escape to keep what you typed.`;
}

/**
 * What the Return key announces when nothing is listed yet because the online search is still on
 * its way: the text is not used as a symbol until the matches are in (or the list is closed).
 */
export function stillSearchingAnnouncement(typed: string): string {
  const symbol = typedSymbol(typed);
  return `Still searching stocks and ETFs for "${typed.trim()}". Press Return again when the matches are listed, or Escape and then Return to use "${symbol}" as a symbol.`;
}

/**
 * The ticker field's status while the suggestions are open and the text is neither a built-in
 * symbol nor a picked suggestion: it may be a name being searched, so it is not yet "the symbol".
 */
export function nameSearchStatus(typed: string): string {
  return `Searching by name or symbol: pick a match, or press Escape and then Return to use "${typedSymbol(typed)}" as a symbol.`;
}

/** Id-safe form of a symbol (symbols may hold '.', '-', '&'). */
export function symbolSlug(symbol: string): string {
  return symbol.replace(/[^A-Za-z0-9_-]/g, (c) => `_${c.charCodeAt(0).toString(16)}`);
}
