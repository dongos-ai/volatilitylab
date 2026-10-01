/**
 * Compare view: pure helpers (no React, no DOM; tested in tests/compare_*.test.ts).
 *
 * - The ticker list editor as a reducer: typing, pasting, chips, quick-add groups, the 10-ticker
 *   limit and de-duplication. Symbols are never rewritten: ASCII text is upper-cased exactly as
 *   the server's normalize_ticker does, anything else is kept as typed so the server rejects it
 *   (JavaScript's toUpperCase would turn "ı" into "I" and "ß" into "SS").
 *   In the search box (`keepSpaces`) only commas and semicolons separate while typing, so a company
 *   name with spaces can be searched; a picked search result is added exactly as listed ("pick").
 *   Text with inner spaces and no comma or semicolon ("toyota motor") looks like a name: leaving
 *   the field keeps it (with a notice) instead of turning it into the chips TOYOTA and MOTOR, and
 *   Compare does not start until a match is picked or the symbols are separated by commas.
 * - Row and batch presentation: status, per-row progress, plain step text, display strings; the
 *   last close in the listing's own currency (lib/money.ts, never "$" for a non-USD listing); the
 *   analysis tier of each row (a basic row has no model: "simple estimate", no range, regime or
 *   evidence, each with its reason).
 * - Sorting state for the results table (the ordering itself is lib/watchlist.ts; rows without a
 *   value, such as a basic row's regime and evidence or a failed row, always sort last).
 *
 * No financial number is computed here: every value comes from the API (src/reporting/glance.py);
 * these helpers only round and label for display.
 */
import type { EvidenceGrade, FormInputs, TickerValidation, VolLevel, WatchlistBatch, WatchlistIndex, WatchlistRow } from "../../api/types.ts";
import { NA, UNIT_SPACE, fmtDate, fmtDateTimeUtc, fmtFractionPct, fmtNumber, fmtVol, toFiniteNumber } from "../../lib/format.ts";
import { SIMULATED_UNITS, currencyInfo, formatPrice } from "../../lib/money.ts";
import { presetLabel, type PresetHorizon } from "../../lib/presets.ts";
import { progressStep } from "../../lib/progressSteps.ts";
import {
  EVIDENCE_LABELS,
  MAX_WATCHLIST,
  VOL_LEVEL_LABELS,
  batchCounts,
  isBatchTerminal,
  sortWatchlistRows,
  type WatchlistSortKey,
} from "../../lib/watchlist.ts";

// ---------------------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------------------

/** "A", "A and B", "A, B and C". */
export function listJoin(items: readonly string[]): string {
  if (items.length === 0) return "";
  if (items.length === 1) return items[0] as string;
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

// ---------------------------------------------------------------------------------------
// Ticker list editor
// ---------------------------------------------------------------------------------------

/** Commas, semicolons and any whitespace separate symbols in typed or pasted text. */
export const TICKER_SEPARATORS = /[\s,;]+/;
const ENDS_WITH_SEPARATOR = /[\s,;]$/;
/**
 * While typing into the search box only commas and semicolons separate symbols, so a company name
 * with spaces ("toyota motor") can be searched; spaces still separate on Enter, paste and blur.
 */
export const TYPING_SEPARATORS = /\s*[,;]+\s*/;
const ENDS_WITH_TYPING_SEPARATOR = /[,;]\s*$/;
const ASCII_ONLY = /^[\x20-\x7E]*$/;

/**
 * One typed symbol as the server will read it: trimmed, and upper-cased only when it is plain
 * ASCII. Anything else is returned exactly as typed (the server's validation then explains why
 * it is not a valid symbol); nothing is ever substituted. "" for blank input.
 */
export function normalizeSymbol(raw: string): string {
  const text = raw.trim();
  if (text === "") return "";
  return ASCII_ONLY.test(text) ? text.toUpperCase() : text;
}

/**
 * Split input text into finished symbols and the part still being typed. With `commitAll` (paste,
 * Enter, leaving the field) the last part counts as finished too.
 */
export function splitTickerText(text: string, commitAll = false, keepSpaces = false): { complete: string[]; pending: string } {
  const parts = text.split(keepSpaces && !commitAll ? TYPING_SEPARATORS : TICKER_SEPARATORS);
  let pending = "";
  const endsWithSeparator = (keepSpaces && !commitAll ? ENDS_WITH_TYPING_SEPARATOR : ENDS_WITH_SEPARATOR).test(text);
  if (!commitAll && !endsWithSeparator) pending = parts.pop() ?? "";
  // A finished part that still holds spaces (typed as "spy qqq," in the search box) is a list.
  const complete = parts.flatMap((p) => p.split(TICKER_SEPARATORS)).map(normalizeSymbol).filter((s) => s !== "");
  return { complete, pending: pending.trimStart() };
}

/**
 * True for typed text that looks like a company name rather than a list of symbols: inner
 * whitespace and no comma or semicolon ("toyota motor"). Pasted lists and text with commas are
 * lists; a single word ("toyota", "VOD.L") is a symbol as typed.
 */
export function looksLikeName(text: string): boolean {
  const t = text.trim();
  return t !== "" && /\s/.test(t) && !/[,;]/.test(t);
}

/** What the field says about text that looks like a name (see looksLikeName). */
export function nameNotice(text: string): string {
  return `"${text.trim().replace(/\s+/g, " ")}" looks like a name: pick a match from the list, or separate symbols with commas.`;
}

export interface AddOutcome {
  tickers: string[];
  added: string[];
  /** Symbols already in the list (or repeated in the same input). */
  duplicates: string[];
  /** Symbols that did not fit under the limit. */
  dropped: string[];
}

/** Add symbols in order, skipping duplicates and stopping at `max` (the rest is reported). */
export function addTickers(existing: readonly string[], raw: readonly string[], max = MAX_WATCHLIST): AddOutcome {
  const tickers = [...existing];
  const seen = new Set(existing);
  const added: string[] = [];
  const duplicates: string[] = [];
  const dropped: string[] = [];
  for (const entry of raw) {
    const symbol = normalizeSymbol(entry);
    if (symbol === "") continue;
    if (seen.has(symbol)) {
      if (!duplicates.includes(symbol)) duplicates.push(symbol);
      continue;
    }
    seen.add(symbol);
    if (tickers.length < max) {
      tickers.push(symbol);
      added.push(symbol);
    } else {
      dropped.push(symbol);
    }
  }
  return { tickers, added, duplicates, dropped };
}

/** A short announcement of what an addition did ("Added SPY and QQQ. 5 of 10 tickers."). */
export function describeAdd(outcome: AddOutcome, max = MAX_WATCHLIST): string {
  const parts: string[] = [];
  if (outcome.added.length > 0) parts.push(`Added ${listJoin(outcome.added)}.`);
  if (outcome.duplicates.length > 0) {
    parts.push(`${listJoin(outcome.duplicates)} ${outcome.duplicates.length === 1 ? "is" : "are"} already in the list.`);
  }
  if (outcome.dropped.length > 0) parts.push(`Only ${max} tickers fit. Not added: ${listJoin(outcome.dropped)}.`);
  if (parts.length === 0) return "";
  parts.push(`${outcome.tickers.length} of ${max} tickers.`);
  return parts.join(" ");
}

export interface TickerDraft {
  /** The chips, in the order added. */
  tickers: string[];
  /** Text still being typed in the input. */
  text: string;
  /** The last change in words, for a polite live region (null: nothing to say). */
  notice: string | null;
}

export type TickerDraftAction =
  /** `keepSpaces`: the search box (spaces belong to a name being searched; commas still separate). */
  | { type: "input"; text: string; keepSpaces?: boolean }
  | { type: "paste"; text: string }
  | { type: "commit" }
  /** Focus left the field: commit what is typed, unless it looks like a name (kept, with a notice). */
  | { type: "blur" }
  | { type: "remove"; symbol: string }
  | { type: "removeLast" }
  | { type: "add"; symbols: readonly string[] }
  /** A search result was picked: add its symbol (exactly as listed) and clear what was typed to find it. */
  | { type: "pick"; symbol: string }
  | { type: "clear" }
  | { type: "set"; tickers: readonly string[]; silent?: boolean };

export const EMPTY_DRAFT: TickerDraft = { tickers: [], text: "", notice: null };

/**
 * The ticker editor's state machine:
 * - input: typing; a separator (comma, space, semicolon) turns the finished symbols into chips
 *   (with `keepSpaces`, the search box: commas and semicolons only, so names can hold spaces);
 * - paste: every pasted symbol becomes a chip (together with any text already typed);
 * - commit: Enter turns the typed text into chips (spaces separate too);
 * - blur: leaving the field commits too, except text that looks like a name ("toyota motor"),
 *   which stays in the field with a notice (never the chips TOYOTA and MOTOR);
 * - remove / removeLast (Backspace in an empty input) / clear;
 * - pick: a search result (its symbol as listed; the typed search text is cleared);
 * - add: a quick-add group; set: replace the list (e.g. reuse a comparison's tickers; `silent`
 *   for the first-visit prefill, which needs no announcement).
 */
export function tickerDraftReducer(state: TickerDraft, action: TickerDraftAction, max = MAX_WATCHLIST): TickerDraft {
  switch (action.type) {
    case "input": {
      const { complete, pending } = splitTickerText(action.text, false, action.keepSpaces === true);
      if (complete.length === 0) return { ...state, text: action.text, notice: null };
      const outcome = addTickers(state.tickers, complete, max);
      return { tickers: outcome.tickers, text: pending, notice: describeAdd(outcome, max) || null };
    }
    case "paste": {
      const { complete } = splitTickerText(`${state.text} ${action.text}`, true);
      const outcome = addTickers(state.tickers, complete, max);
      return { tickers: outcome.tickers, text: "", notice: describeAdd(outcome, max) || null };
    }
    case "commit": {
      const { complete } = splitTickerText(state.text, true);
      if (complete.length === 0) return state.text === "" ? state : { ...state, text: "", notice: null };
      const outcome = addTickers(state.tickers, complete, max);
      return { tickers: outcome.tickers, text: "", notice: describeAdd(outcome, max) || null };
    }
    case "blur": {
      if (state.text.trim() === "") return state;
      if (looksLikeName(state.text)) {
        const notice = nameNotice(state.text);
        return state.notice === notice ? state : { ...state, notice };
      }
      return tickerDraftReducer(state, { type: "commit" }, max);
    }
    case "remove": {
      if (!state.tickers.includes(action.symbol)) return state;
      const tickers = state.tickers.filter((t) => t !== action.symbol);
      return { ...state, tickers, notice: `Removed ${action.symbol}. ${tickers.length} of ${max} tickers.` };
    }
    case "removeLast": {
      const last = state.tickers[state.tickers.length - 1];
      if (last === undefined || state.text !== "") return state;
      const tickers = state.tickers.slice(0, -1);
      return { ...state, tickers, notice: `Removed ${last}. ${tickers.length} of ${max} tickers.` };
    }
    case "add": {
      const outcome = addTickers(state.tickers, action.symbols, max);
      return { ...state, tickers: outcome.tickers, notice: describeAdd(outcome, max) || null };
    }
    case "pick": {
      const outcome = addTickers(state.tickers, [action.symbol], max);
      return { tickers: outcome.tickers, text: "", notice: describeAdd(outcome, max) || null };
    }
    case "clear":
      return state.tickers.length === 0 && state.text === "" ? state : { tickers: [], text: "", notice: `Removed every ticker. 0 of ${max} tickers.` };
    case "set": {
      const outcome = addTickers([], action.tickers, max);
      const notice = action.silent ? null : `The list now has ${listJoin(outcome.tickers) || "no tickers"}. ${outcome.tickers.length} of ${max} tickers.`;
      return { tickers: outcome.tickers, text: "", notice };
    }
  }
}

/**
 * The tickers a submission would use: the chips plus whatever is still typed. Text that looks like
 * a name ("toyota motor") is not counted: it is never split into symbols (compareBlockReason
 * blocks the submission with `pendingName` instead).
 */
export function draftTickers(state: TickerDraft, max = MAX_WATCHLIST): string[] {
  if (looksLikeName(state.text)) return [...state.tickers];
  return tickerDraftReducer(state, { type: "commit" }, max).tickers;
}

/** The typed text when it looks like a name (a submission waits for a pick), else null. */
export function pendingName(state: Pick<TickerDraft, "text">): string | null {
  return looksLikeName(state.text) ? state.text : null;
}

/** Quick-add shortcuts. A convenience for trying the tool, not a recommendation. */
export interface QuickAddGroup {
  id: string;
  label: string;
  tickers: readonly string[];
}

export const QUICK_ADD_GROUPS: readonly QuickAddGroup[] = [
  { id: "index-etfs", label: "Index ETFs", tickers: ["SPY", "QQQ", "IWM", "DIA"] },
  { id: "mega-caps", label: "Mega caps", tickers: ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META"] },
];

/** True when every symbol of the group is already in the list. */
export function groupIncluded(group: QuickAddGroup, tickers: readonly string[]): boolean {
  return group.tickers.every((t) => tickers.includes(t));
}

// ---------------------------------------------------------------------------------------
// Symbol checks (GET /api/tickers/validate) and server errors
// ---------------------------------------------------------------------------------------

export type TickerCheck =
  | { status: "checking" }
  | { status: "ok"; name: string | null }
  | { status: "invalid"; error: string }
  | { status: "unavailable" };

export function checkFromValidation(result: TickerValidation): TickerCheck {
  if (result.ok) return { status: "ok", name: result.known_name };
  return { status: "invalid", error: result.error ?? "This is not a valid ticker symbol." };
}

/** The chips the server said are not valid symbols, in list order. */
export function invalidTickers(tickers: readonly string[], checks: Readonly<Record<string, TickerCheck | undefined>>): { symbol: string; error: string }[] {
  const out: { symbol: string; error: string }[] = [];
  for (const symbol of tickers) {
    const check = checks[symbol];
    if (check?.status === "invalid") out.push({ symbol, error: check.error });
  }
  return out;
}

const SERVER_TICKER_ERROR = /^Ticker (\d+):\s*(.*)$/s;

/**
 * Split the 422 errors of POST /api/watchlist into per-ticker errors ("Ticker 2: ..." refers to the
 * 2nd submitted symbol) and general ones (form settings, limits).
 */
export function splitServerErrors(errors: readonly string[], submitted: readonly string[]): { byTicker: { symbol: string; text: string }[]; general: string[] } {
  const byTicker: { symbol: string; text: string }[] = [];
  const general: string[] = [];
  for (const error of errors) {
    const m = SERVER_TICKER_ERROR.exec(error.trim());
    const symbol = m ? submitted[Number(m[1]) - 1] : undefined;
    if (m && symbol !== undefined) byTicker.push({ symbol, text: m[2] ?? "" });
    else general.push(error);
  }
  return { byTicker, general };
}

// ---------------------------------------------------------------------------------------
// Can "Compare" run?
// ---------------------------------------------------------------------------------------

export interface CompareGate {
  tickers: number;
  invalid: readonly string[];
  /** A single-ticker analysis is running or being submitted. */
  busy: boolean;
  /** A comparison is queued or running on the server. */
  batchRunning: boolean;
  submitting: boolean;
  /**
   * Text still in the field that looks like a name (pendingName): it is not split into symbols,
   * so the submission waits until a match is picked or the symbols are separated by commas.
   */
  pendingName?: string | null;
}

/** Why "Compare" cannot start now, in plain words; null when it can. */
export function compareBlockReason(gate: CompareGate): string | null {
  if (gate.submitting) return "Sending the request…";
  if (gate.busy) {
    return "A single-ticker analysis is running in the research setup. The server runs one analysis at a time, so Compare unlocks when it finishes.";
  }
  if (gate.batchRunning) return "A comparison is running. You can start another one when it has finished.";
  if (gate.pendingName && looksLikeName(gate.pendingName)) return nameNotice(gate.pendingName);
  if (gate.tickers === 0) return "Add at least one ticker to compare.";
  if (gate.invalid.length > 0) {
    const n = gate.invalid.length;
    return `Remove or correct ${listJoin(gate.invalid)} first: ${n === 1 ? "it is not a valid symbol" : "they are not valid symbols"}.`;
  }
  return null;
}

export function compareButtonLabel(n: number): string {
  return n <= 0 ? "Compare" : `Compare ${plural(n, "ticker")}`;
}

// ---------------------------------------------------------------------------------------
// Draft persistence (per browser; a convenience only)
// ---------------------------------------------------------------------------------------

export const COMPARE_DRAFT_KEY = "aqrt.compare.draft.v1";

export interface StoredCompareDraft {
  tickers: string[];
  horizon: PresetHorizon | null;
  mode: FormInputs["mode"] | null;
}

/** Validate a stored draft (anything malformed falls back field by field). */
export function parseStoredDraft(value: unknown, max = MAX_WATCHLIST): StoredCompareDraft {
  const v = (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
  const raw = Array.isArray(v.tickers) ? v.tickers.filter((t): t is string => typeof t === "string") : [];
  return {
    tickers: addTickers([], raw, max).tickers,
    horizon: v.horizon === 5 || v.horizon === 20 ? v.horizon : null,
    mode: v.mode === "market" || v.mode === "synthetic" ? v.mode : null,
  };
}

// ---------------------------------------------------------------------------------------
// Which comparison to show
// ---------------------------------------------------------------------------------------

/** The requested comparison, else the running one, else the newest finished one. */
export function pickBatchId(requested: string | null | undefined, index: WatchlistIndex | null | undefined): string | null {
  const wanted = (requested ?? "").trim();
  if (wanted !== "") return wanted;
  return index?.active?.batch_id ?? index?.recent[0]?.batch_id ?? null;
}

/** Every comparison the index knows, running first, then newest first (unique ids). */
export function knownBatches(index: WatchlistIndex | null | undefined): WatchlistBatch[] {
  if (!index) return [];
  const out: WatchlistBatch[] = [];
  const seen = new Set<string>();
  for (const batch of [index.active, ...index.recent]) {
    if (!batch || seen.has(batch.batch_id)) continue;
    seen.add(batch.batch_id);
    out.push(batch);
  }
  return out;
}

export function findBatch(index: WatchlistIndex | null | undefined, batchId: string | null): WatchlistBatch | null {
  if (!batchId) return null;
  return knownBatches(index).find((b) => b.batch_id === batchId) ?? null;
}

/** "SPY, QQQ, IWM" or "SPY, QQQ, IWM, DIA and 3 more". */
export function batchTickersText(batch: Pick<WatchlistBatch, "rows">, shown = 4): string {
  const symbols = batch.rows.map((r) => r.ticker);
  if (symbols.length <= shown + 1) return symbols.join(", ");
  return `${symbols.slice(0, shown).join(", ")} and ${symbols.length - shown} more`;
}

export function dataSourceLabel(mode: WatchlistBatch["mode"] | FormInputs["mode"]): string {
  return mode === "synthetic" ? "Offline demo (synthetic data)" : "Market data (end-of-day)";
}

/** "Next 20 trading days · Market data (end-of-day) · started 2026-09-30 19:33 UTC". */
export function batchMetaText(batch: Pick<WatchlistBatch, "horizon" | "mode" | "created_at">): string {
  return `${presetLabel(batch.horizon)} · ${dataSourceLabel(batch.mode)} · started ${fmtDateTimeUtc(batch.created_at)}`;
}

// ---------------------------------------------------------------------------------------
// Progress of a comparison
// ---------------------------------------------------------------------------------------

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));

/** Whole percent of the whole comparison (100 once it is done). */
export function batchPct(batch: Pick<WatchlistBatch, "status" | "progress">): number {
  if (batch.status === "done") return 100;
  const p = toFiniteNumber(batch.progress);
  return Math.round(clamp01(p ?? 0) * 100);
}

/**
 * Progress (0..1) of the row being analysed: the server reports progress = (rows finished + the
 * current row's fraction) / rows, and rows run in order, so the row at `index` has done
 * progress * rows - index. Null for rows that are not running.
 */
export function rowFraction(batch: Pick<WatchlistBatch, "progress" | "rows">, index: number): number | null {
  const row = batch.rows[index];
  if (!row || row.status !== "running") return null;
  const p = toFiniteNumber(batch.progress) ?? 0;
  return clamp01(p * batch.rows.length - index);
}

export interface BatchMessage {
  ticker: string;
  position: number;
  total: number;
  step: string;
}

const BATCH_MESSAGE = /^(.+?) \((\d+) of (\d+)\):\s*(.*)$/s;

/** "QQQ (2 of 3): Walk-forward forecasts, 20-session horizon" -> its parts (null otherwise). */
export function parseBatchMessage(message: string | null | undefined): BatchMessage | null {
  const m = BATCH_MESSAGE.exec((message ?? "").trim());
  if (!m) return null;
  return { ticker: m[1] as string, position: Number(m[2]), total: Number(m[3]), step: (m[4] ?? "").trim() };
}

/**
 * The plain step the running row is at ("Training forecasts (20-trading-day forecast: model fit 12 of 48)"),
 * from the batch message; null when nothing runs. Without `withDetail` only the step's label
 * ("Training forecasts"), which changes a few times per ticker (for the live region).
 */
export function currentStepText(batch: Pick<WatchlistBatch, "status" | "message" | "progress" | "rows" | "mode">, withDetail = true): string | null {
  if (isBatchTerminal(batch)) return null;
  const parsed = parseBatchMessage(batch.message);
  if (!parsed) return null;
  const step = parsed.step.toLowerCase();
  if (step === "starting" || step === "") return "Starting";
  if (step === "done") return "Finished";
  if (step === "failed") return "Could not be analysed";
  const index = batch.rows.findIndex((r) => r.status === "running");
  const fraction = index >= 0 ? rowFraction(batch, index) : null;
  const plain = progressStep({ message: parsed.step, progress: fraction, status: "running", mode: batch.mode });
  return withDetail && plain.detail ? `${plain.label} (${plain.detail})` : plain.label;
}

/** The running row, if any. */
export function runningRow(batch: Pick<WatchlistBatch, "rows">): WatchlistRow | null {
  return batch.rows.find((r) => r.status === "running") ?? null;
}

/** One headline for the comparison's state. */
export function batchHeadline(batch: WatchlistBatch): string {
  const n = batch.rows.length;
  const counts = batchCounts(batch);
  const finished = counts.done + counts.failed;
  switch (batch.status) {
    case "queued":
      return `Waiting to start: ${plural(n, "ticker")}`;
    case "running":
      return `Comparing ${plural(n, "ticker")}: ${finished} of ${n} finished`;
    case "done":
      return counts.failed === 0
        ? `Compared ${plural(n, "ticker")}: all analysed`
        : `Compared ${plural(n, "ticker")}: ${counts.done} analysed, ${counts.failed} could not be analysed`;
    case "failed":
      if (counts.done > 0) return `The comparison stopped early: ${counts.done} of ${n} analysed`;
      return n === 1 ? "The comparison stopped: the ticker could not be analysed" : `The comparison stopped: none of the ${n} tickers could be analysed`;
  }
}

/**
 * A short status sentence for a polite live region. It changes when a row starts or finishes or
 * the plain step changes (a few times per ticker), not with every percent or model fit, so screen
 * readers are not flooded.
 */
export function liveStatusText(batch: WatchlistBatch): string {
  const head = batchHeadline(batch);
  if (batch.status !== "running") return `${head}.`;
  const row = runningRow(batch);
  const step = currentStepText(batch, false);
  return row ? `${head}. Now analysing ${row.ticker}${step ? `: ${step}` : ""}.` : `${head}.`;
}

// ---------------------------------------------------------------------------------------
// Row display
// ---------------------------------------------------------------------------------------

export type RowTone = "waiting" | "running" | "done" | "failed";

export interface RowStatusView {
  tone: RowTone;
  /** Short badge text: "Waiting", "Analysing 45 %", "Done", "Failed". */
  label: string;
  /** Whole percent for a running row (null otherwise). */
  pct: number | null;
}

export function rowStatus(batch: Pick<WatchlistBatch, "progress" | "rows">, index: number): RowStatusView {
  const row = batch.rows[index];
  switch (row?.status) {
    case "running": {
      const f = rowFraction(batch, index);
      const pct = f === null ? null : Math.round(f * 100);
      return { tone: "running", label: pct === null ? "Analysing" : `Analysing ${pct}${UNIT_SPACE}%`, pct };
    }
    case "done":
      return { tone: "done", label: "Done", pct: null };
    case "failed":
      return { tone: "failed", label: "Failed", pct: null };
    default:
      return { tone: "waiting", label: "Waiting", pct: null };
  }
}

/** "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "101st". */
export function ordinal(n: number): string {
  const k = Math.trunc(n);
  const mod100 = Math.abs(k) % 100;
  const mod10 = Math.abs(k) % 10;
  const suffix = mod100 >= 11 && mod100 <= 13 ? "th" : mod10 === 1 ? "st" : mod10 === 2 ? "nd" : mod10 === 3 ? "rd" : "th";
  return `${k}${suffix}`;
}

/**
 * "53rd percentile". Rounded DOWN, as the backend's sentences are, so the number never crosses a
 * level threshold (74.9 reads "74th", which is still "About normal", not "75th").
 */
export function fmtPercentile(p: number | null | undefined): string {
  const x = toFiniteNumber(p);
  if (x === null) return NA;
  return `${ordinal(Math.floor(Math.min(100, Math.max(0, x))))} percentile`;
}

/** Position (0..100) of the marker on the "vs own history" bar; null when missing. */
export function percentileMarker(p: number | null | undefined): number | null {
  const x = toFiniteNumber(p);
  return x === null ? null : Math.min(100, Math.max(0, x));
}

/** The level thresholds of the brief (percentiles of the stock's own history). */
export const LEVEL_THRESHOLDS = [25, 75, 90] as const;

export function levelLabel(level: VolLevel | null | undefined): string {
  return level ? VOL_LEVEL_LABELS[level] : NA;
}

export function evidenceLabel(grade: EvidenceGrade | null | undefined, label?: string | null): string {
  if (label) return label;
  return grade ? EVIDENCE_LABELS[grade] : NA;
}

/**
 * The short unit words of a row's prices, shown under the last close: the ISO code ("USD", "JPY"),
 * the provider's minor-unit code ("GBp", explained by the amount's tooltip), "simulated price
 * units" on synthetic rows, or "currency not reported" when the provider sent none.
 */
export function currencyUnitText(currency: string | null | undefined, synthetic: boolean): string {
  const info = currencyInfo(currency, synthetic);
  switch (info.kind) {
    case "synthetic":
      return SIMULATED_UNITS;
    case "none":
      return "currency not reported";
    default:
      return info.short;
  }
}

/**
 * Last close for display, in the row's listing currency (lib/money.ts formatPrice: a quoted price
 * keeps at least two decimals): "$866.65" / "USD", "122.70p" / "GBp", "¥2,845.50" / "JPY";
 * synthetic rows: "866.65" / "simulated price units". Never "$" for a non-USD listing.
 */
export function fmtLastClose(row: Pick<WatchlistRow, "last_close" | "is_synthetic"> & { currency?: string | null }): { price: string; unit: string | null } {
  if (toFiniteNumber(row.last_close) === null) return { price: NA, unit: null };
  return {
    price: formatPrice(row.last_close, row.currency ?? null, { synthetic: row.is_synthetic }),
    unit: currencyUnitText(row.currency ?? null, row.is_synthetic),
  };
}

// ---------------------------------------------------------------------------------------
// Analysis tiers of the rows (full / short-history / basic)
// ---------------------------------------------------------------------------------------

/** A basic row has no model: its volatility is the simple EWMA estimate (no range, regime or evidence). */
export function isEstimateRow(row: Pick<WatchlistRow, "tier">): boolean {
  return row.tier === "basic";
}

/** Label of the volatility value on a row's card ("Forecast volatility" or "Simple estimate (EWMA)"). */
export function volLabel(row: Pick<WatchlistRow, "tier">): string {
  return isEstimateRow(row) ? "Simple estimate (EWMA)" : "Forecast volatility";
}

/** The line under the volatility: "range 15.0 to 30.0 %", or why there is none. */
export function volSubText(row: Pick<WatchlistRow, "tier" | "lower" | "upper">): string {
  if (isEstimateRow(row)) return "simple estimate (EWMA), not a tested forecast; no range";
  const range = fmtVolRange(row.lower, row.upper);
  return range === NA ? NA : `range ${range}`;
}

/** The market-regime cell: the state and its probability, or "Not available" with the reason. */
export function regimeCell(row: Pick<WatchlistRow, "tier" | "regime_display" | "regime_probability">): { text: string; sub: string } {
  if (row.regime_display) {
    const p = fmtProbability(row.regime_probability);
    return { text: row.regime_display, sub: p === NA ? NA : `${p} model probability` };
  }
  if (row.tier === "basic") return { text: "Not available", sub: "not part of a basic analysis" };
  if (row.tier === "short") return { text: "Not available", sub: "not included: the history is too short for the regime model" };
  return { text: NA, sub: NA };
}

/** The line under the evidence grade of a basic row (no model, so nothing was tested). */
export function evidenceSubText(row: Pick<WatchlistRow, "tier">): string | null {
  return isEstimateRow(row) ? "no model to test in a basic analysis" : null;
}

/**
 * One plain note above the results when some rows are shorter analyses (null when every analysed
 * row is a full one), e.g. "ARM is a short-history analysis: less reliable, fewer test points.
 * CRCL is a basic analysis: no machine-learning model, so its numbers are simple estimates (EWMA)
 * with no range, regime or evidence."
 */
export function tierNote(rows: readonly Pick<WatchlistRow, "ticker" | "tier" | "status">[]): string | null {
  const done = rows.filter((r) => r.status === "done");
  const short = done.filter((r) => r.tier === "short").map((r) => r.ticker);
  const basic = done.filter((r) => r.tier === "basic").map((r) => r.ticker);
  const parts: string[] = [];
  if (short.length > 0) {
    parts.push(
      `${listJoin(short)} ${short.length === 1 ? "is a short-history analysis" : "are short-history analyses"}: less reliable, because the model was tested on fewer points.`,
    );
  }
  if (basic.length > 0) {
    parts.push(
      `${listJoin(basic)} ${basic.length === 1 ? "is a basic analysis" : "are basic analyses"}: no machine-learning model, so ${basic.length === 1 ? "its" : "their"} numbers are simple estimates (EWMA) with no range, regime or evidence.`,
    );
  }
  return parts.length > 0 ? parts.join(" ") : null;
}

/** "15.0 to 30.0 %" (the forecast's interval), "n/a" when a bound is missing. */
export function fmtVolRange(lower: number | null | undefined, upper: number | null | undefined): string {
  const lo = toFiniteNumber(lower);
  const hi = toFiniteNumber(upper);
  if (lo === null || hi === null) return NA;
  return `${fmtNumber(lo * 100, 1)} to ${fmtVol(hi)}`;
}

/** "±6.7 %" (one standard deviation over the horizon, either direction). */
export function fmtMove(pct: number | null | undefined): string {
  const x = toFiniteNumber(pct);
  return x === null ? NA : `±${fmtFractionPct(Math.abs(x), 1)}`;
}

/** "93 %" (membership probability inside the regime model). */
export function fmtProbability(p: number | null | undefined): string {
  return fmtFractionPct(p, 0);
}

export { fmtDate, fmtVol };

/**
 * A failed row's server text ("{title}: {text} {advice}", src/api/jobs.py row_error_text) split
 * at the first ": " into a short head (the failure title) and the rest (the full explanation).
 * Without ": ", or with an implausibly long head, the whole text is the head and there is no rest.
 */
export function splitRowError(error: string | null | undefined): { head: string; rest: string | null } {
  const text = (error ?? "").trim();
  const at = text.indexOf(": ");
  if (at <= 0 || at > 80) return { head: text, rest: null };
  const rest = text.slice(at + 2).trim();
  return { head: text.slice(0, at).trim(), rest: rest === "" ? null : rest };
}

// ---------------------------------------------------------------------------------------
// Sorting
// ---------------------------------------------------------------------------------------

export type SortState = { key: WatchlistSortKey; dir: "asc" | "desc" } | null;

export interface SortOption {
  key: WatchlistSortKey;
  label: string;
  /** Wording of each direction ("highest first"). */
  desc: string;
  asc: string;
  /** The direction a first click on the column header uses. */
  first: "asc" | "desc";
  /** Shown in Detailed mode only (its column is Detailed-only). */
  detailedOnly?: boolean;
}

export const SORT_OPTIONS: readonly SortOption[] = [
  { key: "ticker", label: "Ticker", desc: "Z to A", asc: "A to Z", first: "asc" },
  { key: "forecast_vol", label: "Forecast volatility", desc: "highest first", asc: "lowest first", first: "desc" },
  { key: "trailing_vol_20", label: "Last 20 trading days volatility", desc: "highest first", asc: "lowest first", first: "desc", detailedOnly: true },
  { key: "vol_level", label: "Level vs own history", desc: "much higher than usual first", asc: "lower than usual first", first: "desc" },
  { key: "forecast_percentile", label: "Percentile vs own history", desc: "highest first", asc: "lowest first", first: "desc" },
  { key: "expected_move_pct", label: "Typical move", desc: "largest first", asc: "smallest first", first: "desc" },
  { key: "regime_probability", label: "Regime probability", desc: "highest first", asc: "lowest first", first: "desc" },
  { key: "evidence_grade", label: "Evidence", desc: "stronger first", asc: "weak first", first: "desc" },
];

export function sortOption(key: WatchlistSortKey): SortOption {
  return SORT_OPTIONS.find((o) => o.key === key) ?? (SORT_OPTIONS[0] as SortOption);
}

/** The forecast-volatility sort's label when basic rows (simple EWMA estimates) are ranked among forecasts. */
export const FORECAST_VOL_MIXED_LABEL = "Forecast volatility (simple estimate for basic rows)";
/** The forecast-volatility column's extra sub-label when the batch has basic rows. */
export const FORECAST_VOL_ESTIMATE_SUB = "simple estimate (EWMA) for basic rows";

/** True when an analysed row of the batch is a basic analysis (its volatility is a simple estimate). */
export function hasEstimateRows(rows: readonly Pick<WatchlistRow, "tier" | "status">[]): boolean {
  return rows.some((r) => r.status === "done" && isEstimateRow(r));
}

/**
 * A sort option's label. With basic rows in the batch, sorting by forecast volatility ranks their
 * simple estimates (EWMA) among the tested forecasts, so the label says so.
 */
export function sortOptionLabel(option: Pick<SortOption, "key" | "label">, hasEstimates = false): string {
  return option.key === "forecast_vol" && hasEstimates ? FORECAST_VOL_MIXED_LABEL : option.label;
}

/** Column header click: first direction, then the other, then back to the order added. */
export function nextHeaderSort(current: SortState, key: WatchlistSortKey): SortState {
  const first = sortOption(key).first;
  if (!current || current.key !== key) return { key, dir: first };
  if (current.dir === first) return { key, dir: first === "desc" ? "asc" : "desc" };
  return null;
}

export function sortRows(rows: readonly WatchlistRow[], sort: SortState): WatchlistRow[] {
  return sort ? sortWatchlistRows(rows, sort.key, sort.dir) : [...rows];
}

/**
 * "Sorted by forecast volatility, highest first." / "In the order added." With basic rows in the
 * batch (`hasEstimates`): "Sorted by forecast volatility (simple estimate for basic rows), ...".
 */
export function sortDescription(sort: SortState, hasEstimates = false): string {
  if (!sort) return "In the order added.";
  const option = sortOption(sort.key);
  const label = sortOptionLabel(option, hasEstimates);
  return `Sorted by ${label.charAt(0).toLowerCase()}${label.slice(1)}, ${sort.dir === "desc" ? option.desc : option.asc}. Rows without a value are listed last.`;
}

/** aria-sort of a column header. */
export function ariaSort(sort: SortState, key: WatchlistSortKey): "ascending" | "descending" | undefined {
  if (!sort || sort.key !== key) return undefined;
  return sort.dir === "asc" ? "ascending" : "descending";
}

/** Parse a "key:dir" select value ("" = the order added). */
export function parseSortValue(value: string): SortState {
  const [key, dir] = value.split(":");
  if (!key || (dir !== "asc" && dir !== "desc")) return null;
  const option = SORT_OPTIONS.find((o) => o.key === key);
  return option ? { key: option.key, dir } : null;
}

export function sortValue(sort: SortState): string {
  return sort ? `${sort.key}:${sort.dir}` : "";
}

// ---------------------------------------------------------------------------------------
// Settings summary
// ---------------------------------------------------------------------------------------

/** What the other rows' settings are (they come from the research setup). */
export function templateSummary(settings: Pick<FormInputs, "start" | "end" | "model" | "target_vol_pct">, modelLabel?: string | null): string {
  const model = modelLabel ?? settings.model;
  return `Other settings come from the research setup: data from ${fmtDate(settings.start)} to ${fmtDate(settings.end)}, model ${model}, backtest target ${fmtNumber(settings.target_vol_pct, 0)}${UNIT_SPACE}% a year.`;
}
