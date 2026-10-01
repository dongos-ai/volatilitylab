/**
 * Watchlist / compare helpers (pure; tested in tests/): ticker-list parsing, plain labels of the
 * volatility level and evidence grade, and the sort order of the results table. No numbers are
 * computed here: every value in a row comes from the API (src/reporting/glance.py).
 */
import type { EvidenceGrade, VolLevel, WatchlistBatch, WatchlistRow } from "../api/types.ts";

/** The API accepts 1..10 tickers per batch. */
export const MAX_WATCHLIST = 10;

/**
 * Split pasted text ("spy, qqq aapl;NVDA") into symbols: trimmed, ASCII letters upper-cased (as the
 * server does), de-duplicated, order kept. No symbol is substituted or corrected: non-ASCII
 * characters are left as typed (JavaScript's toUpperCase would turn "straße" into "STRASSE") so
 * the server's validation rejects them visibly.
 */
/** Upper-case ASCII a-z only; every other character is kept exactly as typed. */
export function asciiUpper(text: string): string {
  return text.replace(/[a-z]/g, (c) => c.toUpperCase());
}

export function parseTickerList(text: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const part of text.split(/[\s,;]+/)) {
    const symbol = asciiUpper(part.trim());
    if (symbol === "" || seen.has(symbol)) continue;
    seen.add(symbol);
    out.push(symbol);
  }
  return out;
}

/** Add symbols to a list without duplicates, up to `max`; `dropped` lists what did not fit. */
export function mergeTickers(existing: readonly string[], added: readonly string[], max = MAX_WATCHLIST): { tickers: string[]; dropped: string[] } {
  const tickers = [...existing];
  const seen = new Set(existing.map((t) => asciiUpper(t)));
  const dropped: string[] = [];
  for (const raw of added) {
    const symbol = asciiUpper(raw.trim());
    if (symbol === "" || seen.has(symbol)) continue;
    seen.add(symbol);
    if (tickers.length < max) tickers.push(symbol);
    else dropped.push(symbol);
  }
  return { tickers, dropped };
}

/** Plain words for the forecast's position within the stock's own history (brief: VolLevel). */
export const VOL_LEVEL_LABELS: Readonly<Record<VolLevel, string>> = {
  low: "Lower than usual",
  normal: "About normal",
  elevated: "Higher than usual",
  high: "Much higher than usual",
};

export const EVIDENCE_LABELS: Readonly<Record<EvidenceGrade, string>> = {
  stronger: "Stronger evidence",
  mixed: "Mixed evidence",
  weak: "Weak evidence",
  unavailable: "Not available",
};

/** Sort ranks: calm -> stressed; weak -> stronger ("not available" sorts with missing values). */
export const VOL_LEVEL_RANK: Readonly<Record<VolLevel, number>> = { low: 0, normal: 1, elevated: 2, high: 3 };
export const EVIDENCE_RANK: Readonly<Record<EvidenceGrade, number | null>> = { weak: 0, mixed: 1, stronger: 2, unavailable: null };

export type WatchlistSortKey =
  | "ticker"
  | "forecast_vol"
  | "trailing_vol_20"
  | "vol_level"
  | "forecast_percentile"
  | "expected_move_pct"
  | "regime_probability"
  | "evidence_grade";

function sortValue(row: WatchlistRow, key: WatchlistSortKey): number | string | null {
  switch (key) {
    case "ticker":
      return row.ticker;
    case "vol_level":
      return row.vol_level ? VOL_LEVEL_RANK[row.vol_level] : null;
    case "evidence_grade":
      return row.evidence_grade ? EVIDENCE_RANK[row.evidence_grade] : null;
    default: {
      const v = row[key];
      return typeof v === "number" && Number.isFinite(v) ? v : null;
    }
  }
}

/**
 * Rows sorted by `key` (a new array). Missing values (failed or pending rows, "not available")
 * always sort last in both directions; ties keep the batch order.
 */
export function sortWatchlistRows(rows: readonly WatchlistRow[], key: WatchlistSortKey, dir: "asc" | "desc"): WatchlistRow[] {
  const sign = dir === "asc" ? 1 : -1;
  return rows
    .map((row, index) => ({ row, index, value: sortValue(row, key) }))
    .sort((a, b) => {
      if (a.value === null && b.value === null) return a.index - b.index;
      if (a.value === null) return 1;
      if (b.value === null) return -1;
      const cmp =
        typeof a.value === "number" && typeof b.value === "number"
          ? a.value - b.value
          : String(a.value).localeCompare(String(b.value));
      return cmp !== 0 ? sign * cmp : a.index - b.index;
    })
    .map((x) => x.row);
}

export function isBatchTerminal(batch: Pick<WatchlistBatch, "status"> | null | undefined): boolean {
  return batch?.status === "done" || batch?.status === "failed";
}

/** Counts per row status, e.g. for "3 of 5 done, 1 failed". */
export function batchCounts(batch: Pick<WatchlistBatch, "rows">): Record<WatchlistRow["status"], number> {
  const counts: Record<WatchlistRow["status"], number> = { pending: 0, running: 0, done: 0, failed: 0 };
  for (const row of batch.rows) counts[row.status] += 1;
  return counts;
}
