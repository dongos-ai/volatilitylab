/**
 * Display helpers of the regimes view. Pure functions: they only format or re-arrange what the
 * API sent; no value is recomputed.
 */
import type { Cell, Table } from "../../api/types.ts";
import { NA, UNIT_SPACE, fmtFractionPct, toFiniteNumber } from "../../lib/format.ts";

/**
 * A membership probability as a percentage with two decimals. Tiny non-zero values say so
 * ("< 0.01 %") instead of rounding to a misleading "0.00 %", and values just below 1 read
 * "> 99.99 %" instead of "100.00 %".
 */
export function fmtProbability(value: unknown): string {
  const p = toFiniteNumber(value);
  if (p === null) return NA;
  if (p > 0 && p < 0.00005) return `<${UNIT_SPACE}0.01${UNIT_SPACE}%`;
  if (p < 1 && p >= 0.99995) return `>${UNIT_SPACE}99.99${UNIT_SPACE}%`;
  return fmtFractionPct(p, 2);
}

/** The table without the given columns (rows keep every key; unknown keys are ignored). */
export function withoutColumns(table: Table, keys: readonly string[]): Table {
  const drop = new Set(keys);
  return { ...table, columns: table.columns.filter((c) => !drop.has(c.key)) };
}

/**
 * The refit table's `state_labels` cells hold a JSON object ({"S1": "Low-vol uptrend", ...}).
 * Show it as readable text ("S1 Low-vol uptrend; S2 ..."); anything else is kept unchanged.
 */
export function readableStateLabels(value: Cell): Cell {
  if (typeof value !== "string" || !value.trim().startsWith("{")) return value;
  try {
    const parsed = JSON.parse(value) as unknown;
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) return value;
    const parts = Object.entries(parsed as Record<string, unknown>).map(([id, label]) => `${id} ${String(label)}`);
    return parts.length > 0 ? parts.join("; ") : value;
  } catch {
    return value;
  }
}

/**
 * The refit table for display: readable state labels, moved to the last column so that long
 * text can wrap there while the dates and numbers stay aligned.
 */
export function refitsForDisplay(table: Table): Table {
  const labels = table.columns.find((c) => c.key === "state_labels");
  if (!labels) return table;
  return {
    ...table,
    columns: [...table.columns.filter((c) => c.key !== "state_labels"), labels],
    rows: table.rows.map((row) => ({ ...row, state_labels: readableStateLabels(row.state_labels ?? null) })),
  };
}

/** Number of refits flagged with a relabel warning (rows whose `relabel_warning` is true). */
export function flaggedRefits(table: Table): number {
  return table.rows.filter((row) => row.relabel_warning === true).length;
}
