/**
 * Pure helpers of the backtest view. They only look up, re-arrange or slice what the API sent
 * (the pipeline's numbers); nothing is recomputed.
 */
import type { Cell, Column, Option, Table } from "../../api/types.ts";
import { toFiniteNumber } from "../../lib/format.ts";
import { currencyInfo } from "../../lib/money.ts";

/**
 * One sentence naming the unit of the backtest's money amounts: the listing currency (the
 * provider's code, unchanged, with its plain name), simulated price units on synthetic runs, or
 * that the provider reported no currency. `what` names the amounts ("Costs and portfolio values").
 */
export function moneyUnitSentence(what: string, currency: string | null | undefined, synthetic: boolean): string {
  const info = currencyInfo(currency, synthetic);
  if (info.kind === "synthetic") return `${what} are in simulated price units (synthetic demo data, not money).`;
  if (info.kind === "none") return `${what} are in ${info.label}.`;
  return `${what} are in the listing currency: ${info.label}.`;
}

/** The row of a strategy × metric table for a strategy key (rows carry `strategy_key`). */
export function strategyRow(table: Table | null | undefined, key: string): Record<string, Cell> | null {
  if (!table) return null;
  return table.rows.find((r) => r.strategy_key === key) ?? null;
}

export function columnOf(table: Table | null | undefined, key: string): Column | null {
  return table?.columns.find((c) => c.key === key) ?? null;
}

/** "**Prices.** ... **Costs.** ..." first paragraph of the conventions (shown outside the disclosure). */
export function pricesAndCostsParagraph(conventionsMd: string): string | null {
  const first = conventionsMd.split(/\n\s*\n/, 1)[0]?.trim() ?? "";
  return /^\*\*Prices\.\*\*/.test(first) ? first : null;
}

/**
 * Cost sensitivity for one metric as a wide table: one row per cost level, one column per
 * strategy (the long table's values unchanged, the column format taken from the metric column).
 */
export function pivotCostTable(table: Table, metric: string, strategies: Option[]): Table | null {
  const metricCol = columnOf(table, metric);
  const costCol = columnOf(table, "cost_bps");
  if (!metricCol || !costCol) return null;
  const keys = strategies.map((s) => s.value);
  const byCost = new Map<number, Record<string, Cell>>();
  for (const row of table.rows) {
    const cost = toFiniteNumber(row.cost_bps);
    if (cost === null) continue;
    const key = typeof row.strategy_key === "string" ? row.strategy_key : strategies.find((s) => s.label === row.strategy)?.value;
    if (!key) continue;
    const out = byCost.get(cost) ?? { cost_bps: cost };
    out[key] = row[metric] ?? null;
    byCost.set(cost, out);
  }
  const rows = [...byCost.entries()].sort((a, b) => a[0] - b[0]).map(([, row]) => row);
  const columns: Column[] = [
    { ...costCol },
    ...strategies
      .filter((s) => keys.includes(s.value))
      .map((s) => ({
        key: s.value,
        label: s.label,
        kind: metricCol.kind,
        digits: metricCol.digits ?? null,
        signed: metricCol.signed ?? false,
        better: metricCol.better ?? null,
        help: metricCol.help ?? null,
      })),
  ];
  return {
    id: `cost_${metric}`,
    title: `${metricCol.label} by cost level`,
    caption: `${metricCol.label} of each strategy at each illustrative cost per side, net of costs.`,
    columns,
    rows,
    notes: null,
    provenance: table.provenance ?? "simulated",
  };
}

/** Parse a per-cell note key ("3.cost", "3:cost", ...) into row index and column key. */
export function parseNoteKey(key: string): { row: number; column: string } | null {
  const m = /^(\d+)[.:|/,](.+)$/.exec(key);
  if (!m || m[1] === undefined || m[2] === undefined) return null;
  return { row: Number(m[1]), column: m[2] };
}

/**
 * Rows [start, end) of a table, with per-cell notes re-indexed to the slice (notes on other rows
 * are dropped from the slice; column-level notes are kept).
 */
export function sliceTable(table: Table, start: number, end: number): Table {
  const notes = table.notes ?? null;
  let sliced: Record<string, string> | null = null;
  if (notes) {
    sliced = {};
    for (const [key, text] of Object.entries(notes)) {
      const parsed = parseNoteKey(key);
      if (parsed === null) sliced[key] = text;
      else if (parsed.row >= start && parsed.row < end) sliced[`${parsed.row - start}.${parsed.column}`] = text;
    }
  }
  return { ...table, rows: table.rows.slice(start, end), notes: sliced };
}
