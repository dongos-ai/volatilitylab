/**
 * A strategy × metric contract Table shown transposed: one row per metric, one column per
 * strategy. With three strategies and up to sixteen metrics this reads without sideways scrolling
 * (the shared MetricTable lays tables out as sent, which would be 16 columns wide).
 *
 * Formatting and conventions are the shared ones: values are formatted by the metric column's
 * kind and digits (lib/format), signed values carry an explicit sign AND an up/down icon, missing
 * values read "n/a" ("not available" to screen readers), "Lower/Higher is better" hints, help
 * tooltips, and per-cell notes (e.g. why a metric is not available) as numbered footnotes. The
 * structure is the shared MetricTable's: the caption sits above the scroll region and labels the
 * table, and footnote markers are buttons that move focus to their note (never #anchors, which
 * belong to the router).
 *
 * Money ("currency" columns such as total costs) is shown in the listing currency when `currency`
 * is given (lib/money formatMoney: "$1,234.50", "1,234.50p", simulated price units on synthetic
 * runs), and the unit is named under the table when it needs words, as the shared MetricTable does.
 */
import { useCallback, useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import type { Cell, Column, Table } from "../../api/types";
import { DirectionIcon, FootnoteRef, HelpTip, Markdown, ProvenanceMark, focusFootnote } from "../../components";
import { formatCell, type Formatted } from "../../lib/format";
import { currencyInfo, formatMoney } from "../../lib/money";
import { parseNoteKey } from "./backtestData";

export interface StrategyMetricsTableProps {
  table: Table;
  /** Caption text (defaults to table.caption, then table.title). */
  caption?: ReactNode;
  /** Header of the metric column. */
  metricHeader?: string;
  /** Key of the column naming each strategy (default: the first column). */
  labelKey?: string;
  dense?: boolean;
  /** The values derive from synthetic demo data (the caption's mark says so; money is in simulated price units). */
  synthetic?: boolean;
  /**
   * Listing currency of the "currency" columns (StatusStrip.currency, unchanged: "USD", "GBp", ...;
   * null on synthetic runs). Omit for the former US-dollar formatting.
   */
  currency?: string | null;
  className?: string;
  emptyText?: string;
}

/** Listing currency of the money cells (null context: the former formatting). */
export interface MoneyContext {
  currency: string | null;
  synthetic: boolean;
}

/** A cell's display text: money columns in the listing currency when a money context is given. */
export function formatStrategyCell(value: Cell | undefined, column: Column, money?: MoneyContext | null): Formatted {
  const f = formatCell(value, column);
  if (!money || column.kind !== "currency" || !f.numeric || f.missing) return f;
  return { ...f, text: formatMoney(value, money.currency, { digits: column.digits ?? 0, signed: column.signed === true, synthetic: money.synthetic }) };
}

interface Footnote {
  n: number;
  text: string;
}

/** One formatted value (sign + icon for signed columns, "n/a" for missing values; money in the listing currency). */
export function CellValue({ value, column, money }: { value: Cell | undefined; column: Column; money?: MoneyContext | null }) {
  const f = formatStrategyCell(value, column, money);
  if (f.missing) {
    return (
      <span className="cell-na">
        <span aria-hidden="true">n/a</span>
        <span className="visually-hidden">not available</span>
      </span>
    );
  }
  if (column.signed && f.direction !== "none") {
    return (
      <span className={`cell-signed cell-signed--${f.direction}`}>
        <DirectionIcon direction={f.direction} size={10} />
        <span>{f.text}</span>
      </span>
    );
  }
  return <>{f.text}</>;
}

export function StrategyMetricsTable({
  table,
  caption,
  metricHeader = "Metric",
  labelKey,
  dense = false,
  synthetic,
  currency,
  className,
  emptyText = "No results to show.",
}: StrategyMetricsTableProps) {
  const money: MoneyContext | null = currency === undefined ? null : { currency, synthetic: synthetic === true };
  const unit = money && table.columns.some((c) => c.kind === "currency") ? currencyInfo(money.currency, money.synthetic) : null;
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const tid = `smt-${table.id.replace(/[^a-zA-Z0-9_-]/g, "")}-${uid}`;
  const captionId = `${tid}-caption`;
  const scrollRef = useRef<HTMLDivElement>(null);
  const tableRef = useRef<HTMLTableElement>(null);
  const notesRef = useRef<HTMLOListElement>(null);
  const [overflowing, setOverflowing] = useState(false);
  const [activeNote, setActiveNote] = useState<number | null>(null);

  const nameKey = labelKey ?? table.columns[0]?.key ?? "strategy";
  const metrics = useMemo(() => table.columns.filter((c) => c.key !== nameKey), [table.columns, nameKey]);
  const captionText = caption ?? table.caption ?? table.title ?? null;

  // Footnotes in reading order: each metric's own note, then its cells left to right; notes that
  // match nothing are still listed (a note is never dropped).
  const { metricNotes, cellNotes, footnotes } = useMemo(() => {
    const notes = table.notes ?? {};
    const byCell = new Map<string, string>();
    const byMetric = new Map<string, string>();
    const unmatched: string[] = [];
    for (const [key, text] of Object.entries(notes)) {
      const parsed = parseNoteKey(key);
      if (parsed && parsed.row < table.rows.length && metrics.some((m) => m.key === parsed.column)) {
        byCell.set(`${parsed.row}\u0000${parsed.column}`, text);
      } else if (metrics.some((m) => m.key === key)) {
        byMetric.set(key, text);
      } else {
        unmatched.push(text);
      }
    }
    const list: Footnote[] = [];
    const numbers = new Map<string, number>();
    const number = (text: string): number => {
      const known = numbers.get(text);
      if (known !== undefined) return known;
      const n = list.length + 1;
      list.push({ n, text });
      numbers.set(text, n);
      return n;
    };
    const mNotes = new Map<string, number>();
    const cNotes = new Map<string, number>();
    for (const m of metrics) {
      const own = byMetric.get(m.key);
      if (own !== undefined) mNotes.set(m.key, number(own));
      table.rows.forEach((_, i) => {
        const text = byCell.get(`${i}\u0000${m.key}`);
        if (text !== undefined) cNotes.set(`${i}\u0000${m.key}`, number(text));
      });
    }
    for (const text of unmatched) number(text);
    return { metricNotes: mNotes, cellNotes: cNotes, footnotes: list };
  }, [table.notes, table.rows, metrics]);

  // Overflow = the table's own layout width exceeds the region's (hidden helper text does not count).
  useEffect(() => {
    const el = scrollRef.current;
    const tbl = tableRef.current;
    if (!el || !tbl) return;
    const check = (): void => setOverflowing(el.clientWidth > 0 && tbl.offsetWidth > el.clientWidth + 1);
    check();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(check);
    ro.observe(el);
    ro.observe(tbl);
    return () => ro.disconnect();
  }, [metrics.length, table.rows.length]);

  const showNote = useCallback((n: number): void => {
    setActiveNote(n);
    focusFootnote(notesRef.current, n);
  }, []);

  const classes = ["mtable", "smt", dense ? "mtable--dense" : "", className].filter(Boolean).join(" ");

  return (
    <div className={classes}>
      <div id={captionId} className={captionText ? "mtable__cap" : "visually-hidden"}>
        <span>{captionText ?? table.title ?? table.id}</span>
        {table.provenance ? <ProvenanceMark kind={table.provenance} synthetic={synthetic} className="mtable__prov" /> : null}
      </div>
      <div
        ref={scrollRef}
        className="mtable__scroll"
        tabIndex={overflowing ? 0 : undefined}
        role={overflowing ? "region" : undefined}
        aria-labelledby={overflowing ? captionId : undefined}
      >
        <table ref={tableRef} aria-labelledby={captionId}>
          <thead>
            <tr>
              <th scope="col">{metricHeader}</th>
              {table.rows.map((row, i) => (
                <th key={i} scope="col" className="num smt__strategy">
                  {String(row[nameKey] ?? `Strategy ${i + 1}`)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.length === 0 || metrics.length === 0 ? (
              <tr>
                <td colSpan={Math.max(1, table.rows.length + 1)} className="mtable__empty">
                  {emptyText}
                </td>
              </tr>
            ) : (
              metrics.map((m) => {
                const own = metricNotes.get(m.key);
                return (
                  <tr key={m.key}>
                    <th scope="row">
                      <span className="smt__metric">
                        <span>{m.label}</span>
                        {own !== undefined ? <FootnoteRef id={tid} n={own} onActivate={showNote} /> : null}
                        <HelpTip text={m.help} label={m.label} />
                      </span>
                      {m.better ? <span className="mtable__better">{m.better === "lower" ? "Lower is better" : "Higher is better"}</span> : null}
                    </th>
                    {table.rows.map((row, i) => {
                      const note = cellNotes.get(`${i}\u0000${m.key}`);
                      return (
                        <td key={i} className="num">
                          <CellValue value={row[m.key]} column={m} money={money} />
                          {note !== undefined ? <FootnoteRef id={tid} n={note} onActivate={showNote} /> : null}
                        </td>
                      );
                    })}
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
      {overflowing ? (
        <p className="mtable__hint" aria-hidden="true">
          Scroll sideways to see every strategy.
        </p>
      ) : null}
      {unit && unit.needsExplanation ? <p className="mtable__hint mtable__unit">Money amounts in {unit.label}.</p> : null}
      {footnotes.length > 0 ? (
        <ol ref={notesRef} className="mtable__notes" aria-label="Table notes">
          {footnotes.map((f) => (
            <li
              key={f.n}
              id={`${tid}-fn-${f.n}`}
              value={f.n}
              data-note={f.n}
              tabIndex={-1}
              className={activeNote === f.n ? "is-active" : undefined}
            >
              <Markdown source={f.text} inline />
            </li>
          ))}
        </ol>
      ) : null}
    </div>
  );
}
