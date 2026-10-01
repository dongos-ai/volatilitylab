/**
 * MetricTable renders a contract Table: typed formatting per Column.kind, signed values with an
 * explicit sign AND an up/down icon, a "lower/higher is better" hint in loss-type headers,
 * per-cell notes as accessible numbered footnotes, optional sorting, a sticky header when the
 * body scrolls, and a horizontal scroll region on small screens. Numbers are formatted for
 * display only; the underlying values are the pipeline's.
 *
 * The caption sits above the scroll region (never clipped by it). Footnote markers are buttons
 * that move focus to the note (and describe themselves with it); they never touch location.hash,
 * so the hash router is unaffected. The "scroll sideways" hint appears only while the table is
 * really wider than its region.
 */
import { useCallback, useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import type { Cell, Column, Table } from "../api/types";
import { compareCells, formatCell, type Formatted } from "../lib/format";
import { currencyInfo, formatMoney } from "../lib/money";
import { Markdown } from "../lib/markdown";
import { HelpTip } from "./GlossaryTerm";
import { Icon } from "./Icon";
import { ProvenanceMark } from "./ProvenanceMark";
import { DirectionIcon } from "./ToneIcon";

export interface MetricTableProps {
  table: Table;
  /** Caption text (defaults to table.caption, then table.title). Describe what and which period. */
  caption?: ReactNode;
  /** Render table.title as a small heading above the table (off when a Section already titles it). */
  showTitle?: boolean;
  titleLevel?: 3 | 4;
  /** Let users sort by clicking column headers (missing values always sort last). */
  sortable?: boolean;
  /** Max body height in px: enables vertical scrolling with a sticky header. */
  maxHeight?: number;
  /** Key of the column that labels each row (default: the first column). false = no row headers. */
  rowHeader?: string | false;
  /** Rows to emphasise (e.g. the selected model), by row object and index. */
  highlightRow?: (row: Record<string, Cell>, index: number) => boolean;
  dense?: boolean;
  /** Override the provenance label shown with the caption (e.g. "Simulated"). */
  provenanceLabel?: string;
  /** The table derives from synthetic demo data: the caption's mark says so (see ProvenanceMark). */
  synthetic?: boolean;
  /**
   * Listing currency of the "currency" columns (StatusStrip.currency, unchanged: "USD", "GBp", ...),
   * formatted with lib/money.ts ("£" / "122.70p" / "¥"; plain numbers for synthetic runs, whose
   * amounts are simulated price units; say so in the caption). Omit for the former US-dollar
   * formatting. The unit is named once under the table when it needs words (pence, unknown codes).
   */
  currency?: string | null;
  emptyText?: string;
  className?: string;
}

type SortState = { key: string; dir: "asc" | "desc" } | null;

const NUMERIC_KINDS = new Set(["int", "number", "fraction_pct", "percent_value", "vol", "bps", "currency", "pvalue"]);

function rowLabelOf(row: Record<string, Cell>, key: string | false): string | null {
  if (key === false) return null;
  const v = row[key];
  return v === null || v === undefined ? null : String(v);
}

/** The note for cell (row i, column key), accepting the key spellings a backend may use. */
function cellNote(notes: Record<string, string>, i: number, key: string, rowLabel: string | null): [string, string] | null {
  const candidates = [`${i}:${key}`, `${i}.${key}`, `${i}/${key}`, `${i},${key}`, `${i}|${key}`, `${key}:${i}`, `${key}.${i}`, `${key}[${i}]`];
  if (rowLabel !== null) candidates.push(`${rowLabel}:${key}`, `${rowLabel}.${key}`, `${rowLabel}|${key}`, `${rowLabel}/${key}`);
  for (const c of candidates) {
    const note = notes[c];
    if (note !== undefined) return [c, note];
  }
  return null;
}

interface Footnote {
  n: number;
  text: string;
}

/**
 * A footnote marker: a button described by its note (id `${id}-fn-${n}`) that calls onActivate;
 * pair it with focusFootnote(). Never a hash link (the hash belongs to the router).
 */
export function FootnoteRef({ id, n, onActivate }: { id: string; n: number; onActivate: (n: number) => void }) {
  return (
    <sup className="fn-ref">
      <button type="button" className="fn-ref__btn" aria-label={`Note ${n}`} aria-describedby={`${id}-fn-${n}`} onClick={() => onActivate(n)}>
        {n}
      </button>
    </sup>
  );
}

/** Move focus to note `n` of a notes list (items carry data-note and tabIndex -1) and show it. */
export function focusFootnote(list: HTMLElement | null, n: number): void {
  const note = list?.querySelector<HTMLElement>(`[data-note="${n}"]`);
  if (!note) return;
  note.focus({ preventScroll: true });
  note.scrollIntoView({ block: "nearest", inline: "nearest" });
}

/** A cell's display text: money columns in the listing currency when one is given. */
function formatTableCell(value: Cell | undefined, column: Column, money: MoneyContext | null): Formatted {
  const f = formatCell(value, column);
  if (!money || column.kind !== "currency" || !f.numeric || f.missing) return f;
  return { ...f, text: formatMoney(value, money.currency, { digits: column.digits ?? 0, signed: column.signed === true, synthetic: money.synthetic }) };
}

interface MoneyContext {
  currency: string | null;
  synthetic: boolean;
}

function CellValue({ value, column, money }: { value: Cell | undefined; column: Column; money: MoneyContext | null }) {
  const f = formatTableCell(value, column, money);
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

export function MetricTable({
  table,
  caption,
  showTitle = false,
  titleLevel = 3,
  sortable = false,
  maxHeight,
  rowHeader,
  highlightRow,
  dense = false,
  provenanceLabel,
  synthetic,
  currency,
  emptyText = "No rows to show.",
  className,
}: MetricTableProps) {
  const money: MoneyContext | null = currency === undefined ? null : { currency, synthetic: synthetic === true };
  const hasMoney = money !== null && table.columns.some((c) => c.kind === "currency");
  const unit = hasMoney && money ? currencyInfo(money.currency, money.synthetic) : null;
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const tid = `tbl-${table.id.replace(/[^a-zA-Z0-9_-]/g, "")}-${uid}`;
  const captionId = `${tid}-caption`;
  const [sort, setSort] = useState<SortState>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const tableRef = useRef<HTMLTableElement>(null);
  const notesRef = useRef<HTMLOListElement>(null);
  const [overflowing, setOverflowing] = useState(false);
  const [activeNote, setActiveNote] = useState<number | null>(null);

  const rowKey: string | false = rowHeader === undefined ? (table.columns[0]?.key ?? false) : rowHeader;
  const captionText = caption ?? table.caption ?? table.title ?? null;
  const TitleTag = titleLevel === 3 ? "h3" : "h4";

  const rows = useMemo(() => {
    const indexed = table.rows.map((row, index) => ({ row, index }));
    if (!sort) return indexed;
    return [...indexed].sort((a, b) => compareCells(a.row[sort.key], b.row[sort.key], sort.dir));
  }, [table.rows, sort]);

  // Footnotes: column notes first, then cell notes in original row order. Unmatched notes are
  // still listed (a note is never dropped).
  const { columnNotes, cellNotes, footnotes } = useMemo(() => {
    const notes = table.notes ?? {};
    const used = new Set<string>();
    const list: Footnote[] = [];
    const byText = new Map<string, number>();
    const number = (text: string): number => {
      const existing = byText.get(text);
      if (existing !== undefined) return existing;
      const n = list.length + 1;
      list.push({ n, text });
      byText.set(text, n);
      return n;
    };
    const colNotes = new Map<string, number>();
    for (const col of table.columns) {
      const note = notes[col.key];
      if (note !== undefined) {
        used.add(col.key);
        colNotes.set(col.key, number(note));
      }
    }
    const cells = new Map<string, number>();
    table.rows.forEach((row, i) => {
      const label = rowLabelOf(row, rowKey);
      for (const col of table.columns) {
        const hit = cellNote(notes, i, col.key, label);
        if (hit) {
          used.add(hit[0]);
          cells.set(`${i}\u0000${col.key}`, number(hit[1]));
        }
      }
    });
    for (const [k, text] of Object.entries(notes)) if (!used.has(k)) number(text);
    return { columnNotes: colNotes, cellNotes: cells, footnotes: list };
  }, [table.notes, table.columns, table.rows, rowKey]);

  // Overflow = the table's own layout width exceeds the region's (visually hidden helper text and
  // other absolutely positioned bits do not count; transforms do not affect offsetWidth).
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
  }, [table.columns.length, table.rows.length]);

  // Footnote marker -> focus the note (no hash navigation). The note stays highlighted until
  // another marker is used.
  const showNote = useCallback((n: number): void => {
    setActiveNote(n);
    focusFootnote(notesRef.current, n);
  }, []);

  const toggleSort = (key: string): void => {
    setSort((prev) => {
      if (!prev || prev.key !== key) return { key, dir: "desc" };
      if (prev.dir === "desc") return { key, dir: "asc" };
      return null;
    });
  };

  const classes = ["mtable", dense ? "mtable--dense" : "", maxHeight ? "mtable--scroll-y" : "", className].filter(Boolean).join(" ");

  return (
    <div className={classes}>
      {showTitle && table.title ? <TitleTag className="mtable__title">{table.title}</TitleTag> : null}
      <div id={captionId} className={captionText ? "mtable__cap" : "visually-hidden"}>
        <span>{captionText ?? table.title ?? table.id}</span>
        {table.provenance ? (
          <ProvenanceMark kind={table.provenance} label={provenanceLabel} synthetic={synthetic} className="mtable__prov" />
        ) : null}
      </div>
      <div
        ref={scrollRef}
        className="mtable__scroll"
        style={maxHeight ? { maxHeight } : undefined}
        tabIndex={overflowing || maxHeight ? 0 : undefined}
        role={overflowing || maxHeight ? "region" : undefined}
        aria-labelledby={overflowing || maxHeight ? captionId : undefined}
      >
        <table ref={tableRef} aria-labelledby={captionId}>
          <thead>
            <tr>
              {table.columns.map((col) => {
                const numeric = NUMERIC_KINDS.has(col.kind);
                const active = sort?.key === col.key ? sort.dir : null;
                const note = columnNotes.get(col.key);
                const label = (
                  <>
                    <span className="mtable__th-label">{col.label}</span>
                    {note !== undefined ? <FootnoteRef id={tid} n={note} onActivate={showNote} /> : null}
                  </>
                );
                return (
                  <th
                    key={col.key}
                    scope="col"
                    className={numeric ? "num" : undefined}
                    aria-sort={active === "asc" ? "ascending" : active === "desc" ? "descending" : undefined}
                  >
                    <div className="mtable__th">
                      {sortable ? (
                        <button type="button" className="mtable__sort" onClick={() => toggleSort(col.key)}>
                          {label}
                          <Icon name={active === "asc" ? "sort-asc" : active === "desc" ? "sort-desc" : "sort"} size={12} className="mtable__sort-icon" />
                          <span className="visually-hidden">
                            {active ? `, sorted ${active === "asc" ? "ascending" : "descending"}` : ", sortable"}
                          </span>
                        </button>
                      ) : (
                        label
                      )}
                      <HelpTip text={col.help} label={col.label} />
                    </div>
                    {col.better ? <span className="mtable__better">{col.better === "lower" ? "Lower is better" : "Higher is better"}</span> : null}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={Math.max(1, table.columns.length)} className="mtable__empty">
                  {emptyText}
                </td>
              </tr>
            ) : (
              rows.map(({ row, index }) => (
                <tr key={index} className={highlightRow?.(row, index) ? "is-highlighted" : undefined}>
                  {table.columns.map((col) => {
                    const numeric = NUMERIC_KINDS.has(col.kind);
                    const note = cellNotes.get(`${index}\u0000${col.key}`);
                    const content = (
                      <>
                        <CellValue value={row[col.key]} column={col} money={money} />
                        {note !== undefined ? <FootnoteRef id={tid} n={note} onActivate={showNote} /> : null}
                      </>
                    );
                    return col.key === rowKey ? (
                      <th key={col.key} scope="row" className={numeric ? "num" : undefined}>
                        {content}
                      </th>
                    ) : (
                      <td key={col.key} className={numeric ? "num" : undefined}>
                        {content}
                      </td>
                    );
                  })}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
      {unit && unit.needsExplanation ? <p className="mtable__hint mtable__unit">Money amounts in {unit.label}.</p> : null}
      {overflowing ? (
        <p className="mtable__hint" aria-hidden="true">
          Scroll sideways to see every column.
        </p>
      ) : null}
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
