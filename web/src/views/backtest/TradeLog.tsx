/**
 * Trade and rebalance log of one strategy (GET /api/runs/{id}/backtest/trades?strategy=), with a
 * strategy selector and pagination: a run can have several hundred trades, so the table shows a
 * page at a time (sticky header, own scroll region) instead of thousands of cells at once.
 *
 * Prices, notional amounts, costs and equity are the pipeline's numbers in the listing currency
 * (units of the initial capital); the line under the table names that unit. A trade log the
 * analysis does not include (404 "not available in this analysis") is explained, not an error.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { useTradeLog } from "../../api/hooks";
import type { Option, RunHeader, Table } from "../../api/types";
import { MetricTable, Section, SegmentedControl, Skeleton } from "../../components";
import { fmtInt } from "../../lib/format";
import { ViewError } from "../common/tier";
import { SelectField } from "../../shell/fields";
import { moneyUnitSentence, sliceTable } from "./backtestData";

const PAGE_SIZES = [50, 100, 250, 0] as const; // 0 = all rows
type PageSize = (typeof PAGE_SIZES)[number];

function PagedTable({ table, unitNote }: { table: Table; unitNote: string }) {
  const [pageSize, setPageSize] = useState<PageSize>(50);
  const [page, setPage] = useState(0);
  const wrap = useRef<HTMLDivElement>(null);
  const total = table.rows.length;
  const size = pageSize === 0 ? Math.max(1, total) : pageSize;
  const pages = Math.max(1, Math.ceil(total / size));
  const current = Math.min(page, pages - 1);
  const start = current * size;
  const end = Math.min(total, start + size);
  const slice = useMemo(() => sliceTable(table, start, end), [table, start, end]);

  // A new page starts at its first row.
  useEffect(() => {
    const scroller = wrap.current?.querySelector<HTMLElement>(".mtable__scroll");
    if (scroller) scroller.scrollTop = 0;
  }, [start, end]);

  const range = total === 0 ? "No trades" : `Trades ${fmtInt(start + 1)} to ${fmtInt(end)} of ${fmtInt(total)}`;
  return (
    <div className="bt-paged" ref={wrap}>
      <MetricTable
        table={slice}
        dense
        maxHeight={520}
        caption={
          <>
            {table.caption ?? table.title ?? "Trade and rebalance log"} {pages > 1 ? `Page ${current + 1} of ${pages}.` : null}
          </>
        }
        emptyText="This strategy made no trades."
      />
      <p className="mtable__hint mtable__unit">{unitNote}</p>
      <div className="bt-pager">
        <SegmentedControl<PageSize>
          label="Rows per page"
          size="sm"
          value={pageSize}
          options={PAGE_SIZES.map((n) => ({ value: n, label: n === 0 ? "All" : String(n) }))}
          onChange={(n) => {
            setPageSize(n);
            setPage(0);
          }}
          className="bt-pager__size"
        />
        <nav className="bt-pager__nav" aria-label="Trade log pages">
          <button type="button" className="btn btn--secondary btn--sm" onClick={() => setPage(0)} disabled={current === 0}>
            First
          </button>
          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={() => setPage(Math.max(0, current - 1))}
            disabled={current === 0}
          >
            Previous
          </button>
          <p className="bt-pager__status" aria-live="polite">
            {range}
          </p>
          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={() => setPage(Math.min(pages - 1, current + 1))}
            disabled={current >= pages - 1}
          >
            Next
          </button>
          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={() => setPage(pages - 1)}
            disabled={current >= pages - 1}
          >
            Last
          </button>
        </nav>
      </div>
    </div>
  );
}

export interface TradeLogProps {
  id: string;
  runId: string;
  strategies: Option[];
  strategy: string;
  onStrategy: (key: string) => void;
  /** The run header: its listing currency names the money unit, its tier explains a missing log. */
  header: RunHeader;
}

export function TradeLog({ id, runId, strategies, strategy, onStrategy, header }: TradeLogProps) {
  const log = useTradeLog(runId, strategy);
  const unitNote = moneyUnitSentence("Prices, notional amounts, costs and equity", header.status.currency, header.is_synthetic);
  return (
    <Section
      id={id}
      title="Trade and rebalance log"
      provenance="simulated"
      subtitle="Trades fill at the next session’s open; the final row closes the position at the last close, costs charged"
    >
      <div className="bt-trade-controls">
        <SelectField
          id={`bt-trade-strategy-${runId}`}
          label="Strategy"
          value={strategy}
          options={strategies.map((s) => ({ value: s.value, label: s.label }))}
          onChange={onStrategy}
        />
      </div>
      {log.status === "error" ? (
        <ViewError
          error={log.error}
          header={header}
          title="The trade log could not be loaded"
          what="The trade log"
          onRetry={log.reload}
          headingLevel={3}
        />
      ) : !log.data || log.data.strategy !== strategy ? (
        <Skeleton height={360} radius="md" label="Loading the trade log" />
      ) : (
        <PagedTable key={`${runId}:${strategy}`} table={log.data.table} unitNote={unitNote} />
      )}
    </Section>
  );
}
