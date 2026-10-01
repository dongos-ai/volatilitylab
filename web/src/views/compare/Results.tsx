/**
 * The comparison's rows: a sortable table on wide screens and stacked cards on narrow ones (the
 * container query in compare.css picks one; the other is display:none, so assistive technology
 * meets only one). Sorting works from the column headers (buttons, with aria-sort) and from the
 * "Sort by" menu, which is the only way on the cards. Every number is the API's, rounded for
 * display; missing values read "n/a" ("not available" to screen readers), never 0.
 *
 * Any stock or ETF: each analysed row shows its analysis tier (badge: icon + words) under the
 * symbol and its last close in the listing's own currency (lib/money.ts; pence explained in a
 * tooltip). A basic row has no model: its volatility is labelled a simple estimate (EWMA) with no
 * range, and the regime and evidence read "Not available" with the reason. Failed rows keep the
 * server's plain reason. Sorting puts rows without a value last, in both directions.
 */
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import type { WatchlistBatch, WatchlistRow } from "../../api/types";
import { Disclosure, HelpTip, Icon, Markdown, Money, ProvenanceMark, TierBadge } from "../../components";
import { NA } from "../../lib/format";
import { presetLabel } from "../../lib/presets";
import type { WatchlistSortKey } from "../../lib/watchlist";
import { COLUMN_HELP, FAILURE_ACTIONS, FAILURE_DETAILS } from "./compareCopy";
import {
  FORECAST_VOL_ESTIMATE_SUB,
  SORT_OPTIONS,
  ariaSort,
  currentStepText,
  evidenceLabel,
  evidenceSubText,
  fmtDate,
  fmtLastClose,
  fmtMove,
  fmtPercentile,
  fmtVol,
  hasEstimateRows,
  levelLabel,
  nextHeaderSort,
  parseSortValue,
  regimeCell,
  rowStatus,
  sortDescription,
  sortOptionLabel,
  sortRows,
  sortValue,
  splitRowError,
  volLabel,
  volSubText,
  type SortState,
} from "./compareModel";
import { DataMark, GradeIcon, LevelBar, RowStatusBadge } from "./Indicators";

export interface ResultsProps {
  batch: WatchlistBatch;
  sort: SortState;
  onSort: (sort: SortState) => void;
  /** Detailed mode: adds the last-20-trading-days volatility. */
  detailed: boolean;
  activeRunId: string | null;
  openRun: (runId: string) => void;
}

interface IndexedRow {
  row: WatchlistRow;
  /** Position in the batch (the server runs rows in this order). */
  index: number;
}

function Na() {
  return (
    <span className="cell-na">
      <span aria-hidden="true">{NA}</span>
      <span className="visually-hidden">not available</span>
    </span>
  );
}

/** A display string, or the accessible "n/a". */
function Value({ text, className }: { text: string; className?: string }) {
  return text === NA ? <Na /> : <span className={className}>{text}</span>;
}

/**
 * A failed row's reason, short: the failure title in bold, one next step, and the server's full
 * explanation in a closed "Details" disclosure (the table keeps its rhythm; nothing is dropped).
 */
function FailureDetail({ error }: { error: string | null }) {
  const { head, rest } = splitRowError(error ?? "The analysis failed for a reason the server did not give.");
  const action = FAILURE_ACTIONS[head];
  if (!rest) return <Markdown source={head} inline />;
  return (
    <span className="cmp-fail">
      <strong className="cmp-fail__head">{head}.</strong>
      {action ? <span className="cmp-fail__action"> {action}</span> : null}
      <Disclosure summary={FAILURE_DETAILS} variant="inline" className="cmp-fail__more">
        <Markdown source={rest} className="cmp-fail__text" />
      </Disclosure>
    </span>
  );
}

/** What a row that has no numbers says instead (waiting, running step, failure reason). */
function statusDetail(batch: WatchlistBatch, row: WatchlistRow): ReactNode {
  switch (row.status) {
    case "pending":
      return "Waiting for its turn. Tickers are analysed one after another.";
    case "running":
      return currentStepText(batch) ?? "Starting";
    case "failed":
      return <FailureDetail error={row.error} />;
    default:
      return null;
  }
}

/** A sub-line, or the accessible "n/a". */
function Sub({ text }: { text: string }) {
  return <span className="cmp-sub">{text === NA ? <Na /> : text}</span>;
}

/** The row's tier badge (icon + words, never colour alone); nothing for a row that has no result yet. */
function RowTier({ row }: { row: WatchlistRow }) {
  if (row.status !== "done" || !row.tier) return null;
  return <TierBadge tier={row.tier} className="cmp-tier" />;
}

/** The last close in the listing currency; pence and other minor units explain themselves in a tooltip. */
function LastClose({ row }: { row: WatchlistRow }) {
  if (row.is_synthetic) return <Value text={fmtLastClose(row).price} className="cmp-num" />;
  return <Money value={row.last_close} currency={row.currency ?? null} price className="cmp-num" />;
}

export function Results({ batch, sort, onSort, detailed, activeRunId, openRun }: ResultsProps) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const captionId = `cmp-cap-${uid}`;
  const sortId = `cmp-sort-${uid}`;
  const order = new Map(batch.rows.map((row, index) => [row.ticker, index]));
  const sorted: IndexedRow[] = sortRows(batch.rows, sort).map((row) => ({ row, index: order.get(row.ticker) ?? 0 }));
  const horizonText = `next ${presetLabel(batch.horizon, true)}`; // "next 20 trading days"
  const dataColumns = detailed ? 7 : 6;
  const options = SORT_OPTIONS.filter((o) => detailed || !o.detailedOnly);
  // Basic rows' simple estimates (EWMA) sort among the forecasts: the sort and the column say so.
  const hasEstimates = hasEstimateRows(batch.rows);
  const described = sortDescription(sort, hasEstimates);

  // The table region is a tab stop (and announced as a region) only while it really scrolls.
  const scrollRef = useRef<HTMLDivElement>(null);
  const tableRef = useRef<HTMLTableElement>(null);
  const [overflowing, setOverflowing] = useState(false);
  useEffect(() => {
    const region = scrollRef.current;
    const table = tableRef.current;
    if (!region || !table) return;
    const check = (): void => setOverflowing(region.clientWidth > 0 && table.offsetWidth > region.clientWidth + 1);
    check();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(check);
    observer.observe(region);
    observer.observe(table);
    return () => observer.disconnect();
  }, [detailed, batch.rows.length]);

  const open = (row: WatchlistRow, className: string, withTicker = true) =>
    row.run_id ? (
      <button type="button" className={className} onClick={() => openRun(row.run_id as string)}>
        Open analysis
        {withTicker ? <span className="visually-hidden"> of {row.ticker}</span> : null}
        <Icon name="chevron-right" size={14} />
      </button>
    ) : null;

  const header = (key: WatchlistSortKey | null, label: string, help: string, sub?: string, numeric = false) => {
    const state = key ? ariaSort(sort, key) : undefined;
    return (
      <th scope="col" className={numeric ? "num" : undefined} aria-sort={state}>
        <div className="mtable__th">
          {key ? (
            <button type="button" className="mtable__sort" onClick={() => onSort(nextHeaderSort(sort, key))}>
              <span className="mtable__th-label">{label}</span>
              <Icon name={state === "ascending" ? "sort-asc" : state === "descending" ? "sort-desc" : "sort"} size={12} className="mtable__sort-icon" />
              <span className="visually-hidden">{state ? `, sorted ${state}` : ", sortable"}</span>
            </button>
          ) : (
            <span className="mtable__th-label">{label}</span>
          )}
          <HelpTip text={help} label={label} />
        </div>
        {sub ? <span className="mtable__better">{sub}</span> : null}
      </th>
    );
  };

  const numbers = (row: WatchlistRow) => {
    const close = fmtLastClose(row);
    return {
      close,
      closeDate: fmtDate(row.last_session),
      volLabel: volLabel(row),
      vol: fmtVol(row.forecast_vol),
      volSub: volSubText(row),
      trailing: fmtVol(row.trailing_vol_20),
      level: levelLabel(row.vol_level),
      percentile: fmtPercentile(row.forecast_percentile),
      move: fmtMove(row.expected_move_pct),
      regime: regimeCell(row),
      evidence: evidenceLabel(row.evidence_grade, row.evidence_label),
      evidenceSub: evidenceSubText(row),
    };
  };

  return (
    <div className="cmp-results">
      <div className="cmp-sortbar">
        <label htmlFor={sortId} className="field__label">
          Sort by
        </label>
        <div className="select cmp-sortbar__select">
          <select id={sortId} className="input select__input" value={sortValue(sort)} onChange={(e) => onSort(parseSortValue(e.target.value))}>
            <option value="">Order added</option>
            {options.flatMap((o) => {
              const second = o.first === "desc" ? "asc" : "desc";
              return [o.first, second].map((dir) => (
                <option key={`${o.key}:${dir}`} value={`${o.key}:${dir}`}>
                  {sortOptionLabel(o, hasEstimates)}: {dir === "desc" ? o.desc : o.asc}
                </option>
              ));
            })}
          </select>
          <Icon name="chevron-down" className="select__chevron" />
        </div>
        <p className="visually-hidden" aria-live="polite">
          {described}
        </p>
      </div>

      {/* Wide screens: the table. */}
      <div className="mtable cmp-table">
        <p id={captionId} className="mtable__cap">
          <span>
            {batch.rows.length} {batch.rows.length === 1 ? "ticker" : "tickers"}, {horizonText}. {described}
          </span>
        </p>
        <div
          ref={scrollRef}
          className="mtable__scroll"
          role={overflowing ? "region" : undefined}
          tabIndex={overflowing ? 0 : undefined}
          aria-labelledby={overflowing ? captionId : undefined}
        >
          <table ref={tableRef} aria-labelledby={captionId}>
            <thead>
              <tr>
                {header("ticker", "Ticker", COLUMN_HELP.ticker)}
                {header(null, "Last close", COLUMN_HELP.last_close, "end of day", true)}
                {header(
                  "forecast_vol",
                  "Forecast volatility",
                  COLUMN_HELP.forecast_vol,
                  hasEstimates ? `% a year, 80 % range; ${FORECAST_VOL_ESTIMATE_SUB}` : "% a year, 80 % range",
                  true,
                )}
                {detailed ? header("trailing_vol_20", "Last 20 trading days", COLUMN_HELP.trailing_vol, "realised, % a year", true) : null}
                {header("forecast_percentile", "Vs own history", COLUMN_HELP.history, "level and percentile")}
                {header("expected_move_pct", "Typical move", COLUMN_HELP.move, `${horizonText}, either direction`, true)}
                {header("regime_probability", "Market regime", COLUMN_HELP.regime, "state and model probability")}
                {header("evidence_grade", "Evidence", COLUMN_HELP.evidence, "vs simple forecasts")}
                <th scope="col" className="cmp-cell-actions">
                  <span className="visually-hidden">Status and full analysis</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {sorted.map(({ row, index }) => {
                const status = rowStatus(batch, index);
                const active = row.run_id !== null && row.run_id === activeRunId;
                const n = numbers(row);
                return (
                  <tr key={row.ticker} className={[active ? "is-highlighted" : "", `cmp-row--${status.tone}`].filter(Boolean).join(" ")}>
                    {/* The row header is the symbol, its data source and its analysis tier: screen readers repeat it before every cell. */}
                    <th scope="row" className="cmp-cell-ticker">
                      <span className="cmp-tick">
                        <span className="cmp-tick__symbol">{row.ticker}</span>
                        <DataMark row={row} />
                      </span>
                      <RowTier row={row} />
                    </th>
                    {row.status === "done" ? (
                      <>
                        <td className="num">
                          <LastClose row={row} />
                          <span className="cmp-sub">
                            {n.close.unit ? `${n.close.unit}, ` : ""}
                            {n.closeDate}
                          </span>
                        </td>
                        <td className="num">
                          <Value text={n.vol} className="cmp-num cmp-num--key" />
                          <Sub text={n.volSub} />
                        </td>
                        {detailed ? (
                          <td className="num">
                            <Value text={n.trailing} className="cmp-num" />
                          </td>
                        ) : null}
                        <td>
                          <Value text={n.level} className="cmp-level-word" />
                          <LevelBar percentile={row.forecast_percentile} />
                          <span className="cmp-sub">{n.percentile === NA ? <Na /> : n.percentile}</span>
                        </td>
                        <td className="num">
                          <Value text={n.move} className="cmp-num cmp-num--key" />
                        </td>
                        <td className="cmp-wrap">
                          <Value text={n.regime.text} />
                          <Sub text={n.regime.sub} />
                        </td>
                        <td>
                          {/* The header already says "Evidence": the cell shows the grade word only
                              ("Mixed"); screen readers still hear "Mixed evidence". */}
                          <span className="cmp-evidence">
                            <GradeIcon grade={row.evidence_grade} />
                            <Value text={n.evidence.replace(/\s+evidence$/i, "")} />
                            {/\s+evidence$/i.test(n.evidence) ? <span className="visually-hidden"> evidence</span> : null}
                          </span>
                          {n.evidenceSub ? <Sub text={n.evidenceSub} /> : null}
                        </td>
                      </>
                    ) : (
                      <td colSpan={dataColumns} className={`cmp-cell-status cmp-cell-status--${status.tone}`}>
                        {statusDetail(batch, row)}
                      </td>
                    )}
                    <td className="cmp-cell-actions">
                      {row.status !== "done" ? <RowStatusBadge status={status} /> : null}
                      {active ? <span className="cmp-tag">Open now</span> : null}
                      {open(row, "link-button cmp-open")}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {overflowing ? (
          <p className="cmp-scroll-hint" aria-hidden="true">
            Scroll sideways to see every column.
          </p>
        ) : null}
      </div>

      {/* Narrow screens: one card per ticker. */}
      <ul className="cmp-cards" aria-label={`Results, ${described}`}>
        {sorted.map(({ row, index }) => {
          const status = rowStatus(batch, index);
          const active = row.run_id !== null && row.run_id === activeRunId;
          const n = numbers(row);
          return (
            <li key={row.ticker} className={["cmp-card", `cmp-card--${status.tone}`, active ? "is-active" : ""].filter(Boolean).join(" ")}>
              <div className="cmp-card__head">
                <h3 className="cmp-card__title">{row.ticker}</h3>
                <DataMark row={row} />
                <RowTier row={row} />
                <RowStatusBadge status={status} />
                {active ? <span className="cmp-tag">Open now</span> : null}
              </div>
              {row.status === "done" ? (
                <dl className="cmp-card__facts">
                  <div className="cmp-card__fact cmp-card__fact--key">
                    <dt>{n.volLabel}</dt>
                    <dd>
                      <Value text={n.vol} className="cmp-num cmp-num--key" />
                      <span className="cmp-unit"> a year</span>
                      <Sub text={n.volSub} />
                    </dd>
                  </div>
                  <div className="cmp-card__fact cmp-card__fact--key">
                    <dt>Typical move, {horizonText}</dt>
                    <dd>
                      <Value text={n.move} className="cmp-num cmp-num--key" />
                      <span className="cmp-sub">either direction</span>
                    </dd>
                  </div>
                  <div className="cmp-card__fact">
                    <dt>Vs own history</dt>
                    <dd>
                      <Value text={n.level} className="cmp-level-word" />
                      <LevelBar percentile={row.forecast_percentile} />
                      <span className="cmp-sub">{n.percentile === NA ? <Na /> : n.percentile}</span>
                    </dd>
                  </div>
                  <div className="cmp-card__fact cmp-card__fact--wide">
                    <dt>Market regime</dt>
                    <dd>
                      <Value text={n.regime.text} />
                      <Sub text={n.regime.sub} />
                    </dd>
                  </div>
                  <div className="cmp-card__fact">
                    <dt>Evidence</dt>
                    <dd>
                      <span className="cmp-evidence">
                        <GradeIcon grade={row.evidence_grade} />
                        <Value text={n.evidence} />
                      </span>
                      {n.evidenceSub ? <Sub text={n.evidenceSub} /> : null}
                    </dd>
                  </div>
                  <div className="cmp-card__fact">
                    <dt>Last close</dt>
                    <dd>
                      <LastClose row={row} />
                      <span className="cmp-sub">
                        {n.close.unit ? `${n.close.unit}, ` : ""}
                        {n.closeDate}
                      </span>
                    </dd>
                  </div>
                  {detailed ? (
                    <div className="cmp-card__fact">
                      <dt>Last 20 trading days</dt>
                      <dd>
                        <Value text={n.trailing} className="cmp-num" />
                        <span className="cmp-sub">realised, % a year</span>
                      </dd>
                    </div>
                  ) : null}
                </dl>
              ) : (
                <div className={`cmp-card__status cmp-cell-status--${status.tone}`}>{statusDetail(batch, row)}</div>
              )}
              {open(row, "btn btn--secondary btn--sm cmp-card__open")}
            </li>
          );
        })}
      </ul>

      {/* Where the values come from (both layouts). */}
      <p className="cmp-legend">
        <span>Where values come from</span>
        <span className="cmp-legend__item">
          <ProvenanceMark kind="forecast" />: volatility and typical move
          {hasEstimates ? " (model forecasts)" : ""}
        </span>
        {hasEstimates ? (
          <span className="cmp-legend__item">
            <ProvenanceMark kind={batch.mode === "synthetic" ? "simulated" : "observed"} />: simple estimates of basic analyses (no model)
          </span>
        ) : null}
        <span className="cmp-legend__item">
          <ProvenanceMark kind="model_probability" />: regime
        </span>
        <span className="cmp-legend__item">
          <ProvenanceMark kind="out_of_sample" />: evidence
        </span>
        {batch.mode === "synthetic" ? (
          <span className="cmp-legend__item">
            <ProvenanceMark kind="simulated" />: every row (synthetic demo data)
          </span>
        ) : null}
      </p>
    </div>
  );
}
