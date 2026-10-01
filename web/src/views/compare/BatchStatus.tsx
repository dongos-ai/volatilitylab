/**
 * The comparison's overall state: a progress panel while it runs (bar, percentage, the ticker
 * being analysed and its plain step), a one-line summary once it has finished, and the list of
 * earlier comparisons. The polite live region lives in the parent so that it stays mounted from
 * "running" to "finished" (a region created with its text is not announced).
 */
import type { WatchlistBatch } from "../../api/types";
import { Disclosure, Icon } from "../../components";
import { fmtDateTimeUtc } from "../../lib/format";
import { presetLabel } from "../../lib/presets";
import { batchCounts, isBatchTerminal } from "../../lib/watchlist";
import { batchHeadline, batchPct, batchTickersText, currentStepText, plural, runningRow } from "./compareModel";

export interface BatchProgressProps {
  batch: WatchlistBatch;
  /** "poll" after the event stream failed (updates still arrive, every second or so). */
  transport: "sse" | "poll" | null;
  /** The server could not be reached (retries continue). */
  connectionError: boolean;
}

export function BatchProgress({ batch, transport, connectionError }: BatchProgressProps) {
  const pct = batchPct(batch);
  const counts = batchCounts(batch);
  const n = batch.rows.length;
  const finished = counts.done + counts.failed;

  if (isBatchTerminal(batch)) {
    const clean = batch.status === "done" && counts.failed === 0;
    return (
      <p className={`cmp-summary cmp-summary--${clean ? "ok" : "warn"}`}>
        <Icon name={clean ? "success" : "warning"} size={18} />
        <span>
          {batchHeadline(batch)}.
          {counts.failed > 0 ? " The reason for each failed ticker is in its row; the other rows are complete." : null}
        </span>
      </p>
    );
  }

  const row = runningRow(batch);
  const step = currentStepText(batch);
  return (
    <div className="progress-panel cmp-progress">
      <div className="progress-panel__head">
        <p className="progress-panel__title">
          <Icon name="clock" size={18} />
          {batchHeadline(batch)}
        </p>
        <p className="progress-panel__pct" aria-hidden="true">
          {pct} %
        </p>
      </div>
      <div
        className="progress"
        role="progressbar"
        aria-label="Progress of the comparison"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        aria-valuetext={`${pct} %, ${finished} of ${plural(n, "ticker")} finished`}
      >
        <span className="progress__fill" style={{ transform: `scaleX(${pct / 100})` }} />
      </div>
      {row ? (
        <p className="progress-panel__message">
          Now analysing <strong>{row.ticker}</strong>
          {step ? `: ${step}` : null}
        </p>
      ) : (
        <p className="progress-panel__message">Waiting for the server to start.</p>
      )}
      <p className="progress-panel__note">
        Tickers run one after another; finished rows appear below as soon as they are ready. You can leave this page and come back.
      </p>
      {transport === "poll" && !connectionError ? (
        <p className="progress-panel__note">Live updates are not available here, so the page checks for news every few seconds.</p>
      ) : null}
      {connectionError ? (
        <p className="progress-panel__note cmp-progress__warn">
          <Icon name="warning" size={14} /> The server cannot be reached right now. The page keeps trying; the comparison continues on the server.
        </p>
      ) : null}
    </div>
  );
}

export interface RecentBatchesProps {
  batches: readonly WatchlistBatch[];
  selectedId: string | null;
  onSelect: (batchId: string) => void;
}

function statusText(batch: WatchlistBatch): string {
  const c = batchCounts(batch);
  if (!isBatchTerminal(batch)) return "running now";
  if (batch.status === "failed" && c.done === 0) return "none analysed";
  return c.failed > 0 ? `${c.done} analysed, ${c.failed} failed` : "all analysed";
}

/** Earlier comparisons kept by the server (the last 10, until it restarts). */
export function RecentBatches({ batches, selectedId, onSelect }: RecentBatchesProps) {
  if (batches.length < 2 && batches.every((b) => b.batch_id === selectedId)) return null;
  return (
    <Disclosure summary="Earlier comparisons" count={batches.length} className="cmp-recent">
      <p className="cmp-recent__lead">The server keeps the last 10 comparisons until it restarts. Choose one to show it above.</p>
      <ul className="cmp-recent__list">
        {batches.map((batch) => {
          const current = batch.batch_id === selectedId;
          return (
            <li key={batch.batch_id}>
              <button
                type="button"
                className="cmp-recent__item"
                aria-current={current ? "true" : undefined}
                onClick={() => onSelect(batch.batch_id)}
              >
                <span className="cmp-recent__tickers">{batchTickersText(batch)}</span>
                <span className="cmp-recent__meta">
                  {presetLabel(batch.horizon, true)} · {batch.mode === "synthetic" ? "offline demo (synthetic)" : "market data"} ·{" "}
                  {fmtDateTimeUtc(batch.created_at)} · {statusText(batch)}
                  {current ? " · shown" : ""}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </Disclosure>
  );
}
