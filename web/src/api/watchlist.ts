/**
 * Watchlist / compare API (contract: ./types.ts, "Watchlist / compare"):
 *
 *   POST /api/watchlist                   -> 202 queued | 409 busy | 422 invalid   (submitWatchlist)
 *   GET  /api/watchlist/{batch_id}        -> WatchlistBatch                         (useWatchlistBatch)
 *   GET  /api/watchlist/{batch_id}/events -> SSE, one WatchlistBatch per change     (useWatchlistBatch)
 *   GET  /api/watchlist                   -> WatchlistIndex                         (useWatchlistIndex)
 *
 * Tickers run one after another on the server; each row that finishes has a run_id that opens
 * its full analysis (AppState.openRun / CompareViewProps.openRun).
 */
import { useEffect, useRef } from "react";
import { invalidate, useResource, type Resource } from "./cache";
import { apiGet, postForStatus, urls, type RequestOptions, type StatusResult } from "./client";
import { invalidateRunLists } from "./hooks";
import { useStreamedTask, type StreamSpec, type StreamState } from "./stream";
import type { FormInputs, WatchlistBatch, WatchlistIndex, WatchlistRequest, WatchlistResponse } from "./types";
import { isBatchTerminal } from "../lib/watchlist";

const WATCHLIST_RESPONSE_STATUSES: ReadonlySet<number> = new Set([200, 202, 409, 422]);

/**
 * POST /api/watchlist. Resolves with the WatchlistResponse for 202 (queued), 409 (busy) and 422
 * (invalid: `errors` says why; nothing ran); throws ApiRequestError for anything else (use
 * toMessage() to show it).
 */
export function submitWatchlist(request: WatchlistRequest, options: RequestOptions = {}): Promise<StatusResult<WatchlistResponse>> {
  return postForStatus<WatchlistResponse>(urls.watchlist(), request, WATCHLIST_RESPONSE_STATUSES, options);
}

/** A WatchlistRequest from the research form's current settings (the server replaces the ticker per row). */
export function watchlistRequest(tickers: readonly string[], settings: FormInputs, horizon?: 5 | 20): WatchlistRequest {
  const inputs: FormInputs = {
    ...settings,
    benchmark: settings.benchmark === "" ? null : settings.benchmark,
    horizon: horizon ?? settings.horizon,
  };
  return { tickers: [...tickers], inputs };
}

function asBatch(value: unknown): WatchlistBatch | null {
  if (typeof value !== "object" || value === null) return null;
  const v = value as Partial<WatchlistBatch> & { batch?: unknown };
  if (typeof v.batch_id === "string" && typeof v.status === "string" && Array.isArray(v.rows)) return v as WatchlistBatch;
  if (v.batch !== undefined) return asBatch(v.batch);
  return null;
}

const BATCH_STREAM: StreamSpec<WatchlistBatch> = {
  snapshotUrl: urls.watchlistBatch,
  eventsUrl: urls.watchlistEvents,
  parse: asBatch,
  idOf: (batch) => batch.batch_id,
  isTerminal: isBatchTerminal,
};

export interface WatchlistBatchState {
  /** The latest snapshot (null until the first one arrives). */
  batch: WatchlistBatch | null;
  /** "sse" while the event stream works, "poll" after falling back. */
  transport: "sse" | "poll" | null;
  /** Set while the server cannot be reached (retries continue). */
  error: unknown;
  /** The server no longer knows this batch (404, e.g. after a restart). */
  lost: boolean;
  /** True from the first snapshot until the batch is done or failed (false when lost). */
  running: boolean;
}

/**
 * Follow a batch with Server-Sent Events, falling back to polling GET /api/watchlist/{id} (same
 * rules as useJob). When the batch finishes, the runs index, every notes view's recent runs and
 * the watchlist index are refreshed (the batch created runs).
 */
export function useWatchlistBatch(batchId: string | null): WatchlistBatchState {
  const state: StreamState<WatchlistBatch> = useStreamedTask(batchId, BATCH_STREAM);
  const finishedFor = useRef<string | null>(null);
  const batch = state.data;
  const terminal = isBatchTerminal(batch);

  useEffect(() => {
    if (!batch || !terminal || finishedFor.current === batch.batch_id) return;
    finishedFor.current = batch.batch_id;
    invalidateRunLists();
    invalidateWatchlistIndex();
  }, [batch, terminal]);

  return {
    batch,
    transport: state.transport,
    error: state.error,
    lost: state.lost,
    running: batch !== null && !terminal && !state.lost,
  };
}

const getJson = <T,>(url: string): Promise<T> => apiGet<T>(url);

/** GET /api/watchlist: the running batch (if any) and recent batches, newest first. */
export function useWatchlistIndex(): Resource<WatchlistIndex> {
  return useResource<WatchlistIndex>(urls.watchlist(), getJson);
}

/** Refetch GET /api/watchlist (after submitting or finishing a batch). */
export function invalidateWatchlistIndex(): void {
  invalidate(urls.watchlist());
}
