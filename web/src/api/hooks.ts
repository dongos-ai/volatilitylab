/**
 * Data hooks. Every hook returns a Resource<T>: { status, data, error, loading, reload }.
 * Requests are shared and cached per URL (see ./cache.ts).
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { API_BASE, apiGet, sceneUrl, searchTickers, urls, validateTicker, type QueryParams, type SceneName, type ViewName } from "./client";
import { useStreamedTask, type StreamSpec } from "./stream";
import { isRunListKey } from "../lib/runKeys";
import {
  SEARCH_DEBOUNCE_MS,
  SEARCH_LIMIT,
  builtinMatches,
  fromSearchResult,
  matchesQuery,
  mergeSuggestions,
  normaliseQuery,
  searchNote,
  type BuiltinTicker,
  type SearchStatus,
  type TickerSuggestion,
} from "../lib/tickerSearch";
import { invalidate, useResource, type Resource } from "./cache";
import type {
  BacktestView,
  ForecastsView,
  GlanceView,
  ImportanceView,
  Job,
  Meta,
  NotesView,
  OverviewView,
  RegimeSpaceScene,
  RegimesView,
  RunHeader,
  RunsIndex,
  TickerSearchResponse,
  TickerValidation,
  TradeLog,
  VolatilityLandscapeScene,
} from "./types";

export type { Resource } from "./cache";

export interface ViewPayloads {
  overview: OverviewView;
  forecasts: ForecastsView;
  regimes: RegimesView;
  importance: ImportanceView;
  backtest: BacktestView;
  notes: NotesView;
}

export interface ScenePayloads {
  volatility_landscape: VolatilityLandscapeScene;
  regime_space: RegimeSpaceScene;
}

const getJson = <T,>(url: string): Promise<T> => apiGet<T>(url);

export function useMeta(): Resource<Meta> {
  return useResource<Meta>(urls.meta(), getJson);
}

export function useRunsIndex(): Resource<RunsIndex> {
  return useResource<RunsIndex>(urls.runs(), getJson);
}

/** Refetch GET /api/runs (after a job finishes or a cached result becomes active). */
export function invalidateRunsIndex(): void {
  invalidate(urls.runs());
}

/**
 * Refetch every response that lists runs: GET /api/runs and GET /api/runs/{id}/notes of every run
 * (its recent_runs table). Call when a job finishes (succeeded, failed or lost) or a cached result
 * becomes active. Other run payloads are immutable per run id and stay cached.
 */
export function invalidateRunLists(): void {
  invalidate((key) => isRunListKey(key, API_BASE));
}

export function useRunHeader(runId: string | null): Resource<RunHeader> {
  return useResource<RunHeader>(runId ? urls.run(runId) : null, getJson);
}

/**
 * GET /api/runs/{runId}/{view}?params. `T` defaults to the contract type of the view, e.g.
 * `useView(runId, "forecasts", { horizon: 5 })` is a Resource<ForecastsView>.
 */
export function useView<V extends ViewName, T = ViewPayloads[V]>(
  runId: string | null,
  view: V,
  params?: QueryParams,
): Resource<T> {
  return useResource<T>(runId ? urls.view(runId, view, params) : null, getJson);
}

export function useTradeLog(runId: string | null, strategy: string | null): Resource<TradeLog> {
  return useResource<TradeLog>(runId && strategy ? urls.trades(runId, strategy) : null, getJson);
}

export function useScene<S extends SceneName>(runId: string | null, scene: S): Resource<ScenePayloads[S]> {
  return useResource<ScenePayloads[S]>(runId ? sceneUrl(runId, scene) : null, getJson);
}

/** Plotly figure JSON for a chart URL built with chartUrl(). */
export interface PlotlyFigure {
  data: unknown[];
  layout: Record<string, unknown>;
  frames?: unknown[];
}

export function useChartFigure(url: string | null): Resource<PlotlyFigure> {
  return useResource<PlotlyFigure>(url, getJson);
}

// ---------------------------------------------------------------------------------------
// Jobs: Server-Sent Events with automatic polling fallback (./stream.ts)
// ---------------------------------------------------------------------------------------
export function isJobTerminal(job: Job | null | undefined): boolean {
  return job?.status === "succeeded" || job?.status === "failed";
}

function asJob(value: unknown): Job | null {
  if (typeof value !== "object" || value === null) return null;
  const v = value as Partial<Job> & { job?: unknown };
  if (typeof v.job_id === "string" && typeof v.status === "string") return v as Job;
  if (v.job !== undefined) return asJob(v.job);
  return null;
}

const JOB_STREAM: StreamSpec<Job> = {
  snapshotUrl: urls.job,
  eventsUrl: urls.jobEvents,
  parse: asJob,
  idOf: (job) => job.job_id,
  isTerminal: isJobTerminal,
};

export interface JobState {
  job: Job | null;
  /** How updates arrive: "sse" while the event stream works, "poll" after falling back. */
  transport: "sse" | "poll" | null;
  /** Set when neither the stream nor polling could reach the server (retries continue). */
  error: unknown;
  /** The server answered 404 for this job (e.g. it restarted): nothing more will arrive. */
  lost: boolean;
}

/**
 * Follow a pipeline job. Opens GET /api/jobs/{id}/events (SSE); if the stream is unavailable or
 * drops before the job finishes, or sends nothing for 10 s (a stalled stream behind a proxy),
 * polls GET /api/jobs/{id} (1 s, backing off on errors). A 404 marks the job as lost.
 */
export function useJob(jobId: string | null): JobState {
  const { data, transport, error, lost } = useStreamedTask(jobId, JOB_STREAM);
  return useMemo(() => ({ job: data, transport, error, lost }), [data, transport, error, lost]);
}

// ---------------------------------------------------------------------------------------
// Trader-facing summary ("At a glance")
// ---------------------------------------------------------------------------------------
/**
 * GET /api/runs/{runId}/glance[?horizon=]: the plain-language summary, expected move, regime,
 * evidence grade and sizing defaults of a run. `horizon` omitted = the run's selected horizon.
 * Cached per run and horizon for the page lifetime (a run's numbers never change).
 */
export function useGlance(runId: string | null, horizon?: number | null): Resource<GlanceView> {
  return useResource<GlanceView>(runId ? urls.glance(runId, horizon) : null, getJson);
}

// ---------------------------------------------------------------------------------------
// Ticker validation (debounced)
// ---------------------------------------------------------------------------------------
export interface TickerCheck {
  status: "idle" | "checking" | "done" | "unavailable";
  result: TickerValidation | null;
  /** The symbol the result belongs to. */
  symbol: string;
}

/** Validate `symbol` with GET /api/tickers/validate after `delayMs` of no typing. */
export function useTickerValidation(symbol: string, enabled: boolean, delayMs = 450): TickerCheck {
  const [check, setCheck] = useState<TickerCheck>({ status: "idle", result: null, symbol: "" });
  const cache = useRef(new Map<string, TickerValidation>());

  useEffect(() => {
    const trimmed = symbol.trim();
    if (!enabled || trimmed === "") {
      setCheck({ status: "idle", result: null, symbol: trimmed });
      return;
    }
    const cached = cache.current.get(trimmed);
    if (cached) {
      setCheck({ status: "done", result: cached, symbol: trimmed });
      return;
    }
    const controller = new AbortController();
    setCheck({ status: "checking", result: null, symbol: trimmed });
    const timer = setTimeout(() => {
      validateTicker(trimmed, { signal: controller.signal })
        .then((result) => {
          cache.current.set(trimmed, result);
          setCheck({ status: "done", result, symbol: trimmed });
        })
        .catch((error: unknown) => {
          if (error instanceof DOMException && error.name === "AbortError") return;
          setCheck({ status: "unavailable", result: null, symbol: trimmed });
        });
    }, delayMs);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [symbol, enabled, delayMs]);

  return check;
}

// ---------------------------------------------------------------------------------------
// Ticker search (built-in list at once, online results after a short pause)
// ---------------------------------------------------------------------------------------
export interface TickerSearchOptions {
  /** Search only while true, e.g. while the suggestion list is open. Default true. */
  enabled?: boolean;
  /** Pause after the last keystroke before the online request (default 250 ms). */
  debounceMs?: number;
  /** Results requested from the server (1..20, default 10) and built-in matches shown. */
  limit?: number;
  /** An empty query lists the built-in tickers (default true); false shows nothing. */
  emptyShowsAll?: boolean;
}

export interface TickerSearchState {
  /** The normalised query the suggestions belong to (trimmed, at most 40 characters). */
  query: string;
  /**
   * Built-in matches first (instant; their order never changes), then online results that are
   * not already listed. While a newer answer is on its way, earlier online results that still
   * match the query stay listed, so the list does not flicker.
   */
  suggestions: TickerSuggestion[];
  /** "searching": the online answer for `query` is pending; "unavailable": the server was unreachable. */
  status: SearchStatus;
  /** Who answered the current query: "yahoo", "builtin" (online search unavailable) or "mixed". */
  source: TickerSearchResponse["source"] | null;
  /** Show this under the list (e.g. "Online search is unavailable right now; ..."). */
  note: string | null;
}

const SEARCH_TTL_MS = 10 * 60_000;
const SEARCH_CACHE_MAX = 200;
const searchCache = new Map<string, { at: number; response: TickerSearchResponse }>();

function cachedSearch(key: string): TickerSearchResponse | null {
  const hit = searchCache.get(key);
  if (!hit) return null;
  if (Date.now() - hit.at > SEARCH_TTL_MS) {
    searchCache.delete(key);
    return null;
  }
  return hit.response;
}

function storeSearch(key: string, response: TickerSearchResponse): void {
  // An answer with a note (online search unavailable or off) is asked again next time.
  if (response.note) return;
  searchCache.set(key, { at: Date.now(), response });
  while (searchCache.size > SEARCH_CACHE_MAX) {
    const oldest = searchCache.keys().next().value;
    if (oldest === undefined) break;
    searchCache.delete(oldest);
  }
}

/**
 * Suggestions for a ticker search box. Built-in matches (Meta.options.tickers) are computed at
 * once; GET /api/tickers/search runs `debounceMs` after the last change, and a newer query aborts
 * the older request (AbortController). Answers are cached per query for 10 minutes. The hook
 * never changes what was typed: the caller decides what a chosen suggestion does.
 */
export function useTickerSearch(
  text: string,
  builtin: readonly BuiltinTicker[] | undefined,
  options: TickerSearchOptions = {},
): TickerSearchState {
  const { enabled = true, debounceMs = SEARCH_DEBOUNCE_MS, limit = SEARCH_LIMIT, emptyShowsAll = true } = options;
  const query = normaliseQuery(text);
  const key = `${limit}:${query.toLowerCase()}`;
  const [online, setOnline] = useState<{ query: string; response: TickerSearchResponse } | null>(null);
  const [status, setStatus] = useState<SearchStatus>("idle");

  useEffect(() => {
    if (!enabled || query === "") {
      setStatus("idle");
      return;
    }
    const hit = cachedSearch(key);
    if (hit) {
      setOnline({ query, response: hit });
      setStatus("done");
      return;
    }
    setStatus("searching");
    const controller = new AbortController();
    const timer = setTimeout(() => {
      searchTickers(query, { limit, signal: controller.signal })
        .then((response) => {
          storeSearch(key, response);
          setOnline({ query, response });
          setStatus("done");
        })
        .catch((error: unknown) => {
          if (error instanceof DOMException && error.name === "AbortError") return;
          setStatus("unavailable");
        });
    }, Math.max(0, debounceMs));
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [enabled, query, key, limit, debounceMs]);

  return useMemo(() => {
    const active = enabled && query !== "";
    const local = builtinMatches(builtin, query, limit, emptyShowsAll);
    let onlineItems: TickerSuggestion[] = [];
    if (online && query !== "") {
      const items = online.response.results.map(fromSearchResult);
      onlineItems = online.query === query ? items : items.filter((s) => matchesQuery(s, query));
    }
    const current = online && online.query === query ? online.response : null;
    const shownStatus: SearchStatus = active ? status : "idle";
    return {
      query,
      suggestions: mergeSuggestions(local, onlineItems),
      status: shownStatus,
      source: current?.source ?? null,
      note: active ? searchNote(shownStatus, current) : null,
    };
  }, [builtin, query, limit, emptyShowsAll, online, status, enabled]);
}
