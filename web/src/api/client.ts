/**
 * Typed fetch wrapper for the FastAPI backend (contract: ./types.ts).
 *
 * - Every non-2xx response carries an ApiError body; it is thrown as ApiRequestError, whose
 *   `message` is the backend's plain-language Message (never a stack trace).
 * - POST /api/runs returns RunResponse bodies for 200/202/409/422: `submitRun` resolves with
 *   them instead of throwing, so the caller can show "busy" and "invalid" states. POST
 *   /api/watchlist works the same way (`submitWatchlist` in ./watchlist.ts, via `postForStatus`).
 * - The public site's visitor limits answer HTTP 429 (an ApiError plus Retry-After) on POST
 *   /api/runs, POST /api/watchlist and GET /api/tickers/search. The first two throw an
 *   ApiRequestError with `rateLimited` true and `retryAfterS`; toMessage() shows its plain
 *   "Please wait a moment" message. A limited search resolves with the built-in list and a note
 *   instead (see ../state/rateLimit.ts).
 */
import type {
  ApiError,
  ChartRef,
  DisplaySettings,
  FormInputs,
  Message,
  RunAction,
  RunResponse,
  TickerSearchResponse,
  TickerValidation,
} from "./types";
import { RATE_LIMITED_STATUS, limitedSearchResponse, parseRetryAfter, rateLimitMessage } from "../state/rateLimit";

export const API_BASE: string = (import.meta.env.VITE_AQRT_API_BASE ?? "/api").replace(/\/+$/, "");

export type QueryValue = string | number | boolean | null | undefined;
export type QueryParams = Record<string, QueryValue>;

export type ViewName = "overview" | "forecasts" | "regimes" | "importance" | "backtest" | "notes";
export type SceneName = "volatility_landscape" | "regime_space";

/** Build `path?query` with booleans as "true"/"false"; null/undefined values are dropped. */
export function withQuery(path: string, params?: QueryParams): string {
  if (!params) return path;
  const qs = new URLSearchParams();
  for (const key of Object.keys(params).sort()) {
    const value = params[key];
    if (value === null || value === undefined || value === "") continue;
    qs.append(key, String(value));
  }
  const text = qs.toString();
  return text ? `${path}?${text}` : path;
}

const enc = encodeURIComponent;

export const urls = {
  meta: (): string => `${API_BASE}/meta`,
  health: (): string => `${API_BASE}/health`,
  runs: (): string => `${API_BASE}/runs`,
  run: (runId: string): string => `${API_BASE}/runs/${enc(runId)}`,
  view: (runId: string, view: ViewName, params?: QueryParams): string =>
    withQuery(`${API_BASE}/runs/${enc(runId)}/${view}`, params),
  trades: (runId: string, strategy: string): string =>
    withQuery(`${API_BASE}/runs/${enc(runId)}/backtest/trades`, { strategy }),
  job: (jobId: string): string => `${API_BASE}/jobs/${enc(jobId)}`,
  jobEvents: (jobId: string): string => `${API_BASE}/jobs/${enc(jobId)}/events`,
  tickerValidation: (symbol: string): string => withQuery(`${API_BASE}/tickers/validate`, { symbol }),
  /** GET /api/tickers/search?q=&limit= -> TickerSearchResponse (built-in list, then online stocks and ETFs). */
  tickerSearch: (query: string, limit?: number | null): string =>
    withQuery(`${API_BASE}/tickers/search`, { q: query, limit: limit ?? undefined }),
  export: (runId: string, name: string): string => `${API_BASE}/runs/${enc(runId)}/exports/${enc(name)}`,
  /** GET /api/runs/{id}/glance[?horizon=] -> GlanceView (trader-facing summary). */
  glance: (runId: string, horizon?: number | null): string =>
    withQuery(`${API_BASE}/runs/${enc(runId)}/glance`, { horizon: horizon ?? undefined }),
  /** POST (start a batch) and GET (index) /api/watchlist. */
  watchlist: (): string => `${API_BASE}/watchlist`,
  watchlistBatch: (batchId: string): string => `${API_BASE}/watchlist/${enc(batchId)}`,
  watchlistEvents: (batchId: string): string => `${API_BASE}/watchlist/${enc(batchId)}/events`,
};

/** Query parameters a chart needs: its own params, the display settings it declares, overrides. */
export function chartQuery(ref: ChartRef, display: DisplaySettings, extra?: QueryParams): QueryParams {
  const query: QueryParams = { ...(ref.params ?? {}) };
  for (const key of ref.display ?? []) {
    if (key === "window") query.window = display.window;
    else if (key === "log") query.log = display.log;
    else if (key === "baselines") query.baselines = display.baselines;
  }
  return { ...query, ...(extra ?? {}) };
}

/** GET /api/runs/{run_id}/charts/{id}?{params + display} -> Plotly figure JSON. */
export function chartUrl(runId: string, ref: ChartRef, display: DisplaySettings, extra?: QueryParams): string {
  return withQuery(`${API_BASE}/runs/${enc(runId)}/charts/${enc(ref.id)}`, chartQuery(ref, display, extra));
}

/** GET /api/runs/{run_id}/scenes/{scene_id} -> VolatilityLandscapeScene | RegimeSpaceScene. */
export function sceneUrl(runId: string, scene: SceneName): string {
  return `${API_BASE}/runs/${enc(runId)}/scenes/${enc(scene)}`;
}

// ---------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------
export class ApiRequestError extends Error {
  readonly status: number;
  readonly body: ApiError | null;
  readonly url: string;
  /** Seconds from the Retry-After header (429 answers), null when absent. */
  readonly retryAfterS: number | null;

  constructor(url: string, status: number, body: ApiError | null, fallback: string, retryAfterS: number | null = null) {
    super(body?.error?.text ?? fallback);
    this.name = "ApiRequestError";
    this.status = status;
    this.body = body;
    this.url = url;
    this.retryAfterS = retryAfterS;
  }

  /** HTTP 429: a visitor limit of the public site; nothing was started. */
  get rateLimited(): boolean {
    return this.status === RATE_LIMITED_STATUS;
  }

  get apiMessage(): Message {
    if (this.rateLimited) return rateLimitMessage(this.body, this.retryAfterS);
    return (
      this.body?.error ?? {
        kind: "error",
        title: this.status === 0 ? "The research server is not reachable" : `Request failed (HTTP ${this.status})`,
        text: this.message,
      }
    );
  }
}

function isApiError(value: unknown): value is ApiError {
  if (typeof value !== "object" || value === null) return false;
  const err = (value as { error?: unknown }).error;
  return typeof err === "object" && err !== null && typeof (err as { text?: unknown }).text === "string";
}

async function readJson(response: Response): Promise<unknown> {
  const text = await response.text();
  if (text === "") return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return null;
  }
}

function networkError(url: string, cause: unknown): ApiRequestError {
  const detail = cause instanceof Error ? cause.message : String(cause);
  return new ApiRequestError(
    url,
    0,
    null,
    `Could not reach the research server (${detail}). Check that it is running ("python -m src.api") and reload the page.`,
  );
}

export interface RequestOptions {
  signal?: AbortSignal;
}

export async function apiGet<T>(url: string, options: RequestOptions = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, { headers: { Accept: "application/json" }, signal: options.signal });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    throw networkError(url, cause);
  }
  const body = await readJson(response);
  if (!response.ok) {
    throw failure(url, response, body);
  }
  return body as T;
}

function failure(url: string, response: Response, body: unknown): ApiRequestError {
  return new ApiRequestError(
    url,
    response.status,
    isApiError(body) ? body : null,
    `The server answered HTTP ${response.status}.`,
    parseRetryAfter(response.headers.get("Retry-After")),
  );
}

export interface StatusResult<T> {
  httpStatus: number;
  body: T;
}

export type SubmitResult = StatusResult<RunResponse>;

/**
 * POST `body` as JSON. Resolves with the parsed body when the HTTP status is one of `statuses` and
 * the body has a string `status` field (the API's "status reply" convention); throws otherwise.
 */
export async function postForStatus<T>(url: string, body: unknown, statuses: ReadonlySet<number>, options: RequestOptions = {}): Promise<StatusResult<T>> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
      signal: options.signal,
    });
  } catch (cause) {
    throw networkError(url, cause);
  }
  const parsed = await readJson(response);
  const status = (parsed as { status?: unknown } | null)?.status;
  if (statuses.has(response.status) && typeof status === "string") {
    return { httpStatus: response.status, body: parsed as T };
  }
  throw failure(url, response, parsed);
}

const RUN_RESPONSE_STATUSES: ReadonlySet<number> = new Set([200, 202, 409, 422]);

/**
 * POST /api/runs. Resolves with the RunResponse for 200/202/409/422; throws otherwise, including
 * a 429 (visitor limit: `error.rateLimited`, nothing was started).
 */
export function submitRun(inputs: FormInputs, action: RunAction, options: RequestOptions = {}): Promise<SubmitResult> {
  return postForStatus<RunResponse>(urls.runs(), { inputs, action }, RUN_RESPONSE_STATUSES, options);
}

export function validateTicker(symbol: string, options: RequestOptions = {}): Promise<TickerValidation> {
  return apiGet<TickerValidation>(urls.tickerValidation(symbol), options);
}

/**
 * GET /api/tickers/search?q=&limit= (limit 1..20; the server's default is 10). When online search
 * is unavailable the server still answers, with the built-in matches (`source: "builtin"`) and a
 * `note`, so a rejection here means the research server itself could not be reached. When the
 * public site's search limit is reached (429) it also resolves, quietly: no online results,
 * `source: "builtin"` and a note (the box keeps showing the built-in list). Pass `signal` to abort
 * a stale request.
 */
export function searchTickers(query: string, options: RequestOptions & { limit?: number } = {}): Promise<TickerSearchResponse> {
  const limit = options.limit === undefined ? undefined : Math.min(20, Math.max(1, Math.round(options.limit)));
  return apiGet<TickerSearchResponse>(urls.tickerSearch(query, limit), { signal: options.signal }).catch((error: unknown) => {
    if (error instanceof ApiRequestError && error.rateLimited) return limitedSearchResponse(query);
    throw error;
  });
}

/**
 * Any thrown value -> a Message suitable for <Callout>. `title` replaces the failure's title,
 * except for a 429 (visitor limit), which keeps "Please wait a moment": it is a request to wait,
 * not a failure.
 */
export function toMessage(error: unknown, title?: string): Message {
  if (error instanceof ApiRequestError) {
    const m = error.apiMessage;
    return title && !error.rateLimited ? { ...m, title } : m;
  }
  const text = error instanceof Error ? error.message : String(error);
  return { kind: "error", title: title ?? "Something went wrong", text };
}
