/**
 * Presenting the public site's visitor limits (HTTP 429 from src/api/ratelimit.py; docs/api.md,
 * "Visitor limits"). Pure helpers, used by api/client.ts and state/AppState.tsx:
 *
 * - a 429 carries an ApiError whose Message (title "Please wait a moment", kind "warning") says in
 *   plain words when the next start is possible; it is shown as is where analyses and comparisons
 *   start. Without a readable body (e.g. a proxy's own 429 page) a plain fallback is built from the
 *   Retry-After header;
 * - a limited symbol search is not an error: the search box quietly keeps the built-in list and
 *   shows SEARCH_LIMITED_NOTE (limitedSearchResponse).
 */
import type { ApiError, Message, TickerSearchResponse } from "../api/types";

export const RATE_LIMITED_STATUS = 429;
export const RATE_LIMIT_TITLE = "Please wait a moment";
/**
 * The end of every refused start (as src/api/ratelimit.py words it). It promises nothing about
 * earlier results: the server's results cache is shared by all visitors, so they can be evicted.
 */
export const NOTHING_STARTED = "Nothing was started; what you are viewing now is unchanged.";
export const SEARCH_LIMITED_NOTE =
  "Online search is paused for a moment because this free public site limits how often it can search. Showing the built-in list; you can still type any symbol.";

/** The parts of a failed request this module needs (ApiRequestError has them). */
export interface LimitedLike {
  status: number;
  retryAfterS: number | null;
  body: ApiError | null;
}

/** True for an error object that is an HTTP 429 answer. */
export function isRateLimited(error: unknown): error is LimitedLike {
  return typeof error === "object" && error !== null && (error as { status?: unknown }).status === RATE_LIMITED_STATUS;
}

/**
 * Retry-After as whole seconds: delay-seconds ("120") or an HTTP date (seconds from `nowMs`, at
 * least 0); null when missing or unreadable.
 */
export function parseRetryAfter(value: string | null | undefined, nowMs: number = Date.now()): number | null {
  if (value === null || value === undefined) return null;
  const text = value.trim();
  if (text === "") return null;
  if (/^\d+$/.test(text)) return Number.parseInt(text, 10);
  if (!/[a-z]/i.test(text)) return null; // an HTTP date names its weekday and month
  const at = Date.parse(text);
  if (Number.isNaN(at)) return null;
  return Math.max(0, Math.ceil((at - nowMs) / 1000));
}

/** "in a few seconds", "in about 25 seconds", "in about a minute", "in about 7 minutes", ... (as the server words it). */
export function waitPhrase(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "in a few minutes";
  const s = Math.max(1, Math.ceil(seconds));
  if (s < 10) return "in a few seconds";
  if (s < 55) return `in about ${Math.ceil(s / 5) * 5} seconds`;
  if (s < 90) return "in about a minute";
  if (s < 90 * 60) return `in about ${Math.ceil(s / 60)} minutes`;
  const hours = Math.ceil(s / 3600);
  return hours <= 1 ? "in about an hour" : `in about ${hours} hours`;
}

/** The Message of a 429: the server's own words when present, else a plain fallback. */
export function rateLimitMessage(body: ApiError | null, retryAfterS: number | null): Message {
  const server = body?.error;
  if (server && server.text.trim() !== "") {
    return { ...server, kind: server.kind === "error" ? "warning" : server.kind, title: server.title ?? RATE_LIMIT_TITLE };
  }
  return {
    kind: "warning",
    title: RATE_LIMIT_TITLE,
    text: `This free public site limits how often new requests can start so it stays available for everyone. Please try again ${waitPhrase(retryAfterS)}. ${NOTHING_STARTED}`,
  };
}

/** The Message for a thrown value when it is a 429, else null. */
export function rateLimitNotice(error: unknown): Message | null {
  return isRateLimited(error) ? rateLimitMessage(error.body ?? null, error.retryAfterS ?? null) : null;
}

/** What a limited symbol search answers instead of failing: no online results, the built-in list, a note. */
export function limitedSearchResponse(query: string): TickerSearchResponse {
  return { query, results: [], source: "builtin", note: SEARCH_LIMITED_NOTE };
}
