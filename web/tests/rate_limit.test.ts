// Visitor limits of the public site (src/state/rateLimit.ts, used by api/client.ts and
// state/AppState.tsx): a 429 is shown as its plain "Please wait a moment" message where analyses
// and comparisons start, a limited symbol search quietly keeps the built-in list with a note, and
// nothing crashes when the 429 has no readable body.
import { test } from "node:test";
import assert from "node:assert/strict";
import type { ApiError } from "../src/api/types.ts";
import { builtinMatches, mergeSuggestions, searchNote } from "../src/lib/tickerSearch.ts";
import {
  NOTHING_STARTED,
  RATE_LIMIT_TITLE,
  RATE_LIMITED_STATUS,
  SEARCH_LIMITED_NOTE,
  isRateLimited,
  limitedSearchResponse,
  parseRetryAfter,
  rateLimitMessage,
  rateLimitNotice,
  waitPhrase,
} from "../src/state/rateLimit.ts";

const SERVER_429: ApiError = {
  status: 429,
  error: {
    kind: "warning",
    title: "Please wait a moment",
    text: "This free public site limits how often new analyses can start so it stays available for everyone. You can start another analysis in about 5 minutes. Nothing was started; what you are viewing now is unchanged.",
    extra: [],
    details: null,
  },
};

test("Retry-After is read as seconds or as an HTTP date", () => {
  assert.equal(parseRetryAfter("300"), 300);
  assert.equal(parseRetryAfter(" 7 "), 7);
  assert.equal(parseRetryAfter("0"), 0);
  for (const bad of [null, undefined, "", "  ", "soon", "-5", "1.5"]) assert.equal(parseRetryAfter(bad), null, String(bad));
  const now = Date.UTC(2026, 8, 30, 12, 0, 0);
  assert.equal(parseRetryAfter(new Date(now + 90_000).toUTCString(), now), 90);
  assert.equal(parseRetryAfter(new Date(now - 90_000).toUTCString(), now), 0);
});

test("waiting times are worded like the server words them", () => {
  const cases: [number | null, string][] = [
    [0.2, "in a few seconds"],
    [9, "in a few seconds"],
    [12, "in about 15 seconds"],
    [50, "in about 50 seconds"],
    [61, "in about a minute"],
    [89, "in about a minute"],
    [300, "in about 5 minutes"],
    [420.5, "in about 8 minutes"],
    [900, "in about 15 minutes"],
    [3600, "in about 60 minutes"],
    [4 * 3600, "in about 4 hours"],
    [null, "in a few minutes"],
    [Number.NaN, "in a few minutes"],
  ];
  for (const [seconds, phrase] of cases) assert.equal(waitPhrase(seconds), phrase, String(seconds));
});

test("a 429 with the server's message is shown as the server words it", () => {
  const m = rateLimitMessage(SERVER_429, 300);
  assert.equal(m.title, RATE_LIMIT_TITLE);
  assert.equal(m.kind, "warning");
  assert.equal(m.text, SERVER_429.error.text);
  // An "error" kind is softened: waiting is not a failure.
  assert.equal(rateLimitMessage({ status: 429, error: { ...SERVER_429.error, kind: "error", title: null } }, 60).kind, "warning");
  assert.equal(rateLimitMessage({ status: 429, error: { ...SERVER_429.error, title: null } }, 60).title, RATE_LIMIT_TITLE);
});

test("a 429 without a readable body (e.g. a proxy's own page) still gets a plain message", () => {
  const m = rateLimitMessage(null, 300);
  assert.equal(m.title, RATE_LIMIT_TITLE);
  assert.equal(m.kind, "warning");
  assert.match(m.text, /try again in about 5 minutes\./);
  assert.ok(m.text.endsWith(NOTHING_STARTED), m.text);
  assert.equal(NOTHING_STARTED, "Nothing was started; what you are viewing now is unchanged.");
  // The results cache is shared by every visitor, so the text promises nothing about earlier results.
  assert.doesNotMatch(m.text, /stay available|already ran/);
  assert.match(rateLimitMessage({ status: 429, error: { kind: "warning", text: "  " } }, null).text, /in a few minutes/);
});

test("only HTTP 429 answers are treated as visitor limits", () => {
  const limited = { status: RATE_LIMITED_STATUS, retryAfterS: 300, body: SERVER_429 };
  assert.ok(isRateLimited(limited));
  assert.equal(rateLimitNotice(limited)?.text, SERVER_429.error.text);
  assert.equal(rateLimitNotice({ status: 429, retryAfterS: null, body: null })?.title, RATE_LIMIT_TITLE);
  for (const other of [{ status: 500, retryAfterS: null, body: null }, { status: 0 }, null, undefined, "429", new Error("x")]) {
    assert.equal(isRateLimited(other), false);
    assert.equal(rateLimitNotice(other), null);
  }
});

test("a limited symbol search quietly falls back to the built-in list with a note", () => {
  const response = limitedSearchResponse("app");
  assert.deepEqual(response, { query: "app", results: [], source: "builtin", note: SEARCH_LIMITED_NOTE });
  // The search box shows the response's note and keeps every built-in match.
  assert.equal(searchNote("done", response), SEARCH_LIMITED_NOTE);
  const builtin = [
    { symbol: "AAPL", name: "Apple Inc." },
    { symbol: "SPY", name: "SPDR S&P 500 ETF Trust" },
  ];
  const local = builtinMatches(builtin, "app");
  assert.deepEqual(mergeSuggestions(local, []), local);
  assert.ok(local.some((s) => s.symbol === "AAPL"));
  assert.match(SEARCH_LIMITED_NOTE, /built-in list/);
  assert.match(SEARCH_LIMITED_NOTE, /type any symbol/);
});

test("the limit texts give no trading instructions", () => {
  const texts = [SEARCH_LIMITED_NOTE, rateLimitMessage(null, 60).text, RATE_LIMIT_TITLE];
  for (const text of texts) assert.doesNotMatch(text, /\b(buy|sell|hold|long|short)\b/i);
});
