// Ticker search (src/lib/tickerSearch.ts): built-in ranking, merging online results without
// moving what is on screen, labels (text, not colour), notes and announcements. Symbols are never
// rewritten.
import { test } from "node:test";
import assert from "node:assert/strict";
import type { TickerSearchResult } from "../src/api/types.ts";
import {
  MAX_EMPTY_SUGGESTIONS,
  SEARCH_DEBOUNCE_MS,
  SEARCH_MAX_QUERY,
  SEARCH_NO_MATCH,
  SEARCH_OFFLINE_NOTE,
  builtinMatches,
  enterHighlight,
  firstMatchAnnouncement,
  fromBuiltin,
  fromSearchResult,
  instrumentTypeLabel,
  isListedSymbol,
  matchesQuery,
  mergeSuggestions,
  nameSearchStatus,
  normaliseQuery,
  rankBuiltin,
  searchAnnouncement,
  searchNote,
  stillSearchingAnnouncement,
  suggestionAccessibleName,
  suggestionSummary,
  symbolSlug,
  typeLabel,
  typedSymbol,
} from "../src/lib/tickerSearch.ts";
import { findTradingInstructions } from "../src/views/overview/glance/glanceModel.ts";

const BUILTIN = [
  { symbol: "SPY", name: "SPDR S&P 500 ETF Trust" },
  { symbol: "AAPL", name: "Apple Inc." },
  { symbol: "BRK-B", name: "Berkshire Hathaway Inc. (Class B)" },
  { symbol: "MSFT", name: "Microsoft Corporation" },
  { symbol: "AMD", name: "Advanced Micro Devices, Inc." },
];

const result = (symbol: string, name: string, type: "stock" | "etf", exchange: string | null, currency: string | null, builtin = false): TickerSearchResult => ({
  symbol,
  name,
  type,
  exchange,
  currency,
  in_builtin_list: builtin,
});

test("the query is trimmed, spaces collapsed and cut at 40 characters, as on the server", () => {
  assert.equal(normaliseQuery("  vodafone   group "), "vodafone group");
  assert.equal(normaliseQuery("x".repeat(60)).length, SEARCH_MAX_QUERY);
  assert.equal(SEARCH_MAX_QUERY, 40);
  assert.equal(SEARCH_DEBOUNCE_MS, 250);
});

test("built-in matches: exact symbol, symbol prefix, name prefix, then substrings; '.' finds '-'", () => {
  // Symbol prefix (AAPL, AMD) before name substring (BRK-B, MSFT); ties keep the list order.
  assert.deepEqual(builtinMatches(BUILTIN, "a").map((s) => s.symbol), ["AAPL", "AMD", "BRK-B", "MSFT"]);
  assert.equal(rankBuiltin(BUILTIN[0]!, "a"), -1);
  assert.equal(rankBuiltin(BUILTIN[0]!, "spy"), 0);
  assert.deepEqual(builtinMatches(BUILTIN, "aapl").map((s) => s.symbol), ["AAPL"]);
  assert.deepEqual(builtinMatches(BUILTIN, "micro").map((s) => s.symbol), ["MSFT", "AMD"], "name prefix before name substring");
  assert.deepEqual(builtinMatches(BUILTIN, "brk.b").map((s) => s.symbol), ["BRK-B"], "a result to pick, never a substitution");
  assert.deepEqual(builtinMatches(BUILTIN, "zzzz"), []);
  // Empty query: the list itself (capped), or nothing.
  assert.equal(builtinMatches(BUILTIN, "   ").length, BUILTIN.length);
  assert.deepEqual(builtinMatches(BUILTIN, "", 10, false), []);
  assert.ok(MAX_EMPTY_SUGGESTIONS >= 59, "the whole built-in list fits");
  // Built-in rows do not know their type until the server answers.
  assert.deepEqual(fromBuiltin(BUILTIN[1]!), { symbol: "AAPL", name: "Apple Inc.", type: null, exchange: null, currency: null, builtin: true });
});

test("online results are appended; built-in rows keep their place and gain type, exchange and currency", () => {
  const local = builtinMatches(BUILTIN, "a", 3);
  const online = [
    result("AAPL", "Apple Inc.", "stock", "NasdaqGS", "USD", true),
    result("ARM", "Arm Holdings plc", "stock", "NasdaqGS", "USD"),
    result("ARKK", "ARK Innovation ETF", "etf", "NYSEArca", "USD"),
  ].map(fromSearchResult);
  const merged = mergeSuggestions(local, online);
  assert.deepEqual(merged.slice(0, local.length).map((s) => s.symbol), local.map((s) => s.symbol), "nothing on screen moves");
  const aapl = merged.find((s) => s.symbol === "AAPL");
  assert.equal(aapl?.type, "stock");
  assert.equal(aapl?.exchange, "NasdaqGS");
  assert.deepEqual(merged.slice(local.length).map((s) => s.symbol), ["ARM", "ARKK"]);
  assert.equal(merged.filter((s) => s.symbol === "AAPL").length, 1, "de-duplicated by symbol");
  // Symbols are compared and kept exactly as listed (never rewritten).
  const london = mergeSuggestions([], [fromSearchResult(result("VOD.L", "Vodafone Group Public Limited Company", "stock", "LSE", "GBp"))]);
  assert.equal(london[0]?.symbol, "VOD.L");
  assert.equal(london[0]?.currency, "GBp");
  assert.equal(mergeSuggestions([], online, 1).length, 1, "online rows are capped");
  // Provider names with runs of spaces are tidied for display; the symbol is never touched.
  const toyota = fromSearchResult(result("TOM.MU", "TOYOTA MOTOR CORP.            R", "stock", "Munich", null));
  assert.equal(toyota.name, "TOYOTA MOTOR CORP. R");
  assert.equal(toyota.symbol, "TOM.MU");
  assert.equal(toyota.currency, null, "Yahoo's search reports no currency; none is guessed");
});

test("older online results stay while they still match the query (no flicker while typing)", () => {
  const vod = fromSearchResult(result("VOD.L", "Vodafone Group Public Limited Company", "stock", "LSE", "GBp"));
  assert.equal(matchesQuery(vod, "voda"), true);
  assert.equal(matchesQuery(vod, "vod.l"), true);
  assert.equal(matchesQuery(vod, "group public"), true);
  assert.equal(matchesQuery(vod, "tesco"), false);
  assert.equal(matchesQuery(vod, ""), false);
});

test("labels are words: Stock / ETF, the provider's instrument type, accessible names", () => {
  assert.equal(typeLabel("stock"), "Stock");
  assert.equal(typeLabel("etf"), "ETF");
  assert.equal(typeLabel(null), "");
  assert.equal(instrumentTypeLabel("EQUITY"), "Stock");
  assert.equal(instrumentTypeLabel("ETF"), "ETF");
  assert.equal(instrumentTypeLabel("MUTUALFUND"), "MUTUALFUND", "anything else as reported");
  assert.equal(instrumentTypeLabel(null), null);
  const arkk = fromSearchResult(result("ARKK", "ARK Innovation ETF", "etf", "NYSEArca", "USD"));
  assert.equal(suggestionAccessibleName(arkk), "ARKK, ARK Innovation ETF, ETF, NYSEArca");
  assert.equal(suggestionSummary(arkk), "ARK Innovation ETF · ETF · NYSEArca");
  assert.equal(suggestionAccessibleName(fromBuiltin(BUILTIN[0]!)), "SPY, SPDR S&P 500 ETF Trust");
  // Option ids stay valid for symbols with '.', '-' and '&'.
  assert.match(symbolSlug("M&M.NS"), /^[A-Za-z0-9_-]+$/);
  assert.notEqual(symbolSlug("BRK.B"), symbolSlug("BRK-B"));
});

test("notes: the server's own note, the offline note when the server is unreachable, none otherwise", () => {
  assert.equal(searchNote("unavailable", null), SEARCH_OFFLINE_NOTE);
  assert.equal(searchNote("done", { note: "Online search is turned off on this server; showing the built-in list. You can still type any symbol." }), "Online search is turned off on this server; showing the built-in list. You can still type any symbol.");
  // A built-in-only answer without a note is complete (the built-in list filled the results).
  assert.equal(searchNote("done", { note: null }), null);
  assert.equal(searchNote("searching", null), null);
  assert.match(SEARCH_OFFLINE_NOTE, /You can still type any symbol/);
});

test("screen-reader summary once the search settles", () => {
  assert.equal(searchAnnouncement(0, "searching", null), "");
  assert.equal(searchAnnouncement(1, "done", null), "1 suggestion.");
  assert.equal(searchAnnouncement(7, "done", null), "7 suggestions.");
  assert.equal(searchAnnouncement(3, "searching", null), "3 suggestions. Searching online for more.");
  assert.equal(searchAnnouncement(0, "done", null), SEARCH_NO_MATCH);
  assert.equal(searchAnnouncement(2, "unavailable", SEARCH_OFFLINE_NOTE), `2 suggestions. ${SEARCH_OFFLINE_NOTE}`);
  for (const text of [SEARCH_NO_MATCH, SEARCH_OFFLINE_NOTE]) assert.deepEqual(findTradingInstructions(text), [], text);
});

test("Enter on a name being searched highlights the first match instead of running the name as a symbol", () => {
  // Typing "toyota": the list holds real matches, none of them the symbol TOYOTA.
  const items = [
    fromSearchResult(result("TM", "Toyota Motor Corporation", "stock", "NYSE", "USD")),
    fromSearchResult(result("7203.T", "TOYOTA MOTOR CORP", "stock", "Tokyo", "JPY")),
  ];
  const first = enterHighlight(items, "toyota");
  assert.equal(first?.symbol, "TM");
  assert.equal(
    firstMatchAnnouncement("toyota", items[0]!),
    "No listed symbol TOYOTA. First match highlighted: TM, Toyota Motor Corporation, stock, NYSE. Press Return to pick it, or Escape to keep what you typed.",
  );
  // A listed symbol (any case) goes to the host as typed: Enter runs or adds it.
  assert.equal(enterHighlight(items, "7203.t"), null);
  assert.equal(enterHighlight(items, " TM "), null);
  assert.equal(isListedSymbol(items, "tm"), true);
  assert.equal(isListedSymbol(items, "toyota"), false);
  assert.equal(isListedSymbol(items, ""), false);
  // Nothing to highlight: an empty field or an empty list (free typing stays possible).
  assert.equal(enterHighlight(items, "  "), null);
  assert.equal(enterHighlight([], "toyota"), null);
  // A built-in row is listed too.
  assert.equal(enterHighlight(builtinMatches(BUILTIN, "spy"), "spy"), null);
  assert.equal(enterHighlight(builtinMatches(BUILTIN, "apple"), "apple")?.symbol, "AAPL");
});

test("the field's status while searching does not call the text a symbol yet", () => {
  assert.equal(nameSearchStatus(" toyota "), 'Searching by name or symbol: pick a match, or press Escape and then Return to use "TOYOTA" as a symbol.');
  // Only plain ASCII is upper-cased (as the server does); anything else is shown as typed.
  assert.equal(typedSymbol(" vod.l "), "VOD.L");
  assert.equal(typedSymbol("straße"), "straße");
  assert.equal(
    stillSearchingAnnouncement(" toyota "),
    'Still searching stocks and ETFs for "toyota". Press Return again when the matches are listed, or Escape and then Return to use "TOYOTA" as a symbol.',
  );
  for (const text of [nameSearchStatus("toyota"), firstMatchAnnouncement("toyota", fromBuiltin(BUILTIN[0]!)), stillSearchingAnnouncement("toyota")]) {
    assert.deepEqual(findTradingInstructions(text), [], text);
  }
});
