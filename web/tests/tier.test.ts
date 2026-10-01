// Analysis tiers in the shell (src/lib/tier.ts): labels, view availability from
// RunHeader.available_views (Compare and Overview always available), the plain reasons of a
// disabled view, what each tier includes, and the next-tier hint. Every string passes the
// trading-language guard.
import { test } from "node:test";
import assert from "node:assert/strict";
import type { AnalysisTierInfo } from "../src/api/types.ts";
import {
  BASIC_TIER_CAVEAT,
  SHORT_TIER_CAVEAT,
  SHORT_TIER_UNAVAILABLE,
  TIER_DESCRIPTIONS,
  TIER_LABELS,
  availableRunViews,
  daysBetween,
  historyText,
  isRunViewAvailable,
  limitedByStartDate,
  nextTierHint,
  sessionsText,
  tierContents,
  tierLabel,
  tierOf,
  unavailableViewReason,
} from "../src/lib/tier.ts";
import { findTradingInstructions } from "../src/views/overview/glance/glanceModel.ts";

const clean = (text: string | null): void => assert.deepEqual(findTradingInstructions(text ?? ""), [], text ?? "");

const REQ = { full: 1300, short: 558, basic: 63 };
const basic: AnalysisTierInfo = { tier: "basic", label: "Basic analysis", sessions: 180, first_session: "2025-12-29", explanation: "", requirements: REQ };
const short: AnalysisTierInfo = { tier: "short", label: "Short-history analysis", sessions: 764, first_session: "2023-09-14", explanation: "", requirements: REQ };
const full: AnalysisTierInfo = { tier: "full", label: "Full analysis", sessions: 2702, first_session: "2016-01-04", explanation: "", requirements: REQ };

test("labels match the brief and fall back for older servers", () => {
  assert.deepEqual(TIER_LABELS, { full: "Full analysis", short: "Short-history analysis", basic: "Basic analysis" });
  assert.equal(SHORT_TIER_CAVEAT, "Less reliable: fewer test points");
  assert.equal(BASIC_TIER_CAVEAT, "No machine-learning model");
  assert.equal(tierLabel("short"), "Short-history analysis");
  assert.equal(tierLabel("basic", "  Basic analysis (server) "), "Basic analysis (server)");
  assert.equal(tierLabel(null), "Full analysis");
  assert.equal(tierOf({ tier: basic, status: { tier: "basic" } } as never), "basic");
  assert.equal(tierOf({ status: {} } as never), "full", "older servers: full");
  assert.equal(tierOf(null), "full");
  for (const t of Object.values(TIER_DESCRIPTIONS)) clean(t);
});

test("history spans read like the server's (months below a year, else years with one decimal)", () => {
  assert.equal(historyText(63), "about 3 months");
  assert.equal(historyText(21), "about 1 month");
  assert.equal(historyText(252), "about 1.0 years");
  assert.equal(historyText(558), "about 2.2 years");
  assert.equal(historyText(1300), "about 5.2 years");
  assert.equal(historyText(0), "no history");
  assert.equal(sessionsText(764), "764 sessions (trading days)");
  assert.equal(sessionsText(1300), "1,300 sessions (trading days)");
});

test("available_views drives the nav; Overview is always there; older servers have every view", () => {
  const header = { available_views: ["overview", "notes"] };
  assert.equal(isRunViewAvailable(header, "overview"), true);
  assert.equal(isRunViewAvailable(header, "notes"), true);
  assert.equal(isRunViewAvailable(header, "forecasts"), false);
  assert.equal(isRunViewAvailable(header, "backtest"), false);
  assert.deepEqual(availableRunViews(header), ["overview", "notes"]);
  assert.equal(isRunViewAvailable({ available_views: [] }, "overview"), true, "never locked out of Overview");
  assert.equal(isRunViewAvailable({} as never, "regimes"), true);
  assert.equal(isRunViewAvailable(null, "regimes"), true);
  assert.deepEqual(availableRunViews({ available_views: ["overview", "forecasts", "importance", "backtest", "notes"] }), [
    "overview",
    "forecasts",
    "importance",
    "backtest",
    "notes",
  ]);
});

test("a disabled view says why in plain words", () => {
  assert.equal(
    unavailableViewReason(basic, "DEMO.L"),
    "Not available in a basic analysis: needs about 2.2 years of history; DEMO.L has 180 sessions (trading days).",
  );
  // A short-history analysis lacks a part only when that part's own requirement is not met (the
  // regime model's rows, the holdout size, the forecast count): never quote the full tier's
  // requirement; point to the notes (the view's own 404 reason is shown when it can be fetched).
  assert.equal(
    unavailableViewReason(short, "ARM"),
    "Not available in this short-history analysis: there is too little history for this part. Notes & downloads lists what was left out and why.",
  );
  assert.equal(unavailableViewReason(short, "ARM"), SHORT_TIER_UNAVAILABLE);
  assert.doesNotMatch(unavailableViewReason(short, "NEWCO"), /5\.2 years|1,300/);
  assert.equal(unavailableViewReason(full, "SPY"), "Not available for this analysis.");
  assert.equal(unavailableViewReason(null, "SPY"), "Not available for this analysis.");
  for (const t of [unavailableViewReason(basic, "X"), unavailableViewReason(short, "X")]) clean(t);
});

test("what a tier includes and leaves out; the basic tier says no model could be tested honestly", () => {
  assert.equal(tierContents(full, "SPY"), null);
  const b = tierContents(basic, "DEMO.L");
  assert.ok(b);
  assert.equal(b.title, "No machine-learning model");
  assert.match(b.excluded[0] ?? "", /no model could be tested honestly with 180 sessions; a tested model needs about 558/);
  assert.ok(b.included.some((i) => /Simple estimates \(EWMA and 20-day historical volatility\), not forecasts from a tested model/.test(i)));
  assert.match(b.why, /DEMO\.L has 180 sessions \(trading days\) of usable history since 2025-12-29; a tested model needs about 558 \(about 2\.2 years\)\./);
  const s = tierContents(short, "ARM");
  assert.ok(s);
  assert.equal(s.title, "Less reliable: fewer test points");
  assert.ok(s.excluded.some((i) => /Tuning/.test(i)));
  assert.ok(s.excluded.some((i) => /more than 60 trading days/.test(i)));
  for (const c of [b, s]) for (const t of [c.title, c.why, ...c.included, ...c.excluded]) clean(t);
});

test("the next-tier hint: more months of history for a new listing, an earlier start date for a short range", () => {
  // New listing (data start long after the requested start): months of trading history needed.
  const hintBasic = nextTierHint(basic, "DEMO.L", "2016-01-01");
  assert.equal(
    hintBasic,
    "About 18 more months of trading history would allow a short-history analysis with a tested model (DEMO.L has data since 2025-12-29; it needs about 558 sessions).",
  );
  const hintShort = nextTierHint(short, "ARM", "2016-01-01");
  assert.equal(
    hintShort,
    "About 2.1 more years of trading history would allow the full analysis (ARM has data since 2023-09-14; it needs about 1,300 sessions).",
  );
  assert.match(nextTierHint({ ...short, sessions: 1250 }, "X", "2016-01-01") ?? "", /^About 3 more months of trading history/);
  // Over two years missing: in years.
  assert.match(nextTierHint({ ...short, sessions: 600 }, "X", "2016-01-01") ?? "", /^About 2\.8 more years/);
  // The history starts at the chosen start date: suggest an earlier start date instead.
  const ranged = { ...short, first_session: "2023-01-03" };
  assert.equal(limitedByStartDate(ranged, "2023-01-01"), true);
  assert.equal(
    nextTierHint(ranged, "SPY", "2023-01-01"),
    "An earlier start date (under More settings) would allow the full analysis: it needs about 1,300 sessions, about 5.2 years of history.",
  );
  assert.equal(nextTierHint(full, "SPY", "2016-01-01"), null);
  assert.equal(nextTierHint({ ...short, sessions: 1400 }, "X", null), null, "not limited by the session count");
  assert.equal(daysBetween("2016-01-01", "2016-01-04"), 3);
  assert.equal(daysBetween(null, "2016-01-04"), null);
  for (const t of [hintBasic, hintShort]) clean(t);
});
