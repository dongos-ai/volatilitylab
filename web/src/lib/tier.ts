/**
 * Analysis tiers (full / short-history / basic): labels, view availability and the plain
 * explanations the shell and the views show. Pure functions (no DOM, no React), runnable under
 * `node --test` (tests/tier.test.ts). The tier itself is decided by the pipeline from the number
 * of usable daily sessions; the frontend only explains it and never hides it.
 */
import type { AnalysisTier, AnalysisTierInfo, RunHeader } from "../api/types.ts";
import { RUN_VIEWS, type RunViewId } from "./routes.ts";

export const TIER_LABELS: Readonly<Record<AnalysisTier, string>> = {
  full: "Full analysis",
  short: "Short-history analysis",
  basic: "Basic analysis",
};

/** The prominent caveat of a short-history analysis. */
export const SHORT_TIER_CAVEAT = "Less reliable: fewer test points";
/** The prominent caveat of a basic analysis. */
export const BASIC_TIER_CAVEAT = "No machine-learning model";

/** One-line explanations, used when the server sends none (tooltips, docs, gallery). */
export const TIER_DESCRIPTIONS: Readonly<Record<AnalysisTier, string>> = {
  full: "The standard research protocol: a machine-learning forecast tested on data it had not seen, with about 5 or more years of history.",
  short:
    "The same model and test protocol on smaller windows, without tuning and with inputs that need at most 60 trading days of history. Fewer test points, so the results are less reliable.",
  basic:
    "No machine-learning model: with this little history no model could be tested honestly. Recent volatility, simple estimates (EWMA and historical volatility) and the typical move they imply.",
};

/** About 252 trading sessions a year, 21 a month. */
export const SESSIONS_PER_YEAR = 252;
export const SESSIONS_PER_MONTH = 21;

/** Views a basic analysis has no content for (the server's available_views is authoritative). */
export const MODEL_VIEWS: readonly RunViewId[] = ["forecasts", "regimes", "importance", "backtest"];

export function isTier(value: unknown): value is AnalysisTier {
  return value === "full" || value === "short" || value === "basic";
}

/** The run's tier; "full" for older servers that do not report one. */
export function tierOf(header: Pick<RunHeader, "tier" | "status"> | null | undefined): AnalysisTier {
  const t = header?.tier?.tier ?? header?.status?.tier;
  return isTier(t) ? t : "full";
}

export function tierLabel(tier: AnalysisTier | null | undefined, serverLabel?: string | null): string {
  if (serverLabel && serverLabel.trim() !== "") return serverLabel.trim();
  return isTier(tier) ? TIER_LABELS[tier] : TIER_LABELS.full;
}

const fmtCount = (n: number): string => new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).format(Math.round(n));

/**
 * "about 3 months" below one year, else "about 2.2 years" (one decimal), for a number of
 * sessions; the same spans the server writes (src/data/quality.py trading_span).
 */
export function historyText(sessions: number): string {
  if (!Number.isFinite(sessions) || sessions <= 0) return "no history";
  if (sessions < SESSIONS_PER_YEAR) {
    const months = Math.max(1, Math.round(sessions / SESSIONS_PER_MONTH));
    return `about ${months} ${months === 1 ? "month" : "months"}`;
  }
  return `about ${(sessions / SESSIONS_PER_YEAR).toFixed(1)} years`;
}

/** "764 sessions (trading days)". */
export function sessionsText(sessions: number): string {
  return `${fmtCount(sessions)} ${Math.round(sessions) === 1 ? "session" : "sessions"} (trading days)`;
}

/**
 * Whether a run view has content for this run (RunHeader.available_views). Overview is always
 * available; older servers without the field have every view.
 */
export function isRunViewAvailable(header: Pick<RunHeader, "available_views"> | null | undefined, view: RunViewId): boolean {
  if (view === "overview") return true;
  const list = header?.available_views;
  if (!Array.isArray(list)) return true;
  return list.includes(view);
}

/** The run views that have content, in navigation order. */
export function availableRunViews(header: Pick<RunHeader, "available_views"> | null | undefined): RunViewId[] {
  return RUN_VIEWS.filter((v) => isRunViewAvailable(header, v));
}

/**
 * What a short-history analysis says about a part it lacks when the server's own reason is not at
 * hand. No requirement number: the real limit is that part's own (the regime model's complete
 * rows, the holdout size for importance, the number of out-of-sample forecasts for the backtest),
 * not the full tier's history requirement. The server states it in the view's 404 answer and in
 * the notes (Notes & downloads).
 */
export const SHORT_TIER_UNAVAILABLE =
  "Not available in this short-history analysis: there is too little history for this part. Notes & downloads lists what was left out and why.";

/**
 * Why a view is not available (nav tooltip and the panel of a direct URL), e.g. "Not available in
 * a basic analysis: needs about 2.5 years of history; ARM has 180 sessions (trading days)." A
 * basic analysis lacks every model view for one reason (no tested model), so the requirement is
 * quoted. A short-history analysis lacks a view only when that part's own requirement is not met,
 * so the generic SHORT_TIER_UNAVAILABLE is returned (shell/UnavailableView shows the server's
 * precise reason when it can fetch it).
 */
export function unavailableViewReason(info: AnalysisTierInfo | null | undefined, ticker: string): string {
  if (!info || !isTier(info.tier) || info.tier === "full") return "Not available for this analysis.";
  if (info.tier === "short") return SHORT_TIER_UNAVAILABLE;
  const need = info.requirements?.short;
  const needText = typeof need === "number" && need > 0 ? `needs ${historyText(need)} of history` : "needs a longer price history";
  return `Not available in a basic analysis: ${needText}; ${ticker} has ${sessionsText(info.sessions)}.`;
}

/** Whole days between two ISO dates (b - a); null when either is not a date. */
export function daysBetween(a: string | null | undefined, b: string | null | undefined): number | null {
  if (!a || !b) return null;
  const ta = Date.parse(`${a.slice(0, 10)}T00:00:00Z`);
  const tb = Date.parse(`${b.slice(0, 10)}T00:00:00Z`);
  if (!Number.isFinite(ta) || !Number.isFinite(tb)) return null;
  return Math.round((tb - ta) / 86_400_000);
}

/** The history starts at the chosen start date (the range, not the listing, limits it). */
export function limitedByStartDate(info: Pick<AnalysisTierInfo, "first_session">, requestedStart: string | null | undefined): boolean {
  const gap = daysBetween(requestedStart, info.first_session);
  // A few days: weekends, holidays and the first returns lost to cleaning.
  return gap !== null && gap <= 10;
}

/**
 * What more history would allow, when meaningful ("About 7 more months of history would allow a
 * short-history analysis with a tested model ..."); null for a full analysis or when the tier is
 * not limited by the number of sessions.
 */
export function nextTierHint(info: AnalysisTierInfo | null | undefined, ticker: string, requestedStart?: string | null): string | null {
  if (!info || !isTier(info.tier) || info.tier === "full") return null;
  const next: AnalysisTier = info.tier === "basic" ? "short" : "full";
  const need = info.requirements?.[next];
  if (typeof need !== "number" || !Number.isFinite(need)) return null;
  const missing = need - info.sessions;
  if (!(missing > 0)) return null;
  const nextText = next === "short" ? "a short-history analysis with a tested model" : "the full analysis";
  if (limitedByStartDate(info, requestedStart)) {
    return `An earlier start date (under More settings) would allow ${nextText}: it needs about ${fmtCount(need)} sessions, ${historyText(need)} of history.`;
  }
  const months = Math.max(1, Math.ceil(missing / SESSIONS_PER_MONTH));
  const more =
    months >= 24 ? `About ${(missing / SESSIONS_PER_YEAR).toFixed(1)} more years` : `About ${months} more ${months === 1 ? "month" : "months"}`;
  return `${more} of trading history would allow ${nextText} (${ticker} has data since ${info.first_session}; it needs about ${fmtCount(need)} sessions).`;
}

export interface TierContents {
  /** Short title next to the badge ("Less reliable: fewer test points"). */
  title: string;
  /** Why this tier: the history and what the next tier needs. */
  why: string;
  included: string[];
  excluded: string[];
}

/** What a short-history or basic analysis includes and leaves out; null for a full analysis. */
export function tierContents(info: AnalysisTierInfo | null | undefined, ticker: string): TierContents | null {
  if (!info || !isTier(info.tier) || info.tier === "full") return null;
  const n = info.sessions;
  const since = info.first_session ? ` since ${info.first_session}` : "";
  if (info.tier === "short") {
    const full = info.requirements?.full;
    return {
      title: SHORT_TIER_CAVEAT,
      why:
        `${ticker} has ${sessionsText(n)} of usable history${since}` +
        (typeof full === "number" ? `; the full analysis needs about ${fmtCount(full)} (${historyText(full)}).` : "."),
      included: [
        "The same forecasting model and test protocol, on smaller training, calibration and test windows",
        "Forecast ranges, the comparison with simple forecasts and the backtest",
        "Market regimes and model inputs where the history allows (each view says if not)",
      ],
      excluded: [
        "Tuning of the model's settings: too few rows to tune honestly",
        "Inputs that need more than 60 trading days of history, such as the 200-day moving average and the 252-day drawdown",
      ],
    };
  }
  const short = info.requirements?.short;
  return {
    title: BASIC_TIER_CAVEAT,
    why:
      `${ticker} has ${sessionsText(n)} of usable history${since}` +
      (typeof short === "number" ? `; a tested model needs about ${fmtCount(short)} (${historyText(short)}).` : "."),
    included: [
      "Recent volatility over 5, 10, 20 and 60 trading days (where the history allows)",
      "Simple estimates (EWMA and 20-day historical volatility), not forecasts from a tested model",
      "The typical move those estimates imply over your period",
      "How volatile it is compared with its own short history",
      "The price chart, notes and downloads",
    ],
    excluded: [
      `A machine-learning forecast: no model could be tested honestly with ${fmtCount(n)} sessions` +
        (typeof short === "number" ? `; a tested model needs about ${fmtCount(short)}` : ""),
      "Forecast ranges, the evidence against simple forecasts, market regimes, model inputs and the backtest",
    ],
  };
}
