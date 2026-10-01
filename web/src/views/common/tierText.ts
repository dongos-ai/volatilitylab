/**
 * Plain-language helpers for the analysis tier inside the views (pure; tested in tierText.test.ts).
 *
 * The tier itself (full / short-history / basic) is decided by the pipeline and sent in
 * RunHeader.tier; the shell shows the badge and disables views a tier has no content for. The
 * views place the tier callout in their "In short" block and must recognise the server's own
 * tier caveat inside their caveat lists (it is always the first item of a short-history run's
 * regime warnings, backtest warnings, importance caveats and holdout notes) so that it can be
 * shown as the tier caveat rather than as, say, the development / holdout flip.
 *
 * Nothing here recomputes a number: the helpers only pick, group or word what the API sent.
 */
import type { AnalysisTier, Message } from "../../api/types.ts";

/** The server's tier caveat opens with the tier label and a colon ("Short-history analysis: SPY has ..."). */
const TIER_CAVEAT_LEAD = /^(short-history analysis|basic analysis)\s*:/i;

/**
 * True for the server's analysis-tier caveat, e.g. "Short-history analysis: SPY has 1,131 usable
 * daily sessions since 2022-06-01 ... so there are fewer test points and these results are less
 * reliable." (src/reporting/summary.short_history_caveat), or any caveat that says so in its own
 * words ("fewer test points").
 */
export function isTierCaveat(text: string | null | undefined): boolean {
  const t = (text ?? "").trim();
  if (t === "") return false;
  return TIER_CAVEAT_LEAD.test(t) || /fewer test points/i.test(t);
}

/** Caveats split into the tier caveat(s) and the rest, order kept; nothing is dropped. */
export function splitTierCaveats(items: readonly string[]): { tier: string[]; rest: string[] } {
  const tier: string[] = [];
  const rest: string[] = [];
  for (const item of items) (isTierCaveat(item) ? tier : rest).push(item);
  return { tier, rest };
}

/**
 * The message of a "Not available in this analysis" answer: HTTP 404 whose ApiError has kind
 * "info" (src/api/app.py: a view, chart, scene, export or trade log the run's tier lacks; text =
 * the plain reason, extra = the tier explanation). Anything else (a real failure) gives null.
 * Duck-typed on ApiRequestError's `status` and `body`, so this module stays free of the client.
 */
export function notAvailableMessage(error: unknown): Message | null {
  if (typeof error !== "object" || error === null) return null;
  const e = error as { status?: unknown; body?: { error?: Partial<Message> | null } | null };
  if (e.status !== 404) return null;
  const msg = e.body?.error;
  if (!msg || msg.kind !== "info" || typeof msg.text !== "string" || msg.text.trim() === "") return null;
  return {
    kind: "info",
    title: typeof msg.title === "string" && msg.title.trim() !== "" ? msg.title : "Not available in this analysis",
    text: msg.text,
    extra: Array.isArray(msg.extra) ? msg.extra.filter((x): x is string => typeof x === "string" && x.trim() !== "") : [],
    details: null,
  };
}

/** A model label that says there is no model ("No model (basic analysis)", runs index / status strip). */
export function isNoModelLabel(label: string | null | undefined): boolean {
  return /^\s*no model\b/i.test(label ?? "");
}

/**
 * What a run computed, in one plain clause after "It ...": the forecast and its model for a full
 * or short-history analysis, the simple estimates for a basic analysis (no model: never called a
 * forecast). `horizon` is the plain horizon ("next 20 trading days (about a month)").
 */
export function runKindText(tier: AnalysisTier, horizon: string, modelLabel: string): string {
  if (tier === "basic" || isNoModelLabel(modelLabel)) {
    return `computed simple volatility estimates (EWMA and historical volatility) for the ${horizon}. No model was tested: this is a basic analysis`;
  }
  const model = modelLabel.trim() === "" ? "the selected model" : modelLabel.trim();
  if (tier === "short") {
    return `forecast volatility for the ${horizon} with ${model}, as a short-history analysis (smaller windows, no tuning)`;
  }
  return `forecast volatility for the ${horizon} with ${model}`;
}

/** Export groups a tier can lack (the Notes downloads list names them with the reason). */
export type MissingExportGroup = "forecasts" | "backtest";

export interface MissingExports {
  group: MissingExportGroup;
  /** "Forecast and evaluation files", "Backtest files". */
  label: string;
  /** The plain reason (the manifest's `not_included`, else a built-in sentence). */
  reason: string;
}

const MISSING_LABELS: Readonly<Record<MissingExportGroup, string>> = {
  forecasts: "Forecast and evaluation files",
  backtest: "Backtest files",
};

/** Sentence-case the first letter of a reason ("basic analysis: No ..." -> "Basic analysis: No ..."). */
function capitalise(text: string): string {
  const t = text.trim();
  return t === "" ? "" : t.charAt(0).toUpperCase() + t.slice(1);
}

function withStop(text: string): string {
  const t = text.trim();
  return t === "" || /[.!?]["”’)]?$/.test(t) ? t : `${t}.`;
}

/**
 * Which export groups this run does not have, and why. The export list is authoritative (it is
 * the ZIP bundle's content): a group is missing when none of its files is listed and the tier is
 * not full. The reason is the manifest's `not_included` entry when it was loaded
 * (`notIncluded`: component -> plain reason), otherwise a built-in sentence.
 */
export function missingExports(
  tier: AnalysisTier,
  exportNames: readonly string[],
  notIncluded: Readonly<Record<string, string>> | null | undefined,
): MissingExports[] {
  if (tier === "full") return [];
  const has = (test: (name: string) => boolean): boolean => exportNames.some(test);
  const out: MissingExports[] = [];
  const reasonOf = (keys: readonly string[], fallback: string): string => {
    for (const k of keys) {
      const r = notIncluded?.[k];
      if (typeof r === "string" && r.trim() !== "") return withStop(capitalise(r));
    }
    return fallback;
  };
  const forecastFile = (n: string): boolean => n.startsWith("predictions_") || ["latest_forecast", "metrics", "per_fold", "per_year"].includes(n);
  if (!has(forecastFile)) {
    out.push({
      group: "forecasts",
      label: MISSING_LABELS.forecasts,
      reason: reasonOf(
        ["forecasts", "out_of_sample_evaluation"],
        tier === "basic"
          ? "A basic analysis has no model, so there are no forecasts and no test results to export."
          : "This analysis produced no model forecasts to export.",
      ),
    });
  }
  if (!has((n) => n.startsWith("backtest_"))) {
    out.push({
      group: "backtest",
      label: MISSING_LABELS.backtest,
      reason: reasonOf(
        ["backtest"],
        tier === "basic"
          ? "A basic analysis has no backtest: the backtest needs forecasts from a tested model."
          : "The backtest is not part of this short-history analysis.",
      ),
    });
  }
  return out;
}
