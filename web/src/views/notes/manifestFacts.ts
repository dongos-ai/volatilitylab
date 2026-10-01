/**
 * The analysis-tier and listing facts of a run's experiment manifest (pure; tested in
 * manifestFacts.test.ts).
 *
 * The manifest (GET /api/runs/{id}/exports/manifest, src/reporting/manifest.py, version 1.1)
 * records the tier (`tier`, `tier_label`, `tier_info`), the settings the models actually used
 * (`effective_config_note`, `effective_config_hash`), what is not included and why
 * (`not_included`: component -> plain reason) and the provider's listing metadata
 * (`data.currency`, `data.exchange`, `data.instrument_type`). These helpers read those keys and
 * word them for the Notes view; values are shown as recorded (the currency code is never
 * rewritten). When the manifest cannot be read (older manifests have no tier keys) the same facts
 * come from the run header, which the server builds from the same result.
 */
import type { AnalysisTier, AnalysisTierInfo, StatusStrip } from "../../api/types.ts";
import { currencyLabel } from "../../lib/money.ts";
import { instrumentTypeLabel } from "../../lib/tickerSearch.ts";
import { historyText, isTier, sessionsText, TIER_LABELS } from "../../lib/tier.ts";

export interface TierFact {
  label: string;
  value: string;
  /** Plain sub line; may hold inline Markdown (code spans) when `markdown` is true. */
  sub?: string | null;
  markdown?: boolean;
  /** The value is a hash (shown in the code face). */
  hash?: boolean;
}

export interface TierFacts {
  facts: TierFact[];
  /** Where the facts come from: the manifest JSON, or the run header when the manifest had no tier keys. */
  source: "manifest" | "header";
  /** The manifest's `not_included` (component -> reason), or null. */
  notIncluded: Record<string, string> | null;
}

/** The manifest fields these facts use (everything optional: the JSON is parsed defensively). */
interface ManifestShape {
  data_mode?: unknown;
  tier?: unknown;
  tier_label?: unknown;
  tier_info?: unknown;
  effective_config_note?: unknown;
  effective_config_hash?: unknown;
  not_included?: unknown;
  data?: unknown;
}

const COMPONENT_WORDS: Readonly<Record<string, string>> = {
  forecasts: "model forecasts",
  forecast_intervals: "forecast ranges",
  out_of_sample_evaluation: "the test on unseen data (out-of-sample evaluation)",
  regimes: "market regimes",
  importance: "input importance (feature importance)",
  backtest: "the backtest",
};

const str = (v: unknown): string | null => (typeof v === "string" && v.trim() !== "" ? v.trim() : null);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const obj = (v: unknown): Record<string, unknown> | null =>
  typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null;

const fmtCount = (n: number): string => new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).format(Math.round(n));

/** Parse the manifest text; null when it is not a JSON object. */
export function parseManifest(text: string | null | undefined): ManifestShape | null {
  if (typeof text !== "string" || text.trim() === "") return null;
  try {
    return obj(JSON.parse(text)) as ManifestShape | null;
  } catch {
    return null;
  }
}

/** "a, b and c". */
function joinAnd(items: readonly string[]): string {
  if (items.length <= 1) return items[0] ?? "";
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

function capitalise(text: string): string {
  return text === "" ? "" : text.charAt(0).toUpperCase() + text.slice(1);
}

/** `not_included` as { component: reason } (non-string entries dropped). */
export function notIncludedOf(manifest: ManifestShape | null): Record<string, string> | null {
  const raw = obj(manifest?.not_included);
  if (!raw) return null;
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw)) {
    const reason = str(v);
    if (reason) out[k] = reason;
  }
  return out;
}

/**
 * One fact per distinct reason: "Not included: model forecasts, forecast ranges ... and the
 * backtest", with the reason (sentence case) as its sub line. Components keep the manifest's order.
 */
export function notIncludedFacts(notIncluded: Readonly<Record<string, string>> | null): TierFact[] {
  if (!notIncluded) return [];
  const byReason = new Map<string, string[]>();
  for (const [key, reason] of Object.entries(notIncluded)) {
    const words = COMPONENT_WORDS[key] ?? key.replace(/_/g, " ");
    const list = byReason.get(reason) ?? [];
    list.push(words);
    byReason.set(reason, list);
  }
  return [...byReason.entries()].map(([reason, parts]) => ({
    label: "Not included",
    value: capitalise(joinAnd(parts)),
    sub: capitalise(reason),
  }));
}

function tierSub(tier: AnalysisTier, info: Pick<AnalysisTierInfo, "sessions" | "first_session" | "requirements"> | null): string | null {
  if (!info) return null;
  const since = info.first_session ? ` since ${info.first_session}` : "";
  const base = `${sessionsText(info.sessions)} of usable history${since}`;
  const need = tier === "basic" ? info.requirements?.short : tier === "short" ? info.requirements?.full : null;
  if (typeof need === "number" && need > 0) {
    const what = tier === "basic" ? "a tested model needs" : "the full analysis needs";
    return `${base}; ${what} about ${fmtCount(need)} (${historyText(need)}).`;
  }
  return `${base}.`;
}

function tierInfoOf(raw: unknown): Pick<AnalysisTierInfo, "sessions" | "first_session" | "requirements"> | null {
  const o = obj(raw);
  if (!o) return null;
  const sessions = num(o.sessions);
  if (sessions === null) return null;
  const req = obj(o.requirements) ?? {};
  return {
    sessions,
    first_session: str(o.first_session) ?? "",
    requirements: { full: num(req.full) ?? Number.NaN, short: num(req.short) ?? Number.NaN, basic: num(req.basic) ?? Number.NaN },
  };
}

function settingsFact(tier: AnalysisTier, note: string | null, hash: string | null): TierFact[] {
  const value =
    tier === "short"
      ? "Short-history profile (smaller windows, no tuning)"
      : tier === "basic"
        ? "Simple estimates only (no model was fitted)"
        : "The configuration as given";
  const facts: TierFact[] = [{ label: "Settings used", value, sub: note, markdown: true }];
  if (tier === "short" && hash) facts.push({ label: "Short-history profile hash", value: hash, hash: true });
  return facts;
}

function listingFacts(currency: string | null, exchange: string | null, type: string | null, synthetic: boolean): TierFact[] {
  const facts: TierFact[] = [];
  if (synthetic) {
    facts.push({ label: "Price units", value: "Simulated price units", sub: "Synthetic demo data: no listing and no currency." });
    return facts;
  }
  facts.push(
    currency
      ? { label: "Listing currency", value: currency, sub: `${currencyLabel(currency)}, as reported by the data provider. Every price and money amount of this run is in it.` }
      : { label: "Listing currency", value: "Not reported", sub: "The data provider reported no currency for this listing." },
  );
  if (exchange) facts.push({ label: "Exchange", value: exchange });
  const typeText = instrumentTypeLabel(type);
  if (typeText && type) facts.push({ label: "Instrument type", value: typeText, sub: typeText.toUpperCase() !== type.toUpperCase() ? `recorded as “${type}”` : null });
  return facts;
}

export interface HeaderFallback {
  tier: AnalysisTierInfo | null | undefined;
  status: Pick<StatusStrip, "tier" | "tier_label" | "currency" | "exchange" | "instrument_type">;
  isSynthetic: boolean;
}

/**
 * The tier and listing facts: from the manifest when it records a tier (manifest 1.1), otherwise
 * from the run header. Order: tier, settings used, what is not included, listing.
 */
export function tierFacts(manifest: ManifestShape | null, header: HeaderFallback): TierFacts {
  const mTier = str(manifest?.tier);
  if (manifest && mTier && isTier(mTier)) {
    const data = obj(manifest.data) ?? {};
    const synthetic = data.is_synthetic === true || (typeof manifest.data_mode === "string" && manifest.data_mode !== "market");
    const notIncluded = notIncludedOf(manifest);
    const facts: TierFact[] = [
      { label: "Analysis tier", value: str(manifest.tier_label) ?? TIER_LABELS[mTier], sub: tierSub(mTier, tierInfoOf(manifest.tier_info)) },
      ...settingsFact(mTier, str(manifest.effective_config_note), str(manifest.effective_config_hash)),
      ...notIncludedFacts(notIncluded),
      ...listingFacts(str(data.currency), str(data.exchange), str(data.instrument_type), synthetic),
    ];
    return { facts, source: "manifest", notIncluded };
  }
  const info = header.tier ?? null;
  const tier: AnalysisTier = isTier(info?.tier) ? info.tier : isTier(header.status.tier) ? header.status.tier : "full";
  const facts: TierFact[] = [
    { label: "Analysis tier", value: str(info?.label) ?? str(header.status.tier_label) ?? TIER_LABELS[tier], sub: tierSub(tier, info) },
    ...listingFacts(str(header.status.currency), str(header.status.exchange), str(header.status.instrument_type), header.isSynthetic),
  ];
  return { facts, source: "header", notIncluded: null };
}
