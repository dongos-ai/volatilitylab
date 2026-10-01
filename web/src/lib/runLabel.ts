/**
 * Reader-facing names for run ids and data providers (pure; tested in tests/readability.test.ts).
 * The raw id stays available in Detailed mode and in the notes; messages use these plain labels.
 */
import { presetLabel } from "./presets.ts";

/** src/api run ids: {UTC timestamp}-{TICKER}-h{horizon}-{MKT|SYN}-{config hash}. Tickers may contain "-" (BRK-B). */
const RUN_ID = /^(\d{8}T\d{6}Z)-(.+)-h(\d+)-(MKT|SYN)-([0-9a-f]+)$/i;

export interface ParsedRunId {
  ticker: string;
  horizon: number;
  synthetic: boolean;
}

/** The parts of a run id, or null when it does not follow the pattern. */
export function parseRunId(runId: string | null | undefined): ParsedRunId | null {
  const m = RUN_ID.exec((runId ?? "").trim());
  if (!m) return null;
  const horizon = Number(m[3]);
  if (!Number.isInteger(horizon) || horizon <= 0) return null;
  return { ticker: (m[2] ?? "").toUpperCase(), horizon, synthetic: (m[4] ?? "").toUpperCase() === "SYN" };
}

/**
 * "SPY, synthetic demo data, 20 trading days" for 20260930T200551Z-SPY-h20-SYN-390847de; the id
 * itself when it cannot be parsed (never a guess).
 */
export function runLabel(runId: string | null | undefined): string {
  const parsed = parseRunId(runId);
  if (!parsed) return String(runId ?? "");
  const source = parsed.synthetic ? "synthetic demo data" : "market data";
  return `${parsed.ticker}, ${source}, ${presetLabel(parsed.horizon, true)}`;
}

const PROVIDER_NAMES: Readonly<Record<string, string>> = {
  yfinance: "Yahoo Finance",
};

/** The data provider as a reader knows it ("yfinance" -> "Yahoo Finance"); unknown names unchanged. */
export function providerName(provider: string | null | undefined): string {
  const raw = (provider ?? "").trim();
  return PROVIDER_NAMES[raw.toLowerCase()] ?? raw;
}

/** True when the display name differs from the library name (the library is then shown as a sub-line). */
export function providerIsMapped(provider: string | null | undefined): boolean {
  return (provider ?? "").trim().toLowerCase() in PROVIDER_NAMES;
}
