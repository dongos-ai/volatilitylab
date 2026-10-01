/**
 * The product name as people see it, and the browser-tab titles built from it.
 *
 * Internal identifiers keep the original "aqrt" prefix on purpose (the aqrt-web package, AQRT_*
 * settings, the aqrt.* localStorage keys, the virtual:aqrt-tokens module, the aqrt_dark chart
 * template): renaming them would only invalidate caches and saved preferences. The server reports
 * the same name in /api/meta (Meta.app.name); this constant is used until that has loaded.
 *
 * Pure (no DOM, no imports) so the node tests can load it.
 */

export const APP_NAME = "VolatilityLab";

/** The part of a "...Lab" wordmark that takes the accent colour. */
const ACCENT_SUFFIX = "Lab";

/**
 * Browser-tab title: "Overview: SPY | VolatilityLab" for a view of one analysis,
 * "Compare tickers | VolatilityLab" for a page without a ticker, and the bare name when there is
 * no page (the quick start).
 */
export function documentTitle(page?: string | null, ticker?: string | null, appName: string = APP_NAME): string {
  const p = page?.trim();
  if (!p) return appName;
  const t = ticker?.trim();
  return `${t ? `${p}: ${t}` : p} | ${appName}`;
}

/**
 * The wordmark split for display: ["Volatility", "Lab"] so the suffix can take the accent colour.
 * Any other name comes back whole, with an empty accent.
 */
export function wordmarkParts(name: string): [lead: string, accent: string] {
  if (name.length > ACCENT_SUFFIX.length && name.endsWith(ACCENT_SUFFIX)) {
    return [name.slice(0, -ACCENT_SUFFIX.length), ACCENT_SUFFIX];
  }
  return [name, ""];
}
