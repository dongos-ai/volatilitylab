/**
 * Hash routes: #/overview, #/forecasts, #/regimes, #/importance, #/backtest, #/notes (the views of
 * the active run), #/industry and #/intraday (fixed research studies), #/compare (several tickers) and the hidden
 * #/gallery for visual QA. Optional query parameters: #/forecasts?h=5.
 * Pure functions (no DOM); the React hook lives in useRoute.ts.
 */

/**
 * Navigation order. The six run views describe one analysis; "compare" spans many tickers, so it
 * comes last, after a divider in the nav. Labels are plain words; the description (the link's
 * tooltip) names the technical content.
 */
export const VIEWS = [
  { id: "overview", label: "Overview", description: "At a glance: the forecast in plain words, key numbers, price history and caveats" },
  { id: "forecasts", label: "Forecasts", description: "The latest forecast and how past forecasts did on data the model had not seen (evaluation)" },
  { id: "regimes", label: "Market regimes", description: "Calm or stressed market states found by a Gaussian mixture model, with probabilities" },
  { id: "importance", label: "Model inputs", description: "Which inputs the forecasting model relies on (feature importance)" },
  { id: "backtest", label: "Backtest & risk", description: "A simulated volatility-targeting rule with costs and risk measures (backtest)" },
  { id: "notes", label: "Notes & downloads", description: "Research questions, reproducibility manifest, exports and glossary" },
  { id: "intraday", label: "Intraday study", description: "Test how pressure, reversals and trading costs affect hourly forecasts" },
  { id: "industry", label: "Industry study", description: "Explore twenty years of out-of-sample forecasts across ten US industries" },
  { id: "compare", label: "Compare tickers", description: "Analyse up to 10 tickers with the same settings and compare them side by side" },
] as const;

export type ViewId = (typeof VIEWS)[number]["id"];
/** Views that show one analysis and need an active run. */
export type RunViewId = Exclude<ViewId, "compare" | "industry" | "intraday">;
export type RouteId = ViewId | "gallery";

export interface Route {
  id: RouteId;
  params: Record<string, string>;
}

export const DEFAULT_VIEW: ViewId = "overview";

const VIEW_IDS: ReadonlySet<string> = new Set(VIEWS.map((v) => v.id));

export function isViewId(value: string): value is ViewId {
  return VIEW_IDS.has(value);
}

export function viewLabel(id: ViewId): string {
  return VIEWS.find((v) => v.id === id)?.label ?? id;
}

/** True for the views of one analysis (they need an active run); false for the fixed studies and comparison. */
export function isRunView(id: ViewId): id is RunViewId {
  return id !== "compare" && id !== "industry" && id !== "intraday";
}

/** The run views in navigation order. */
export const RUN_VIEWS: readonly RunViewId[] = VIEWS.map((v) => v.id).filter(isRunView);

/**
 * True when `hash` belongs to the router: empty, "#", or starting with "#/". Any other fragment
 * ("#main" from the skip link, an in-page anchor) is not a route: the router ignores it, neither
 * rewriting the URL nor changing the view.
 */
export function isRouteHash(hash: string): boolean {
  return hash === "" || hash === "#" || hash.startsWith("#/");
}

/**
 * Parse `location.hash`. Unknown or empty routes resolve to the default view; `canonical` is
 * false when the hash should be rewritten (history.replaceState) to the canonical form. Callers
 * check isRouteHash() first: a non-route fragment keeps the current view.
 */
export function parseHash(hash: string): Route & { canonical: boolean } {
  const raw = hash.replace(/^#/, "");
  const [pathPart = "", queryPart = ""] = raw.split("?", 2);
  const path = pathPart.replace(/^\/+|\/+$/g, "").toLowerCase();
  const params: Record<string, string> = {};
  if (queryPart !== "") {
    for (const pair of queryPart.split("&")) {
      if (pair === "") continue;
      const [k = "", v = ""] = pair.split("=", 2);
      try {
        params[decodeURIComponent(k)] = decodeURIComponent(v.replace(/\+/g, " "));
      } catch {
        params[k] = v;
      }
    }
  }
  if (path === "gallery") return { id: "gallery", params, canonical: true };
  if (isViewId(path)) {
    const canonical = buildHash(path, params) === `#${raw}`;
    return { id: path, params, canonical };
  }
  return { id: DEFAULT_VIEW, params: {}, canonical: false };
}

export function buildHash(id: RouteId, params: Record<string, string | number | boolean> = {}): string {
  const entries = Object.entries(params).filter(([, v]) => v !== "" && v !== undefined && v !== null);
  const query = entries.map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`).join("&");
  return `#/${id}${query ? `?${query}` : ""}`;
}
