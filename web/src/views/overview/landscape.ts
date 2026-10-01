/**
 * Pure helpers for the volatility-landscape hero and its flat twins. The scene payload's numbers
 * are passed through unchanged; these helpers only arrange them into the contract Table / ChartRef
 * shapes the shared components render.
 */
import type { ChartRef, Message, Provenance, Table, VolatilityLandscapeScene } from "../../api/types";

/**
 * The server's "Not available in this analysis" answer (404, error.kind "info"; src/api/app.py),
 * e.g. the landscape of a basic analysis with fewer than 20 sessions of 60-day volatility. Null
 * for any other error (those stay errors, with a retry). The tier explanation in `extra` is
 * dropped: the tier callout at the top of Overview already shows it.
 */
export function notAvailableMessage(error: unknown): Message | null {
  if (typeof error !== "object" || error === null) return null;
  const e = error as { status?: unknown; body?: { error?: Partial<Message> | null } | null };
  if (e.status !== 404) return null;
  const m = e.body?.error;
  if (!m || m.kind !== "info" || typeof m.text !== "string" || m.text.trim() === "") return null;
  return { kind: "info", title: m.title ?? "Not available in this analysis", text: m.text, extra: [] };
}

/**
 * True when the scene carries a model forecast (point and range). A basic analysis has none: its
 * `latest.point`, `lower`, `upper` and `coverage` are null (only observed volatility is drawn).
 */
export function hasLandscapeForecast(scene: Pick<VolatilityLandscapeScene, "latest">): boolean {
  const p: unknown = scene.latest?.point;
  return typeof p === "number" && Number.isFinite(p);
}

/** Id of the "Volatility landscape in numbers" section (the hero readout scrolls to it). */
export const LANDSCAPE_SECTION_ID = "ov-landscape-numbers";

/** `data-evidence-key` of the readout's "See every sampled value" link (focus returns there from Detailed mode). */
export const LANDSCAPE_RETURN_KEY = "landscape-all-values";

/** Key of window `w` in the grid table ("w5", "w10", ...). */
export const windowKey = (w: number): string => `w${w}`;

/** "5-, 10-, 20- and 60-session" from [5, 10, 20, 60]. */
export function windowList(windows: number[]): string {
  if (windows.length === 0) return "";
  if (windows.length === 1) return `${windows[0]}-session`;
  const head = windows.slice(0, -1).map((w) => `${w}-`);
  return `${head.join(", ")} and ${windows[windows.length - 1]}-session`;
}

/** Last sampled session of the landscape (the latest trailing values are measured on it). */
export function lastSampledDate(scene: VolatilityLandscapeScene): string | null {
  return scene.dates.length > 0 ? (scene.dates[scene.dates.length - 1] ?? null) : null;
}

/**
 * Every sampled value of the surface as a table: one row per session (newest first), one column
 * per trailing window. Values are the scene's decimals (formatted as volatility for display).
 */
export function landscapeTable(scene: VolatilityLandscapeScene, provenance: Provenance): Table {
  const rows = scene.dates.map((date, j) => {
    const row: Record<string, string | number | null> = { date };
    scene.windows.forEach((w, i) => {
      row[windowKey(w)] = scene.z[i]?.[j] ?? null;
    });
    return row;
  });
  rows.reverse();
  return {
    id: "volatility_landscape_grid",
    title: "Trailing realised volatility at each sampled session",
    caption: `Trailing realised volatility, annualised, at each sampled session, newest first. ${scene.sampling_note}`,
    columns: [
      { key: "date", label: "Session", kind: "date" },
      ...scene.windows.map((w) => ({ key: windowKey(w), label: `${w} sessions`, kind: "vol" as const, digits: 1 })),
    ],
    rows,
    notes: null,
    provenance,
  };
}

/** ChartRef of the server-rendered heatmap of the same grid (GET .../charts/vol_landscape_heatmap). */
export function heatmapChartRef(scene: VolatilityLandscapeScene, provenance: Provenance): ChartRef {
  return {
    id: "vol_landscape_heatmap",
    // Same text as the figure's own title, so the chart shows it once (in the HTML header).
    title: "Trailing realised volatility by window",
    provenance,
    params: { horizon: scene.latest.horizon },
    height: 320,
    alt: scene.alt,
  };
}
