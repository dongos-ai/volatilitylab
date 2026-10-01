/**
 * Detects the "stale build" failure: the page was opened before the frontend was rebuilt or
 * redeployed, so a lazily loaded chunk (a view, plotly.js, the 3D scene) no longer exists under its
 * old hashed file name. Retrying the same import can never succeed; only reloading the page (which
 * fetches the new index.html and its new chunk names) does. Research results are kept on the
 * server, so a reload loses nothing.
 */

const STALE_CHUNK_PATTERNS: readonly RegExp[] = [
  /Failed to fetch dynamically imported module/i, // Chromium
  /error loading dynamically imported module/i, // Firefox
  /Importing a module script failed/i, // Safari
  /Unable to preload CSS/i, // Vite CSS preload
  /ChunkLoadError|Loading chunk \S+ failed/i,
];

export function isStaleChunkError(error: unknown): boolean {
  const text =
    error instanceof Error ? `${error.name}: ${error.message}` : typeof error === "string" ? error : "";
  return text !== "" && STALE_CHUNK_PATTERNS.some((re) => re.test(text));
}

export const STALE_BUILD_TITLE = "This page is out of date";
export const STALE_BUILD_TEXT =
  "VolatilityLab was updated after this page was opened, so part of it can no longer be loaded. " +
  "Reload the page to continue; your research results are kept on the server.";
