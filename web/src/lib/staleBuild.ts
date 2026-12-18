/**
 * Failed imports can come from a network interruption or an old asset URL after deployment.
 * Reloading fetches the current index and clears cached import failures. The error alone
 * cannot tell us which cause applies.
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

export const STALE_BUILD_TITLE = "Part of the page could not load";
export const STALE_BUILD_TEXT =
  "Check your connection and reload the page. A new version of VolatilityLab may be available.";
