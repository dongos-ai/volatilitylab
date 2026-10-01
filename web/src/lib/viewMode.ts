/**
 * Simple / Detailed reading level (pure; tested in tests/). The preference is per browser
 * (localStorage) and defaults to "simple" for first-time visitors.
 *
 * - Simple: each view's plain summary, key charts and key numbers. Research evidence (development
 *   period, per-fold tables, refit schedules, tuning, protocol details, full metric tables, label
 *   rules, transition counts, manifest ...) is behind a "Show full evidence" button.
 * - Detailed: everything, exactly as before the Simple mode existed. Nothing is ever deleted.
 */

import { readStorage, writeStorage } from "./storage.ts";

export type ViewMode = "simple" | "detailed";

export const VIEW_MODE_STORAGE_KEY = "aqrt.viewMode.v1";
export const DEFAULT_VIEW_MODE: ViewMode = "simple";

export const VIEW_MODE_OPTIONS: readonly { value: ViewMode; label: string }[] = [
  { value: "simple", label: "Simple" },
  { value: "detailed", label: "Detailed" },
];

/** One-line explanation shown in the switch's tooltip. */
export const VIEW_MODE_HELP =
  "Simple shows the plain summary, key charts and key numbers. Detailed adds every table, test and method detail. Nothing is removed, and you can switch at any time.";

/** A stored value -> a valid mode; anything unknown (or nothing stored yet) is the default. */
export function parseViewMode(stored: unknown): ViewMode {
  return stored === "detailed" || stored === "simple" ? stored : DEFAULT_VIEW_MODE;
}

export function isViewMode(value: unknown): value is ViewMode {
  return value === "simple" || value === "detailed";
}

/** The stored preference, or the default for first-time visitors (never throws). */
export function loadViewMode(): ViewMode {
  return parseViewMode(readStorage(VIEW_MODE_STORAGE_KEY));
}

/** Remember the preference in this browser (silently skipped when storage is unavailable). */
export function saveViewMode(mode: ViewMode): void {
  writeStorage(VIEW_MODE_STORAGE_KEY, mode);
}
