/**
 * localStorage helpers that never throw (private mode, blocked storage, quota) and validate what
 * they read back. Only per-viewer conveniences live here (display settings); never results.
 */
import type { DisplaySettings } from "../api/types";

export function readStorage(key: string): unknown {
  try {
    const raw = window.localStorage.getItem(key);
    return raw === null ? undefined : (JSON.parse(raw) as unknown);
  } catch {
    return undefined;
  }
}

export function writeStorage(key: string, value: unknown): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage unavailable: the setting simply is not remembered.
  }
}

export const DISPLAY_STORAGE_KEY = "aqrt.display.v1";
export const WINDOW_CHOICES: readonly DisplaySettings["window"][] = ["All", "5y", "2y", "1y"];
export const DEFAULT_DISPLAY: DisplaySettings = { window: "All", log: false, baselines: true, retrospective: false };

/** Stored display settings, falling back field by field to the defaults. */
export function loadDisplaySettings(): DisplaySettings {
  const stored = readStorage(DISPLAY_STORAGE_KEY);
  if (typeof stored !== "object" || stored === null) return DEFAULT_DISPLAY;
  const s = stored as Partial<Record<keyof DisplaySettings, unknown>>;
  return {
    window: WINDOW_CHOICES.includes(s.window as DisplaySettings["window"]) ? (s.window as DisplaySettings["window"]) : DEFAULT_DISPLAY.window,
    log: typeof s.log === "boolean" ? s.log : DEFAULT_DISPLAY.log,
    baselines: typeof s.baselines === "boolean" ? s.baselines : DEFAULT_DISPLAY.baselines,
    retrospective: typeof s.retrospective === "boolean" ? s.retrospective : DEFAULT_DISPLAY.retrospective,
  };
}
