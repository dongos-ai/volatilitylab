/**
 * Quick-start presets and examples (pure; tested in tests/). A preset is only a friendlier name
 * for the form's forecast horizon: "Next 5 trading days" is horizon 5, "Next 20 trading days
 * (about a month)" is horizon 20. Nothing else changes.
 */

export type PresetHorizon = 5 | 20;

export interface HorizonPreset {
  horizon: PresetHorizon;
  /** Full label for the quick start and the rail. */
  label: string;
  /** Short label for tight spaces (tables, chips). */
  short: string;
}

export const HORIZON_PRESETS: readonly HorizonPreset[] = [
  { horizon: 5, label: "Next 5 trading days", short: "5 trading days" },
  { horizon: 20, label: "Next 20 trading days (about a month)", short: "20 trading days" },
];

/** Used when a value cannot be mapped (the form's own default is normally 20). */
export const DEFAULT_PRESET_HORIZON: PresetHorizon = 20;

/** "Trading days" explained once, in plain words. */
export const TRADING_DAYS_NOTE =
  "A trading day is one market session: a weekday on which the exchange is open. 20 trading days are about one calendar month.";

/** Example tickers offered as chips. A convenience, not a recommendation. */
export const EXAMPLE_TICKERS = ["SPY", "QQQ", "AAPL", "NVDA", "MSFT", "TSLA"] as const;

/** 5 / "5" -> 5, 20 / "20" -> 20; anything else -> null. */
export function horizonFromPreset(value: unknown): PresetHorizon | null {
  const n = typeof value === "string" && value.trim() !== "" ? Number(value) : value;
  return n === 5 || n === 20 ? n : null;
}

export function presetForHorizon(horizon: unknown): HorizonPreset | null {
  const h = horizonFromPreset(horizon);
  return h === null ? null : (HORIZON_PRESETS.find((p) => p.horizon === h) ?? null);
}

/** Label of a horizon: the preset label when it is one, else "Next N trading days". */
export function presetLabel(horizon: number, short = false): string {
  const preset = presetForHorizon(horizon);
  if (preset) return short ? preset.short : preset.label;
  return short ? `${horizon} trading days` : `Next ${horizon} trading days`;
}
