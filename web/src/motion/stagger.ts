import { useEffect, useState } from "react";
import { durationMs } from "./ease";
import { staggerDelayMs } from "./fallback";

const played = new Set<string>();

/**
 * Delay in seconds of item `index` in a staged entrance (tokens.motion.duration_ms.stagger per
 * step, capped at 240 ms so no card waits long before it appears).
 */
export function staggerDelay(index: number): number {
  return staggerDelayMs(index, durationMs.stagger) / 1000;
}

/**
 * True the first time a group (e.g. the KPI cards of run `abc`) mounts in this page session, so
 * the staged entrance plays once per run id and not on every view switch. All components that
 * mount in the same render with the same key get `true`.
 */
export function useEntranceOnce(groupKey: string | null | undefined): boolean {
  const [play] = useState(() => groupKey !== null && groupKey !== undefined && !played.has(groupKey));
  useEffect(() => {
    if (groupKey) played.add(groupKey);
  }, [groupKey]);
  return play;
}
