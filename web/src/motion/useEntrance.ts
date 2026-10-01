import { useEffect, useRef, useState, type AnimationEvent, type CSSProperties } from "react";
import { createDoneLatch, entranceFallbackMs, type DoneLatch } from "./fallback";

/** Names of the CSS entrances defined in styles/global.css ([data-motion="..."]). */
export type EntranceName = "rise" | "view-enter";

export interface EntranceAttributes {
  "data-motion"?: EntranceName;
  "data-motion-done"?: "";
  style?: CSSProperties;
  onAnimationEnd?: (event: AnimationEvent<HTMLElement>) => void;
}

/**
 * A CSS entrance that is guaranteed to end visible. Spread the result on the animated element:
 *
 *   const entrance = useEntrance("rise", play, 320, 60);
 *   <div className="kpi" {...entrance}>...</div>
 *
 * While playing, the element carries data-motion="<name>" (keyframes from opacity 0.001 and a small
 * offset to its normal style). It switches to data-motion-done (a CSS rule forcing opacity 1 and no
 * transform, with !important) on its animationend event OR on a plain timer at
 * delay + duration + 150 ms, whichever is first, so a stalled animation timeline (throttled or
 * background tab) can never leave it invisible. play = false returns no attributes (static).
 */
export function useEntrance(name: EntranceName, play: boolean, durationMs: number, delayMs = 0): EntranceAttributes {
  const [done, setDone] = useState(!play);
  const latch = useRef<DoneLatch | null>(null);

  useEffect(() => {
    if (!play) return;
    setDone(false);
    const current = createDoneLatch(entranceFallbackMs(durationMs, delayMs), () => setDone(true));
    latch.current = current;
    return () => {
      current.cancel();
      if (latch.current === current) latch.current = null;
    };
  }, [play, durationMs, delayMs]);

  if (!play) return {};
  if (done) return { "data-motion-done": "" };
  return {
    "data-motion": name,
    style: { "--motion-duration": `${durationMs}ms`, "--motion-delay": `${delayMs}ms` } as CSSProperties,
    onAnimationEnd: (event) => {
      // Only the element's own entrance, not an animation bubbling up from a descendant.
      if (event.target === event.currentTarget) latch.current?.complete();
    },
  };
}
