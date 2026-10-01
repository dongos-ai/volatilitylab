import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { useReducedMotion } from "./useReducedMotion";
import { durationMs } from "./ease";
import { clampEntranceMs, createDoneLatch, entranceFallbackMs, revealInitialPhase, revealWatchdogPhase, type DoneLatch, type RevealPhase } from "./fallback";

export interface RevealProps {
  children: ReactNode;
  className?: string;
  /** Extra delay in seconds (e.g. to follow a staged entrance). */
  delay?: number;
}

const REVEAL_MS = clampEntranceMs(durationMs.view);
const WATCHDOG_MS = 1000;

// One shared timer checks every armed reveal once a second. IntersectionObserver callbacks stop
// with animation frames in a throttled tab; timers do not, so an armed header that has come on
// screen is revealed (or, if already scrolled past, simply shown) even then.
const watchers = new Set<() => void>();
let watchdog: ReturnType<typeof setInterval> | null = null;

function watchArmed(check: () => void): () => void {
  watchers.add(check);
  if (watchdog === null) {
    watchdog = setInterval(() => {
      for (const fn of [...watchers]) fn();
    }, WATCHDOG_MS);
  }
  return () => {
    watchers.delete(check);
    if (watchers.size === 0 && watchdog !== null) {
      clearInterval(watchdog);
      watchdog = null;
    }
  };
}

/**
 * Scroll reveal for SECTION HEADERS ONLY: rises 12 px and fades in once, the first time it enters
 * the viewport. Never wrap data (numbers, tables, charts) in it.
 *
 * Content never depends on animation frames to be visible:
 * - a header that is on screen (or above it) when it mounts is shown as is, with no animation;
 * - only a header that mounts entirely below the fold waits hidden (opacity 0.001) off screen;
 * - it plays when IntersectionObserver reports it, or when the 1 s timer watchdog finds it on
 *   screen, and a timer at delay + 320 + 150 ms forces the end state whatever the animation does;
 * - reduced motion, a hidden page or print: always static and visible.
 */
export function Reveal({ children, className, delay = 0 }: RevealProps) {
  const reduced = useReducedMotion();
  const ref = useRef<HTMLDivElement>(null);
  const [phase, setPhase] = useState<RevealPhase>("static");
  const latch = useRef<DoneLatch | null>(null);
  const delayMs = Math.max(0, Math.round(delay * 1000));

  // Decided before the first paint, so a header on screen is never hidden, not even for a frame.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || typeof window === "undefined") return;
    const initial = revealInitialPhase(el.getBoundingClientRect(), window.innerHeight, {
      reduced,
      pageHidden: typeof document !== "undefined" && document.visibilityState === "hidden",
    });
    if (initial !== "static") setPhase(initial);
    // Mount only: later changes of the reduced-motion setting are handled below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (reduced) setPhase((p) => (p === "static" || p === "done" ? p : "done"));
  }, [reduced]);

  // Armed: wait for the header to come on screen.
  useEffect(() => {
    if (phase !== "armed") return;
    const el = ref.current;
    if (!el) return;
    const advance = (next: RevealPhase): void => setPhase((p) => (p === "armed" ? next : p));
    let observer: IntersectionObserver | null = null;
    if (typeof IntersectionObserver !== "undefined") {
      observer = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (entry.isIntersecting) advance("play");
            else if (entry.boundingClientRect.bottom <= 0) advance("done");
          }
        },
        { rootMargin: "0px 0px -8% 0px" },
      );
      observer.observe(el);
    }
    const unwatch = watchArmed(() => {
      const next = revealWatchdogPhase(el.getBoundingClientRect(), window.innerHeight);
      if (next !== "armed") advance(next);
    });
    return () => {
      observer?.disconnect();
      unwatch();
    };
  }, [phase]);

  // Playing: the end state is guaranteed by a timer, whatever happens to the animation.
  useEffect(() => {
    if (phase !== "play") return;
    const current = createDoneLatch(entranceFallbackMs(REVEAL_MS, delayMs), () => setPhase("done"));
    latch.current = current;
    return () => {
      current.cancel();
      if (latch.current === current) latch.current = null;
    };
  }, [phase, delayMs]);

  if (phase === "armed") {
    return (
      <div ref={ref} className={className} data-motion-armed="">
        {children}
      </div>
    );
  }
  if (phase === "play") {
    return (
      <div
        ref={ref}
        className={className}
        data-motion="rise"
        style={{ "--motion-duration": `${REVEAL_MS}ms`, "--motion-delay": `${delayMs}ms` } as CSSProperties}
        onAnimationEnd={(event) => {
          if (event.target === event.currentTarget) latch.current?.complete();
        }}
      >
        {children}
      </div>
    );
  }
  return (
    <div ref={ref} className={className} data-motion-done={phase === "done" ? "" : undefined}>
      {children}
    </div>
  );
}
