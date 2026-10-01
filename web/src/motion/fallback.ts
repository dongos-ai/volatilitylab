/**
 * Pure helpers that keep motion from ever hiding content (no React, no DOM, no token imports, so
 * node --test can load them).
 *
 * The rule: an entrance may start near-invisible only if it is short, and it must reach its final
 * visible state even when animation frames stop (a throttled or background tab stops
 * requestAnimationFrame, the CSS animation timeline and IntersectionObserver callbacks, but not
 * timers). Every entrance therefore arms a plain timer at delay + duration + slack that forces the
 * end state (the `data-motion-done` attribute, whose CSS rule wins over animations and inline
 * styles with !important), whichever comes first: that timer or the animation's own end event.
 */

/** Extra time after the nominal end of an entrance before the fallback forces the end state. */
export const MOTION_FALLBACK_SLACK_MS = 150;

/** Longest entrance (ms) allowed to start near-invisible (opacity 0.001). */
export const MAX_HIDDEN_ENTRANCE_MS = 320;

/** Longest stagger delay (ms) before an item starts to appear, so no text waits longer. */
export const MAX_STAGGER_DELAY_MS = 240;

/** Starting opacity of entrances: never exactly 0 (a 0-opacity layer may be skipped by paint). */
export const ENTRANCE_START_OPACITY = 0.001;

function finiteNonNegative(value: number): number {
  return Number.isFinite(value) && value > 0 ? value : 0;
}

/** When the fallback timer must force the end state of an entrance (ms after it starts). */
export function entranceFallbackMs(durationMs: number, delayMs = 0, slackMs = MOTION_FALLBACK_SLACK_MS): number {
  return Math.ceil(finiteNonNegative(delayMs) + finiteNonNegative(durationMs) + finiteNonNegative(slackMs));
}

/** Entrance duration clamped to the longest duration that may start near-invisible. */
export function clampEntranceMs(durationMs: number): number {
  return Math.min(finiteNonNegative(durationMs), MAX_HIDDEN_ENTRANCE_MS);
}

/** Stagger delay of item `index` (ms), capped so the last items do not wait for long. */
export function staggerDelayMs(index: number, stepMs: number, maxMs = MAX_STAGGER_DELAY_MS): number {
  const i = Number.isFinite(index) && index > 0 ? Math.floor(index) : 0;
  return Math.min(i * finiteNonNegative(stepMs), finiteNonNegative(maxMs));
}

export interface TimerApi {
  setTimeout: (callback: () => void, ms: number) => unknown;
  clearTimeout: (handle: unknown) => void;
}

const globalTimers: TimerApi = {
  setTimeout: (callback, ms) => globalThis.setTimeout(callback, ms),
  clearTimeout: (handle) => globalThis.clearTimeout(handle as ReturnType<typeof setTimeout>),
};

export interface DoneLatch {
  /** Call when the animation reports its end (animationend / onAnimationComplete). */
  complete: () => void;
  /** Stop the timer without calling onDone (unmount). */
  cancel: () => void;
  /** True once onDone has run (by either path). */
  readonly done: boolean;
}

/**
 * Calls `onDone` exactly once: when `complete()` is called or when `ms` elapse, whichever comes
 * first. The timer is the guarantee; complete() only makes the common case faster.
 */
export function createDoneLatch(ms: number, onDone: () => void, timers: TimerApi = globalTimers): DoneLatch {
  let finished = false;
  let cancelled = false;
  let handle: unknown = null;
  const finish = (): void => {
    if (finished || cancelled) return;
    finished = true;
    if (handle !== null) timers.clearTimeout(handle);
    handle = null;
    onDone();
  };
  handle = timers.setTimeout(finish, Math.max(0, ms));
  return {
    complete: finish,
    cancel: () => {
      if (finished || cancelled) return;
      cancelled = true;
      if (handle !== null) timers.clearTimeout(handle);
      handle = null;
    },
    get done() {
      return finished;
    },
  };
}

export type RevealPhase = "static" | "armed" | "play" | "done";

export interface RectLike {
  top: number;
  bottom: number;
}

/**
 * Where a scroll reveal starts, decided synchronously at mount (before paint):
 * - "static": visible, no animation (reduced motion, hidden page, zero-height viewport, or already
 *   on screen or above it: text that can be read is never hidden);
 * - "armed": completely below the fold, so it may wait off screen (hidden) for its reveal.
 */
export function revealInitialPhase(rect: RectLike, viewportHeight: number, options: { reduced: boolean; pageHidden: boolean }): RevealPhase {
  if (options.reduced || options.pageHidden) return "static";
  if (!Number.isFinite(viewportHeight) || viewportHeight <= 0) return "static";
  return rect.top >= viewportHeight ? "armed" : "static";
}

/**
 * Where an armed reveal goes when checked without IntersectionObserver (the timer watchdog):
 * on screen -> "play"; scrolled past (above the viewport) -> "done" (no animation off screen);
 * still below the fold -> "armed".
 */
export function revealWatchdogPhase(rect: RectLike, viewportHeight: number): RevealPhase {
  if (!Number.isFinite(viewportHeight) || viewportHeight <= 0) return "done";
  if (rect.bottom <= 0) return "done";
  if (rect.top < viewportHeight) return "play";
  return "armed";
}
