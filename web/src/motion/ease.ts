/**
 * Motion constants from design/tokens.json. Motion animates ONLY transform and opacity, uses one
 * easing curve, and is switched off entirely under prefers-reduced-motion.
 */
import { motionTokens } from "../tokens";

/** cubic-bezier(0.22, 1, 0.36, 1) as a motion/react easing array. */
export const ease = motionTokens.ease;
export const easeCss = motionTokens.easeCss;

export type DurationName = keyof typeof motionTokens.durationMs;

/** Durations in milliseconds (fast 160, base 240, view 320, slow 420, stagger 60). */
export const durationMs = motionTokens.durationMs;

/** Durations in seconds, as motion/react expects. */
export function seconds(name: DurationName): number {
  return motionTokens.durationMs[name] / 1000;
}

export const tiltMaxDeg = motionTokens.tiltMaxDeg;
export const orbitPeriodS = motionTokens.orbitPeriodS;

/** A motion/react transition using the token easing. */
export function transition(name: DurationName = "base", delaySeconds = 0): { duration: number; ease: typeof ease; delay: number } {
  return { duration: seconds(name), ease, delay: delaySeconds };
}
