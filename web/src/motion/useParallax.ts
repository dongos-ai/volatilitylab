import { useScroll, useTransform, type MotionValue } from "motion/react";
import { useReducedMotion } from "./useReducedMotion";

/**
 * Scroll-linked parallax offset for decorative depth layers (never for data). Returns a
 * MotionValue in px to pass as `style={{ y }}` on a motion element: y = -scrollY * factor, so a
 * factor of 0.08 drifts the layer up 8 px per 100 px scrolled. Transform only; 0 under reduced
 * motion.
 */
export function useParallax(factor = 0.08, maxOffset = 120): MotionValue<number> {
  const reduced = useReducedMotion();
  const { scrollY } = useScroll();
  return useTransform(scrollY, (value) => {
    if (reduced) return 0;
    const offset = -value * factor;
    return Math.max(-maxOffset, Math.min(maxOffset, offset));
  });
}
