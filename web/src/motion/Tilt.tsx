import { useCallback, useEffect, useRef, type HTMLAttributes, type PointerEvent, type ReactNode } from "react";
import { useReducedMotion } from "./useReducedMotion";
import { durationMs, easeCss, tiltMaxDeg } from "./ease";
import { FINE_POINTER_QUERY, useMediaQuery } from "../lib/useMediaQuery";

export interface TiltProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode;
  /** Maximum rotation in degrees (capped at tokens.motion.tilt_max_deg). */
  maxDeg?: number;
  /** Perspective distance in px. */
  perspective?: number;
  disabled?: boolean;
}

const REST = "none";

/**
 * Pointer-driven depth tilt (rotateX / rotateY <= 4 deg) with an eased, spring-free return.
 * Only for fine pointers that can hover; off for touch, coarse pointers and reduced motion.
 * Animates transform only.
 */
export function Tilt({ children, maxDeg = tiltMaxDeg, perspective = 900, disabled = false, style, ...rest }: TiltProps) {
  const ref = useRef<HTMLDivElement>(null);
  const frame = useRef<number | null>(null);
  const reduced = useReducedMotion();
  const finePointer = useMediaQuery(FINE_POINTER_QUERY);
  const enabled = !disabled && !reduced && finePointer;
  const limit = Math.min(Math.abs(maxDeg), tiltMaxDeg);

  const reset = useCallback(() => {
    const el = ref.current;
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = null;
    if (!el) return;
    el.style.transition = `transform ${durationMs.slow}ms ${easeCss}`;
    el.style.transform = REST;
    el.style.willChange = "";
  }, []);

  useEffect(() => {
    if (!enabled) reset();
  }, [enabled, reset]);

  useEffect(() => () => {
    if (frame.current !== null) cancelAnimationFrame(frame.current);
  }, []);

  const onPointerMove = (event: PointerEvent<HTMLDivElement>): void => {
    rest.onPointerMove?.(event);
    if (!enabled || event.pointerType !== "mouse") return;
    const el = ref.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const px = (event.clientX - rect.left) / rect.width - 0.5; // -0.5 .. 0.5
    const py = (event.clientY - rect.top) / rect.height - 0.5;
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = requestAnimationFrame(() => {
      frame.current = null;
      const rx = (-py * 2 * limit).toFixed(2);
      const ry = (px * 2 * limit).toFixed(2);
      el.style.willChange = "transform";
      el.style.transition = `transform ${durationMs.fast}ms ${easeCss}`;
      el.style.transform = `perspective(${perspective}px) rotateX(${rx}deg) rotateY(${ry}deg)`;
    });
  };

  const onPointerLeave = (event: PointerEvent<HTMLDivElement>): void => {
    rest.onPointerLeave?.(event);
    reset();
  };

  return (
    <div {...rest} ref={ref} style={style} onPointerMove={onPointerMove} onPointerLeave={onPointerLeave}>
      {children}
    </div>
  );
}
