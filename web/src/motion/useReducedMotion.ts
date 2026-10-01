import { useSyncExternalStore } from "react";
import { useReducedMotion as useMotionReducedMotion } from "motion/react";

const QUERY = "(prefers-reduced-motion: reduce)";

/**
 * In-app motion preference, stored per browser. "system" follows prefers-reduced-motion;
 * "reduce" forces reduced motion even when the operating system does not ask for it (useful where
 * the OS has no such setting). It is applied as <html data-reduce-motion>, which global.css
 * treats exactly like the prefers-reduced-motion media query.
 */
export type MotionPreference = "system" | "reduce";

const PREF_KEY = "aqrt.motion";
const ROOT_ATTR = "data-reduce-motion";
const prefListeners = new Set<() => void>();

export function getMotionPreference(): MotionPreference {
  try {
    return typeof localStorage !== "undefined" && localStorage.getItem(PREF_KEY) === "reduce" ? "reduce" : "system";
  } catch {
    return "system";
  }
}

/** Mirror the stored preference onto <html> (call once before the first render). */
export function applyMotionPreference(pref: MotionPreference = getMotionPreference()): void {
  if (typeof document === "undefined") return;
  if (pref === "reduce") document.documentElement.setAttribute(ROOT_ATTR, "");
  else document.documentElement.removeAttribute(ROOT_ATTR);
}

export function setMotionPreference(pref: MotionPreference): void {
  try {
    if (pref === "reduce") localStorage.setItem(PREF_KEY, "reduce");
    else localStorage.removeItem(PREF_KEY);
  } catch {
    // storage unavailable (private mode): the preference still applies for this page view
  }
  applyMotionPreference(pref);
  prefListeners.forEach((listener) => listener());
}

/** True when the operating system asks for reduced motion. */
export function systemPrefersReducedMotion(): boolean {
  return typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia(QUERY).matches;
}

/** Current effective value: the system setting OR the in-app preference. */
export function prefersReducedMotion(): boolean {
  return systemPrefersReducedMotion() || getMotionPreference() === "reduce";
}

function subscribe(onChange: () => void): () => void {
  prefListeners.add(onChange);
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return () => {
      prefListeners.delete(onChange);
    };
  }
  const mql = window.matchMedia(QUERY);
  mql.addEventListener("change", onChange);
  window.addEventListener("focus", onChange); // settings may change while the tab is in the background
  return () => {
    prefListeners.delete(onChange);
    mql.removeEventListener("change", onChange);
    window.removeEventListener("focus", onChange);
  };
}

/**
 * True when the user asked for reduced motion (system setting or the in-app preference).
 * Combines a live subscription with motion's own hook (which also honours
 * <MotionConfig reducedMotion>). Every animated component renders its static end state when
 * this is true.
 */
export function useReducedMotion(): boolean {
  const reduced = useSyncExternalStore(subscribe, prefersReducedMotion, () => false);
  const fromMotion = useMotionReducedMotion();
  return reduced || fromMotion === true;
}

/** The in-app preference and whether the system already forces reduced motion. */
export function useMotionPreference(): { preference: MotionPreference; system: boolean; set: (p: MotionPreference) => void } {
  const preference = useSyncExternalStore(subscribe, getMotionPreference, () => "system" as MotionPreference);
  const system = useSyncExternalStore(subscribe, systemPrefersReducedMotion, () => false);
  return { preference, system, set: setMotionPreference };
}
