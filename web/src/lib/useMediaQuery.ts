import { useCallback, useSyncExternalStore } from "react";

/** Current result of a CSS media query, read synchronously (false where matchMedia is unavailable). */
export function readMediaQuery(query: string): boolean {
  return typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia(query).matches;
}

interface QueryStore {
  value: boolean;
  listeners: Set<() => void>;
  detach: (() => void) | null;
}

const stores = new Map<string, QueryStore>();

/** How often a subscribed query is re-read on a plain timer (see below). */
const POLL_MS = 1000;

function attach(query: string, store: QueryStore): () => void {
  const check = (): void => {
    const next = readMediaQuery(query);
    if (next === store.value) return;
    store.value = next;
    for (const listener of [...store.listeners]) listener();
  };
  const mql = window.matchMedia(query);
  mql.addEventListener("change", check);
  // Media-query change, resize and IntersectionObserver notifications are all delivered by the
  // browser's rendering steps, which stop in a hidden or throttled pane. Visibility, focus and
  // pageshow are ordinary tasks, and the slow poll is a plain timer: together they correct a
  // layout mode that was computed while the pane was hidden (e.g. at 0 px width) without a reload.
  window.addEventListener("resize", check);
  window.addEventListener("orientationchange", check);
  window.addEventListener("focus", check);
  window.addEventListener("pageshow", check);
  document.addEventListener("visibilitychange", check);
  const timer = setInterval(check, POLL_MS);
  return () => {
    mql.removeEventListener("change", check);
    window.removeEventListener("resize", check);
    window.removeEventListener("orientationchange", check);
    window.removeEventListener("focus", check);
    window.removeEventListener("pageshow", check);
    document.removeEventListener("visibilitychange", check);
    clearInterval(timer);
  };
}

function subscribeQuery(query: string, onChange: () => void): () => void {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return () => undefined;
  let store = stores.get(query);
  if (!store) {
    store = { value: readMediaQuery(query), listeners: new Set(), detach: null };
    stores.set(query, store);
  }
  store.listeners.add(onChange);
  if (store.detach === null) {
    store.value = readMediaQuery(query);
    store.detach = attach(query, store);
  }
  const owned = store;
  return () => {
    owned.listeners.delete(onChange);
    if (owned.listeners.size === 0 && owned.detach !== null) {
      owned.detach();
      owned.detach = null;
    }
  };
}

/**
 * Live result of a CSS media query. The value is read synchronously from matchMedia during render
 * (so the very first render already has the right layout mode, no frame or observer callback
 * needed) and kept up to date by one shared subscription per query: the media-query change event,
 * plus resize, visibility, focus and pageshow, plus a 1 s timer re-check that works even when the
 * pane's rendering is throttled. React re-renders only when the value changes.
 */
export function useMediaQuery(query: string): boolean {
  const subscribe = useCallback((onChange: () => void) => subscribeQuery(query, onChange), [query]);
  const get = useCallback(() => readMediaQuery(query), [query]);
  return useSyncExternalStore(subscribe, get, () => false);
}

/** Breakpoints (px) shared by CSS and TS. Keep in sync with src/styles/*.css. */
export const BREAKPOINTS = { phone: 768, wide: 1440 } as const;
export const DESKTOP_QUERY = `(min-width: ${BREAKPOINTS.phone}px)`;
export const FINE_POINTER_QUERY = "(hover: hover) and (pointer: fine)";
