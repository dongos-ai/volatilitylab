/**
 * A tiny keyed resource cache shared by all hooks (one request per key, many subscribers).
 *
 * Run-scoped data (a run's header, views, charts, scenes) never changes for a given run id, so it
 * is cached for the page lifetime (LRU-capped). Mutable resources (/api/runs) are refreshed with
 * `invalidate`.
 */
import { useCallback, useEffect, useSyncExternalStore } from "react";

export type ResourceStatus = "idle" | "loading" | "success" | "error";

export interface ResourceSnapshot<T> {
  status: ResourceStatus;
  data: T | undefined;
  error: unknown;
}

interface Entry {
  snapshot: ResourceSnapshot<unknown>;
  promise: Promise<void> | null;
  listeners: Set<() => void>;
  touched: number;
}

const MAX_ENTRIES = 120;
const entries = new Map<string, Entry>();
const IDLE: ResourceSnapshot<never> = Object.freeze({ status: "idle", data: undefined, error: undefined });

function entryFor(key: string): Entry {
  let entry = entries.get(key);
  if (!entry) {
    entry = { snapshot: IDLE, promise: null, listeners: new Set(), touched: Date.now() };
    entries.set(key, entry);
    evict();
  }
  entry.touched = Date.now();
  return entry;
}

function evict(): void {
  if (entries.size <= MAX_ENTRIES) return;
  const idle = [...entries.entries()]
    .filter(([, e]) => e.listeners.size === 0 && e.promise === null)
    .sort((a, b) => a[1].touched - b[1].touched);
  for (const [key] of idle.slice(0, entries.size - MAX_ENTRIES)) entries.delete(key);
}

function publish(entry: Entry, snapshot: ResourceSnapshot<unknown>): void {
  entry.snapshot = snapshot;
  for (const listener of [...entry.listeners]) listener();
}

/** Start (or join) the request for `key`. `force` refetches even if data is cached. */
export function fetchResource<T>(key: string, fetcher: () => Promise<T>, force = false): Promise<void> {
  const entry = entryFor(key);
  if (entry.promise) return entry.promise;
  if (!force && entry.snapshot.status === "success") return Promise.resolve();
  publish(entry, { status: "loading", data: entry.snapshot.data, error: undefined });
  const promise = fetcher().then(
    (data) => {
      entry.promise = null;
      publish(entry, { status: "success", data, error: undefined });
    },
    (error: unknown) => {
      entry.promise = null;
      publish(entry, { status: "error", data: entry.snapshot.data, error });
    },
  );
  entry.promise = promise;
  return promise;
}

/** Cached data for `key` (undefined when not loaded). */
export function peekResource<T>(key: string): T | undefined {
  return entries.get(key)?.snapshot.data as T | undefined;
}

/** Mark matching entries stale and refetch those that are being watched. */
export function invalidate(match: string | ((key: string) => boolean)): void {
  const test = typeof match === "string" ? (key: string) => key === match || key.startsWith(`${match}?`) : match;
  for (const [key, entry] of entries) {
    if (!test(key)) continue;
    if (entry.listeners.size === 0) {
      entries.delete(key);
    } else if (entry.snapshot.status !== "loading") {
      publish(entry, { ...entry.snapshot, status: "idle" });
    }
  }
}

export interface Resource<T> extends ResourceSnapshot<T> {
  loading: boolean;
  reload: () => void;
}

/**
 * Subscribe to `key` and fetch it once (key null = nothing to load). The previous data stays
 * available while a reload is in flight.
 */
export function useResource<T>(key: string | null, fetcher: (key: string) => Promise<T>): Resource<T> {
  const subscribe = useCallback(
    (onChange: () => void) => {
      if (key === null) return () => undefined;
      const entry = entryFor(key);
      entry.listeners.add(onChange);
      return () => {
        entry.listeners.delete(onChange);
      };
    },
    [key],
  );
  const getSnapshot = useCallback(
    () => (key === null ? IDLE : (entries.get(key)?.snapshot ?? IDLE)) as ResourceSnapshot<T>,
    [key],
  );
  const snapshot = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

  useEffect(() => {
    if (key === null) return;
    if (snapshot.status === "idle") void fetchResource(key, () => fetcher(key));
    // The fetcher is identified by the key; re-running on fetcher identity would refetch on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, snapshot.status]);

  const reload = useCallback(() => {
    if (key !== null) void fetchResource(key, () => fetcher(key), true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return {
    ...snapshot,
    loading: key !== null && (snapshot.status === "loading" || snapshot.status === "idle"),
    reload,
  };
}
