/**
 * Follow a server-side task (a pipeline job or a watchlist batch) that exposes a JSON snapshot
 * (GET .../{id}) and a Server-Sent Events stream of the same JSON (GET .../{id}/events):
 *
 * - an immediate snapshot, so the UI has the task's metadata before the first event;
 * - the SSE stream (named or unnamed events, `{job: ...}`-style wrappers accepted by `parse`);
 * - polling (1 s, backing off to 8 s on errors) when the stream is unavailable, drops before the
 *   task finishes, or sends nothing for 10 s (a stalled stream behind a proxy);
 * - a 404 marks the task as lost (e.g. the server restarted): nothing more will arrive.
 */
import { useEffect, useState } from "react";
import { ApiRequestError, apiGet } from "./client";

export interface StreamSpec<T> {
  snapshotUrl: (id: string) => string;
  eventsUrl: (id: string) => string;
  /** Validate / unwrap an event or snapshot body; null when it is not a T. */
  parse: (value: unknown) => T | null;
  /** The id a body belongs to (bodies of another id are ignored). */
  idOf: (value: T) => string;
  isTerminal: (value: T) => boolean;
}

export interface StreamState<T> {
  data: T | null;
  /** How updates arrive: "sse" while the event stream works, "poll" after falling back. */
  transport: "sse" | "poll" | null;
  /** Set when neither the stream nor polling could reach the server (retries continue). */
  error: unknown;
  /** The server answered 404 for this id: nothing more will arrive. */
  lost: boolean;
}

/** SSE event names accepted in addition to unnamed "message" events. */
export const SSE_EVENT_NAMES = ["job", "batch", "progress", "status", "update", "done", "end", "complete", "finished", "result"];
const POLL_MS = 1000;
const POLL_MAX_MS = 8000;
const STREAM_STALL_MS = 10000;

function emptyState<T>(): StreamState<T> {
  return { data: null, transport: null, error: undefined, lost: false };
}

/** Follow task `id` (null = nothing). `spec` must be a stable (module-level) object. */
export function useStreamedTask<T>(id: string | null, spec: StreamSpec<T>): StreamState<T> {
  const [state, setState] = useState<StreamState<T>>(emptyState);

  useEffect(() => {
    setState(emptyState());
    if (!id) return;
    let closed = false;
    let finished = false;
    let source: EventSource | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let watchdog: ReturnType<typeof setTimeout> | undefined;
    let polling = false;
    let failures = 0;
    const controller = new AbortController();

    const stop = (): void => {
      closed = true;
      source?.close();
      source = null;
      if (timer !== undefined) clearTimeout(timer);
      if (watchdog !== undefined) clearTimeout(watchdog);
      controller.abort();
    };

    const accept = (value: T, transport: StreamState<T>["transport"]): void => {
      if (closed || spec.idOf(value) !== id) return;
      setState((prev) => ({ data: value, transport: transport ?? prev.transport, error: undefined, lost: false }));
      if (spec.isTerminal(value)) {
        finished = true;
        stop();
      }
    };

    const poll = async (): Promise<void> => {
      if (closed) return;
      try {
        const value = spec.parse(await apiGet<unknown>(spec.snapshotUrl(id), { signal: controller.signal }));
        failures = 0;
        if (value) accept(value, "poll");
      } catch (error) {
        if (closed) return;
        if (error instanceof ApiRequestError && error.status === 404) {
          setState((prev) => ({ ...prev, transport: "poll", error, lost: true }));
          stop();
          return;
        }
        failures += 1;
        setState((prev) => ({ ...prev, transport: "poll", error }));
      }
      if (!closed && !finished) {
        const delay = failures === 0 ? POLL_MS : Math.min(POLL_MAX_MS, POLL_MS * 2 ** failures);
        timer = setTimeout(() => void poll(), delay);
      }
    };

    const startPolling = (): void => {
      if (watchdog !== undefined) clearTimeout(watchdog);
      source?.close();
      source = null;
      if (polling || closed) return;
      polling = true;
      void poll();
    };

    // Immediate snapshot, so the UI has the task's metadata before the first event.
    apiGet<unknown>(spec.snapshotUrl(id), { signal: controller.signal })
      .then((body) => {
        const value = spec.parse(body);
        if (value) accept(value, null);
      })
      .catch(() => undefined);

    if (typeof EventSource === "undefined") {
      startPolling();
    } else {
      source = new EventSource(spec.eventsUrl(id));
      const armWatchdog = (): void => {
        if (watchdog !== undefined) clearTimeout(watchdog);
        watchdog = setTimeout(() => {
          if (!closed && !finished) startPolling();
        }, STREAM_STALL_MS);
      };
      armWatchdog();
      const onEvent = (event: MessageEvent<string>): void => {
        if (source !== null) armWatchdog();
        try {
          const value = spec.parse(JSON.parse(event.data) as unknown);
          if (value) accept(value, "sse");
        } catch {
          // Ignore keep-alive or non-JSON events.
        }
      };
      source.onmessage = onEvent;
      for (const name of SSE_EVENT_NAMES) source.addEventListener(name, onEvent as EventListener);
      source.onerror = () => {
        // The stream closes normally after the final event; anything else falls back to polling.
        if (!closed && !finished) startPolling();
      };
    }

    return stop;
    // spec is a module-level constant by contract.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  return state;
}
