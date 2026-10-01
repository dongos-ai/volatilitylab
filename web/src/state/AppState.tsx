/**
 * Application state shared by the shell and the views:
 *
 * - meta (GET /api/meta), the runs index (GET /api/runs) and the active run's header;
 * - the active run id (initialised from runs.active_run_id; replaced when a job succeeds or a
 *   cached result is returned; kept when a job fails, so the previous run stays on screen);
 * - display settings (persisted in localStorage; they never trigger a run);
 * - the Simple / Detailed reading level (persisted in localStorage, "simple" by default; see
 *   state/viewMode.ts and components/Detail.tsx);
 * - the current pipeline job and the messages of the last action (a 429 from the public site's
 *   visitor limits becomes its plain "Please wait a moment" message and submit() resolves "error":
 *   nothing was started and the previous analysis stays on screen);
 * - openRun(runId): activate a stored run (e.g. a compare row) and show it.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { apiGet, submitRun, toMessage, urls } from "../api/client";
import { fetchResource, invalidate } from "../api/cache";
import {
  invalidateRunLists,
  isJobTerminal,
  useJob,
  useMeta,
  useRunHeader,
  useRunsIndex,
  type JobState,
  type Resource,
} from "../api/hooks";
import type { DisplaySettings, FormInputs, Message, Meta, RunAction, RunHeader, RunResponse, RunsIndex } from "../api/types";
import { runLabel } from "../lib/runLabel";
import { DISPLAY_STORAGE_KEY, loadDisplaySettings, writeStorage } from "../lib/storage";
import type { ViewMode } from "../lib/viewMode";
import { rateLimitNotice } from "./rateLimit";
import { setViewMode, useViewModeValue } from "./viewMode";

export type SubmitOutcome = RunResponse["status"] | "error";

export interface AppStateValue {
  meta: Resource<Meta>;
  runs: Resource<RunsIndex>;
  activeRunId: string | null;
  setActiveRunId: (runId: string | null) => void;
  /** Header of the active run (status strip, synthetic banner, inputs). */
  header: Resource<RunHeader>;
  display: DisplaySettings;
  setDisplay: (patch: Partial<DisplaySettings>) => void;
  /** Reading level: "simple" (default for first-time visitors) or "detailed". Persisted per browser. */
  viewMode: ViewMode;
  setViewMode: (mode: ViewMode) => void;
  /**
   * Activate a stored run: GET /api/runs/{runId} (which also makes it the server's active run),
   * then show it. Resolves when the header has loaded (or failed; the shell shows the error).
   * Used by compare rows. The caller navigates (the shell's CompareViewProps.openRun does both).
   */
  openRun: (runId: string) => Promise<void>;
  jobId: string | null;
  job: JobState;
  /** True from the moment a job is accepted until it succeeds or fails. */
  running: boolean;
  /** True while POST /api/runs is in flight. */
  submitting: boolean;
  lastAction: RunAction | null;
  messages: Message[];
  dismissMessages: () => void;
  /** Validation errors / hints from the last 422 response (shown next to fields and in a summary). */
  serverErrors: string[];
  serverHints: string[];
  submit: (inputs: FormInputs, action: RunAction) => Promise<SubmitOutcome>;
}

const AppStateContext = createContext<AppStateValue | null>(null);

export function useAppState(): AppStateValue {
  const value = useContext(AppStateContext);
  if (value === null) throw new Error("useAppState must be used inside <AppStateProvider>");
  return value;
}

/** Display settings only (views use this to build chart URLs). */
export function useDisplaySettings(): DisplaySettings {
  return useAppState().display;
}

function mentionsRun(messages: Message[], runId: string): boolean {
  return messages.some((m) => m.text.includes(runId) || (m.extra ?? []).some((x) => x.includes(runId)));
}

export function AppStateProvider({ children }: { children: ReactNode }) {
  const meta = useMeta();
  const runs = useRunsIndex();
  const [activeRunId, setActiveRunIdState] = useState<string | null>(null);
  const activeRef = useRef<string | null>(null);
  const initialised = useRef(false);
  const header = useRunHeader(activeRunId);

  const [display, setDisplayState] = useState<DisplaySettings>(loadDisplaySettings);
  const viewMode = useViewModeValue();
  const [jobId, setJobId] = useState<string | null>(null);
  const job = useJob(jobId);
  const [submitting, setSubmitting] = useState(false);
  const [lastAction, setLastAction] = useState<RunAction | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [serverErrors, setServerErrors] = useState<string[]>([]);
  const [serverHints, setServerHints] = useState<string[]>([]);
  const handledJob = useRef<string | null>(null);

  const setActiveRunId = useCallback((runId: string | null) => {
    initialised.current = true;
    activeRef.current = runId;
    setActiveRunIdState(runId);
  }, []);

  // The first runs index decides which run is shown on load (the server's active run, if any).
  useEffect(() => {
    if (initialised.current || runs.data === undefined) return;
    initialised.current = true;
    activeRef.current = runs.data.active_run_id;
    setActiveRunIdState(runs.data.active_run_id);
  }, [runs.data]);

  const setDisplay = useCallback((patch: Partial<DisplaySettings>) => {
    setDisplayState((prev) => {
      const next = { ...prev, ...patch };
      writeStorage(DISPLAY_STORAGE_KEY, next);
      return next;
    });
  }, []);

  const openRun = useCallback(
    async (runId: string): Promise<void> => {
      setActiveRunId(runId);
      setMessages([]);
      // Always request the header (even when cached): the GET activates the run on the server.
      await fetchResource(urls.run(runId), () => apiGet<RunHeader>(urls.run(runId)), true);
      invalidateRunLists();
    },
    [setActiveRunId],
  );

  // Job completion: switch to the new run, or keep the previous one and explain the failure.
  useEffect(() => {
    const current = job.job;
    if (!current || !isJobTerminal(current) || handledJob.current === current.job_id) return;
    handledJob.current = current.job_id;
    if (current.status === "succeeded" && current.run_id) {
      const runId = current.run_id;
      invalidate((key) => key.includes(`/runs/${encodeURIComponent(runId)}`));
      setActiveRunId(runId);
      setMessages(current.messages ?? []);
    } else {
      const next: Message[] = [];
      if (current.error) next.push(current.error);
      next.push(...(current.messages ?? []));
      if (next.length === 0) {
        next.push({ kind: "error", title: "The research run failed", text: current.message || "The job stopped without a result." });
      }
      const previous = activeRef.current;
      if (previous && !mentionsRun(next, previous)) {
        next.push({ kind: "info", text: `The views still show the previous analysis (${runLabel(previous)}).` });
      }
      setMessages(next);
    }
    // The runs index and every notes view's recent_runs now miss this job's outcome.
    invalidateRunLists();
  }, [job.job, setActiveRunId]);

  const submit = useCallback(
    async (inputs: FormInputs, action: RunAction): Promise<SubmitOutcome> => {
      setSubmitting(true);
      setLastAction(action);
      setServerErrors([]);
      setServerHints([]);
      try {
        const { body } = await submitRun(inputs, action);
        const hints = (body.hints ?? []).map<Message>((text) => ({ kind: "info", text }));
        switch (body.status) {
          case "cached": {
            if (body.run_id) setActiveRunId(body.run_id);
            setMessages([...(body.messages ?? []), ...hints]);
            invalidateRunLists();
            break;
          }
          case "queued":
          case "running": {
            setMessages(hints);
            handledJob.current = null;
            setJobId(body.job_id ?? null);
            break;
          }
          case "invalid": {
            const errors = body.errors ?? [];
            setServerErrors(errors);
            setServerHints(body.hints ?? []);
            const next: Message[] = [
              {
                kind: "error",
                title: "Please correct the research setup",
                text: errors.length === 1 ? (errors[0] ?? "") : "The server rejected these settings:",
                extra: errors.length === 1 ? [] : errors,
              },
              ...hints,
            ];
            const previous = activeRef.current;
            next.push({
              kind: "info",
              text: previous ? `Nothing was run. The views still show the previous analysis (${runLabel(previous)}).` : "Nothing was run.",
            });
            setMessages(next);
            break;
          }
          case "busy": {
            setMessages([
              {
                kind: "warning",
                title: "Another analysis is in progress",
                text: body.job_id
                  ? "Your request was not started, because only one analysis can run at a time. Its progress is shown below; press Analyse again when it has finished."
                  : "Your analysis was not started: a ticker comparison is running, and only one can run at a time. Follow it in [Compare tickers](#/compare), then press Analyse again when it has finished.",
              },
            ]);
            if (body.job_id) {
              handledJob.current = null;
              setJobId(body.job_id);
            }
            break;
          }
        }
        return body.status;
      } catch (error) {
        // A visitor limit of the public site (429) is a request to wait, not a failure: its own
        // "Please wait a moment" message says when the next analysis can start. Nothing was started.
        const next = [rateLimitNotice(error) ?? toMessage(error, "The request could not be sent")];
        const previous = activeRef.current;
        if (previous) next.push({ kind: "info", text: `The views still show the previous analysis (${runLabel(previous)}).` });
        setMessages(next);
        return "error";
      } finally {
        setSubmitting(false);
      }
    },
    [setActiveRunId],
  );

  // The server no longer knows the job (e.g. it restarted): unlock the form and say so.
  useEffect(() => {
    if (!job.lost || !jobId || handledJob.current === jobId) return;
    handledJob.current = jobId;
    const next: Message[] = [
      {
        kind: "error",
        title: "The research run was interrupted",
        text: "The server no longer has this run’s job, probably because it restarted, so its progress and result cannot be shown here. Press a button in the research setup to start again.",
      },
    ];
    const previous = activeRef.current;
    if (previous) next.push({ kind: "info", text: `The views still show the previous analysis (${runLabel(previous)}).` });
    setMessages(next);
    invalidateRunLists();
  }, [job.lost, jobId]);

  const running = jobId !== null && !isJobTerminal(job.job) && !job.lost;

  const value = useMemo<AppStateValue>(
    () => ({
      meta,
      runs,
      activeRunId,
      setActiveRunId,
      header,
      display,
      setDisplay,
      viewMode,
      setViewMode,
      openRun,
      jobId,
      job,
      running,
      submitting,
      lastAction,
      messages,
      dismissMessages: () => setMessages([]),
      serverErrors,
      serverHints,
      submit,
    }),
    [meta, runs, activeRunId, setActiveRunId, header, display, setDisplay, viewMode, openRun, jobId, job, running, submitting, lastAction, messages, serverErrors, serverHints, submit],
  );

  return <AppStateContext.Provider value={value}>{children}</AppStateContext.Provider>;
}
