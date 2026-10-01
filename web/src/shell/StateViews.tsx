/**
 * Shell states around the views: run progress (in plain steps) and loading placeholders. The
 * first-run state is the quick start (QuickStart.tsx).
 */
import type { Job, RunAction } from "../api/types";
import { Icon } from "../components/Icon";
import { Skeleton } from "../components/Skeleton";
import { fmtPercentValue } from "../lib/format";
import { progressStep, stepLabels } from "../lib/progressSteps";

const ACTION_VERB: Record<RunAction, string> = {
  run: "Analysing",
  refresh: "Downloading fresh prices and analysing",
  retrain: "Retraining the models for",
};

/** id of the progress panel (the shell focuses it when the control that started a run unmounts). */
export const PROGRESS_PANEL_ID = "progress-panel";

export interface ProgressPanelProps {
  job: Job | null;
  action: RunAction | null;
  /** The run still on screen while this job works (null before the first run). */
  previousRunId: string | null;
  /** The job updates arrive by polling because the event stream failed. */
  polling?: boolean;
  connectionError?: boolean;
}

/**
 * Progress of the running analysis: the ticker, the percentage and seven plain steps
 * ("Downloading prices", "Training forecasts", ...), each marked done / current / to do with an
 * icon and text (never colour alone). Only a change of step is announced (politely): the fit
 * counter ("model fit 54 of 160") is shown next to it, outside the live region, so screen readers
 * are not flooded with an update every fraction of a second. The bar animates transform only.
 *
 * The panel can take focus (id PROGRESS_PANEL_ID): starting an analysis from the quick start
 * unmounts the pressed button, and the shell moves focus here instead of leaving it on the page.
 */
export function ProgressPanel({ job, action, previousRunId, polling = false, connectionError = false }: ProgressPanelProps) {
  const progress = Math.min(1, Math.max(0, job?.progress ?? 0));
  const step = progressStep({ message: job?.message, progress, status: job?.status ?? "queued", mode: job?.mode });
  const pct = step.pct;
  const verb = ACTION_VERB[job?.action ?? action ?? "run"];
  const what = job ? `${job.ticker}${job.mode === "synthetic" ? " (synthetic demo data)" : ""}` : "";
  const labels = stepLabels(job?.mode);
  const current = !job ? "Starting" : step.phase === "waiting" ? "Waiting to start" : step.label;
  const detail = job && step.phase !== "waiting" ? step.detail : null;
  return (
    <section id={PROGRESS_PANEL_ID} className="progress-panel" aria-labelledby="progress-title" tabIndex={-1}>
      <div className="progress-panel__head">
        <p id="progress-title" className="progress-panel__title">
          <Icon name="clock" size={16} />
          {verb}
          {what ? ` ${what}` : "…"}
        </p>
        <p className="progress-panel__pct" aria-hidden="true">
          {fmtPercentValue(pct, 0)}
        </p>
      </div>
      <div className="progress" role="progressbar" aria-labelledby="progress-title" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} aria-valuetext={`${pct} percent, ${current}`}>
        <span className="progress__fill" style={{ transform: `scaleX(${progress})` }} />
      </div>
      <p className="progress-panel__message">
        <span aria-live="polite">{current}</span>
        {detail ? <span className="progress-panel__detail"> ({detail})</span> : null}
      </p>
      <ol className="progress-steps" aria-label="Steps">
        {labels.map((label, i) => {
          const state = step.phase === "waiting" || !job ? "todo" : i < step.index ? "done" : i === step.index ? "current" : "todo";
          return (
            <li key={label} className={`progress-steps__item progress-steps__item--${state}`} aria-current={state === "current" ? "step" : undefined}>
              <span className="progress-steps__mark" aria-hidden="true">
                {state === "done" ? <Icon name="check" size={12} /> : state === "current" ? <span className="progress-steps__dot" /> : null}
              </span>
              <span className="progress-steps__label">{label}</span>
              <span className="visually-hidden">{state === "done" ? " (done)" : state === "current" ? " (in progress)" : " (to do)"}</span>
            </li>
          );
        })}
      </ol>
      {previousRunId ? <p className="progress-panel__note">The views keep showing the previous analysis until this one finishes.</p> : null}
      {connectionError ? (
        <p className="progress-panel__note">The connection to the server was interrupted. Retrying…</p>
      ) : polling ? (
        <p className="progress-panel__note">Live updates are unavailable, so progress is checked every second.</p>
      ) : null}
    </section>
  );
}

/** Placeholder while a view's code or data loads (reserves roughly the view's first screen). */
export function ViewSkeleton({ label = "Loading the view" }: { label?: string }) {
  return (
    <div className="view-skeleton" role="status">
      <span className="visually-hidden">{label}</span>
      <div className="view-skeleton__blocks" aria-hidden="true">
        <Skeleton height={28} width="40%" />
        <div className="view-skeleton__cards">
          <Skeleton height={132} radius="lg" />
          <Skeleton height={132} radius="lg" />
          <Skeleton height={132} radius="lg" />
        </div>
        <Skeleton height={380} radius="md" />
      </div>
    </div>
  );
}
