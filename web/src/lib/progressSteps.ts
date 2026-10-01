/**
 * Plain-language steps for a running analysis (pure; tested in tests/).
 *
 * The pipeline reports technical progress messages ("Building causal features and forward
 * targets", "h=20: walk-forward fit 12/48", ...). The progress panel shows them as seven plain
 * steps with the percentage. The message decides the step; when a message is not recognised the
 * progress fraction does, using the pipeline's stage shares (src/pipeline.py _STAGE_WEIGHTS:
 * data 6 %, features 4 %, forecasts 56 %, regimes 12 %, importance 8 %, backtest 10 %,
 * manifest 4 %).
 */

export type ProgressStepId = "prices" | "features" | "forecasts" | "regimes" | "importance" | "backtest" | "saving";

export interface ProgressStepSpec {
  id: ProgressStepId;
  label: string;
  /** Cumulative progress fraction at which this step ends (fallback when the message is unknown). */
  until: number;
}

export const PROGRESS_STEPS: readonly ProgressStepSpec[] = [
  { id: "prices", label: "Downloading prices", until: 0.06 },
  { id: "features", label: "Building features", until: 0.1 },
  { id: "forecasts", label: "Training forecasts", until: 0.66 },
  { id: "regimes", label: "Finding market regimes", until: 0.78 },
  { id: "importance", label: "Measuring what the model relies on", until: 0.86 },
  { id: "backtest", label: "Simulating the backtest", until: 0.96 },
  { id: "saving", label: "Saving results", until: 1 },
];

/** The first step for synthetic runs: nothing is downloaded. */
export const SYNTHETIC_PRICES_LABEL = "Generating simulated prices";

export type JobStatusLike = "queued" | "running" | "succeeded" | "failed";

export interface ProgressStepInput {
  message: string | null | undefined;
  /** 0..1 */
  progress: number | null | undefined;
  status?: JobStatusLike | null;
  mode?: "market" | "synthetic" | null;
}

export interface ProgressStepState {
  /** Index into PROGRESS_STEPS of the current step. */
  index: number;
  id: ProgressStepId;
  /** Plain label of the current step, e.g. "Training forecasts". */
  label: string;
  /** Optional plain detail, e.g. "20-trading-day forecast: model fit 12 of 48". */
  detail: string | null;
  /** Whole percent, 0..100. */
  pct: number;
  /** "waiting" before the job starts, "done" after it succeeded, "failed" after a failure. */
  phase: "waiting" | "working" | "done" | "failed";
}

const RULES: ReadonlyArray<[RegExp, ProgressStepId]> = [
  [/research complete|run complete|saving|recording the run|writing (the )?experiment manifest|manifest/i, "saving"],
  [/backtest|volatility-targeting/i, "backtest"],
  [/permutation importance|importance/i, "importance"],
  [/regime/i, "regimes"],
  [/walk-forward|tuning fit|\bfit \d+\s*\/\s*\d+|h=\d+:|training|forecast/i, "forecasts"],
  [/features?|forward targets/i, "features"],
  [/loading|download|running research|fresh data|prices|synthetic demo data|market data/i, "prices"],
];

/** The step a pipeline message belongs to, or null when the message is not recognised. */
export function stepForMessage(message: string | null | undefined): ProgressStepId | null {
  const text = (message ?? "").trim();
  if (text === "") return null;
  for (const [re, id] of RULES) if (re.test(text)) return id;
  return null;
}

/** The step a progress fraction falls into (0..1). */
export function stepForFraction(progress: number | null | undefined): number {
  const p = typeof progress === "number" && Number.isFinite(progress) ? Math.min(1, Math.max(0, progress)) : 0;
  const i = PROGRESS_STEPS.findIndex((s) => p < s.until);
  return i === -1 ? PROGRESS_STEPS.length - 1 : i;
}

/** "h=20: walk-forward fit 12/48" -> "20-trading-day forecast: model fit 12 of 48" (null if nothing useful). */
export function progressDetail(message: string | null | undefined): string | null {
  const text = (message ?? "").trim();
  const h = /h=(\d+)\s*:/i.exec(text);
  const fit = /(walk-forward|tuning) fit (\d+)\s*\/\s*(\d+)/i.exec(text);
  const horizon = h ? `${h[1]}-trading-day forecast` : null;
  if (fit) {
    const what = fit[1]?.toLowerCase() === "tuning" ? "tuning, fit" : "model fit";
    return `${horizon ?? "Forecast"}: ${what} ${fit[2]} of ${fit[3]}`;
  }
  if (horizon && /complete/i.test(text)) return `${horizon}: done`;
  return null;
}

export function progressStep({ message, progress, status, mode }: ProgressStepInput): ProgressStepState {
  const frac = typeof progress === "number" && Number.isFinite(progress) ? Math.min(1, Math.max(0, progress)) : 0;
  const fromMessage = stepForMessage(message);
  const index = fromMessage !== null ? PROGRESS_STEPS.findIndex((s) => s.id === fromMessage) : stepForFraction(frac);
  const spec = PROGRESS_STEPS[index] ?? PROGRESS_STEPS[0]!;
  const label = spec.id === "prices" && mode === "synthetic" ? SYNTHETIC_PRICES_LABEL : spec.label;
  const phase: ProgressStepState["phase"] =
    status === "queued" ? "waiting" : status === "succeeded" ? "done" : status === "failed" ? "failed" : "working";
  return {
    index,
    id: spec.id,
    label,
    detail: progressDetail(message),
    pct: Math.round((phase === "done" ? 1 : frac) * 100),
    phase,
  };
}

/** Labels of every step for a checklist (the first one depends on the data source). */
export function stepLabels(mode?: "market" | "synthetic" | null): string[] {
  return PROGRESS_STEPS.map((s) => (s.id === "prices" && mode === "synthetic" ? SYNTHETIC_PRICES_LABEL : s.label));
}
