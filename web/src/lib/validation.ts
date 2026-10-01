/**
 * Client-side checks of the research form (ranges, dates, required fields) and the mapping of
 * server-side 422 messages to fields. The server re-validates everything; these checks only give
 * faster, field-level feedback. Pure functions (no DOM), runnable under `node --test`.
 */
import type { FormInputs, NumericLimit } from "../api/types.ts";

export type FieldName = keyof FormInputs;
export type FieldErrors = Partial<Record<FieldName, string>>;

export const FIELD_LABELS: Readonly<Record<FieldName, string>> = {
  mode: "Data source",
  ticker: "Ticker",
  benchmark: "Benchmark",
  start: "Start date",
  end: "End date",
  horizon: "Forecast period",
  model: "Forecasting model",
  target_vol_pct: "Target volatility (backtest)",
  commission_bps: "Commission",
  slippage_bps: "Slippage",
  rebalance_band_pct: "Rebalance band",
  cash_rate_pct: "Cash rate",
  min_train_size: "Minimum training size",
  calibration_size: "Calibration size",
  refit_every: "Refit frequency",
  holdout_fraction: "Final test share (holdout)",
  n_states: "Number of market regimes (states)",
  tune: "Hyper-parameter tuning",
  point_model_training: "Point-model training design",
  synthetic_seed: "Synthetic data seed",
};

/** Ranges of the old sidebar, used when /api/meta does not provide a limit for a field. */
export const FALLBACK_LIMITS: Readonly<Partial<Record<FieldName, NumericLimit>>> = {
  target_vol_pct: { min: 5, max: 30, step: 1 },
  commission_bps: { min: 0, max: 100, step: 0.5 },
  slippage_bps: { min: 0, max: 100, step: 0.5 },
  rebalance_band_pct: { min: 0, max: 20, step: 1 },
  cash_rate_pct: { min: 0, max: 10, step: 0.25 },
  min_train_size: { min: 252, max: 2520, step: 21 },
  calibration_size: { min: 126, max: 756, step: 21 },
  holdout_fraction: { min: 0.15, max: 0.5, step: 0.05 },
  n_states: { min: 2, max: 8, step: 1 },
  synthetic_seed: { min: 0, max: 1_000_000, step: 1 },
};

export const NUMERIC_FIELDS: readonly FieldName[] = [
  "target_vol_pct",
  "commission_bps",
  "slippage_bps",
  "rebalance_band_pct",
  "cash_rate_pct",
  "min_train_size",
  "calibration_size",
  "holdout_fraction",
  "n_states",
  "synthetic_seed",
];

export const INTEGER_FIELDS: ReadonlySet<FieldName> = new Set<FieldName>([
  "min_train_size",
  "calibration_size",
  "n_states",
  "synthetic_seed",
  "refit_every",
]);

export function limitFor(field: FieldName, limits: Record<string, NumericLimit> | undefined): NumericLimit | null {
  return limits?.[field] ?? FALLBACK_LIMITS[field] ?? null;
}

const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;

function isValidIsoDate(text: string): boolean {
  if (!ISO_DATE.test(text)) return false;
  const d = new Date(`${text}T00:00:00Z`);
  return !Number.isNaN(d.getTime()) && d.toISOString().slice(0, 10) === text;
}

function plain(x: number): string {
  return Number.isInteger(x) ? String(x) : String(Number(x.toFixed(6)));
}

export interface ValidationContext {
  limits?: Record<string, NumericLimit>;
  minStartDate?: string;
  today?: string;
  refitChoices?: readonly number[];
}

/** Field-level problems of the form values (empty object = nothing to report). */
export function validateForm(values: FormInputs, ctx: ValidationContext = {}): FieldErrors {
  const errors: FieldErrors = {};

  if (values.ticker.trim() === "") errors.ticker = "Type a ticker symbol, for example SPY.";
  else if (/\s/.test(values.ticker.trim())) errors.ticker = "A ticker symbol cannot contain spaces.";

  const startOk = isValidIsoDate(values.start);
  const endOk = isValidIsoDate(values.end);
  if (!startOk) errors.start = "Type a start date as YYYY-MM-DD.";
  if (!endOk) errors.end = "Type an end date as YYYY-MM-DD.";
  if (startOk && ctx.minStartDate && values.start < ctx.minStartDate) {
    errors.start = `The start date cannot be before ${ctx.minStartDate}.`;
  }
  if (endOk && ctx.today && values.end > ctx.today) {
    errors.end = `The end date cannot be after today (${ctx.today}).`;
  }
  if (startOk && endOk && !errors.start && !errors.end && values.start >= values.end) {
    errors.end = "The end date must be after the start date.";
  }

  for (const field of NUMERIC_FIELDS) {
    const value = values[field];
    const limit = limitFor(field, ctx.limits);
    if (typeof value !== "number" || !Number.isFinite(value)) {
      errors[field] = "Type a number.";
      continue;
    }
    if (INTEGER_FIELDS.has(field) && !Number.isInteger(value)) {
      errors[field] = "Type a whole number.";
      continue;
    }
    if (limit && (value < limit.min - 1e-9 || value > limit.max + 1e-9)) {
      errors[field] = `Type a value from ${plain(limit.min)} to ${plain(limit.max)}.`;
    }
  }

  if (ctx.refitChoices && ctx.refitChoices.length > 0 && !ctx.refitChoices.includes(values.refit_every)) {
    errors.refit_every = `Choose one of ${ctx.refitChoices.join(", ")} trading days.`;
  }
  if (values.horizon !== 5 && values.horizon !== 20) errors.horizon = "Choose 5 or 20 trading days.";
  return errors;
}

const SERVER_FIELD_PATTERNS: ReadonlyArray<[RegExp, FieldName]> = [
  [/benchmark/i, "benchmark"],
  [/ticker|symbol/i, "ticker"],
  [/start/i, "start"],
  [/\bend\b|end date/i, "end"],
  [/date range|dates?\b/i, "start"],
  [/horizon/i, "horizon"],
  [/target[ _-]?vol/i, "target_vol_pct"],
  [/commission/i, "commission_bps"],
  [/slippage/i, "slippage_bps"],
  [/rebalance|band/i, "rebalance_band_pct"],
  [/cash/i, "cash_rate_pct"],
  [/min[ _-]?train|minimum training|training size/i, "min_train_size"],
  [/calibration/i, "calibration_size"],
  [/refit/i, "refit_every"],
  [/holdout/i, "holdout_fraction"],
  [/n[ _-]?states|regime states|number of states/i, "n_states"],
  [/seed/i, "synthetic_seed"],
  [/point[ _-]?model/i, "point_model_training"],
  [/tun(e|ing)/i, "tune"],
  [/\bmodel\b/i, "model"],
  [/\bmode\b|data source/i, "mode"],
];

/**
 * Attach server validation messages to the most likely field. Every message is also kept in the
 * error summary, so a wrong guess never hides a message.
 */
export function mapServerErrors(errors: readonly string[]): Partial<Record<FieldName, string[]>> {
  const byField: Partial<Record<FieldName, string[]>> = {};
  for (const text of errors) {
    const hit = SERVER_FIELD_PATTERNS.find(([re]) => re.test(text));
    if (!hit) continue;
    const field = hit[1];
    (byField[field] ??= []).push(text);
  }
  return byField;
}
