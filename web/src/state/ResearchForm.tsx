/**
 * Draft values of the research form, lifted out of the ControlRail so the desktop rail and the
 * phone bottom sheet share one draft. Editing never runs anything: only the three action buttons
 * send the draft to POST /api/runs.
 *
 * Initial values: the active run's inputs when a run is shown (so the form describes what is on
 * screen), otherwise Meta.defaults. Once the user edits a field the draft is theirs.
 *
 * The context also holds what the quick blocks (empty-state quick start, top of the rail) and the
 * full form share: whether "More settings" and "Advanced settings" are open, focus requests after
 * a blocked or rejected run, and the server's verdict on a custom ticker. `useResearchActions()`
 * validates the draft and submits it; both the quick blocks and the full form use it.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { FormInputs, RunAction } from "../api/types";
import { validateForm, type FieldErrors, type FieldName } from "../lib/validation";
import { useAppState, type SubmitOutcome } from "./AppState";

/** Fields of the "Advanced settings" disclosure (inside "More settings"). */
export const ADVANCED_FIELDS: ReadonlySet<FieldName> = new Set<FieldName>([
  "rebalance_band_pct",
  "cash_rate_pct",
  "min_train_size",
  "calibration_size",
  "refit_every",
  "holdout_fraction",
  "n_states",
  "tune",
  "point_model_training",
  "synthetic_seed",
]);

/** Fields of the quick block (always visible); every other field lives under "More settings". */
export const QUICK_FIELDS: ReadonlySet<FieldName> = new Set<FieldName>(["ticker", "horizon"]);

/** Where a focus request should land: an error summary ("rail" or "quick" block) or a field of the full form. */
export type FocusTarget = { kind: "summary"; scope: "rail" | "quick" } | { kind: "field"; field: FieldName };

export interface FocusRequest {
  target: FocusTarget;
  /** Increments on every request, so the same target can be focused twice. */
  n: number;
}

export interface ResearchFormValue {
  values: FormInputs | null;
  setField: <K extends FieldName>(field: K, value: FormInputs[K]) => void;
  /** Replace the whole draft (e.g. "Reset to defaults"). */
  replace: (values: FormInputs) => void;
  dirty: boolean;
  /** Fields whose text cannot be parsed (e.g. "1.2.3" in a number box), with a message. */
  unparsable: Partial<Record<FieldName, string>>;
  setUnparsable: (field: FieldName, message: string | null) => void;
  /** Client-side errors are shown after the first attempt to run. */
  showErrors: boolean;
  setShowErrors: (show: boolean) => void;
  /** "More settings" (every control except ticker and forecast period) is open. */
  moreOpen: boolean;
  setMoreOpen: (open: boolean) => void;
  /** "Advanced settings" (inside More settings) is open. */
  advancedOpen: boolean;
  setAdvancedOpen: (open: boolean) => void;
  /** The server's verdict on a custom ticker symbol (null when fine or unknown). */
  tickerError: string | null;
  setTickerError: (error: string | null) => void;
  focusRequest: FocusRequest | null;
  requestFocus: (target: FocusTarget) => void;
  /**
   * Claim request `n` (true once per request): a request is handled by the first mounted
   * component that claims it, and never again (e.g. when the phone sheet reopens later).
   */
  claimFocus: (n: number) => boolean;
}

const ResearchFormContext = createContext<ResearchFormValue | null>(null);

export function useResearchForm(): ResearchFormValue {
  const value = useContext(ResearchFormContext);
  if (value === null) throw new Error("useResearchForm must be used inside <ResearchFormProvider>");
  return value;
}

export function ResearchFormProvider({ children }: { children: ReactNode }) {
  const { meta, header } = useAppState();
  // Seeded at once when meta (and the active run) are already loaded; otherwise by the effect below.
  const [values, setValues] = useState<FormInputs | null>(() => {
    const run = header.data;
    if (run) return { ...run.inputs };
    return meta.data ? { ...meta.data.defaults } : null;
  });
  const [dirty, setDirty] = useState(false);
  const [unparsable, setUnparsableState] = useState<Partial<Record<FieldName, string>>>({});
  const [showErrors, setShowErrors] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [tickerError, setTickerError] = useState<string | null>(null);
  const [focusRequest, setFocusRequest] = useState<FocusRequest | null>(null);
  const seededFromRun = useRef<string | null>(header.data?.run_id ?? null);

  // Seed from Meta.defaults, then from the active run's inputs while the user has not edited.
  useEffect(() => {
    if (dirty) return;
    const run = header.data;
    if (run && seededFromRun.current !== run.run_id) {
      seededFromRun.current = run.run_id;
      setValues({ ...run.inputs });
      return;
    }
    if (values === null && meta.data) setValues({ ...meta.data.defaults });
  }, [meta.data, header.data, dirty, values]);

  const setField = useCallback(<K extends FieldName>(field: K, value: FormInputs[K]) => {
    setDirty(true);
    setValues((prev) => (prev ? { ...prev, [field]: value } : prev));
  }, []);

  const replace = useCallback((next: FormInputs) => {
    setDirty(true);
    setUnparsableState({});
    setValues({ ...next });
  }, []);

  const setUnparsable = useCallback((field: FieldName, message: string | null) => {
    setUnparsableState((prev) => {
      if (message === null) {
        if (!(field in prev)) return prev;
        const next = { ...prev };
        delete next[field];
        return next;
      }
      return prev[field] === message ? prev : { ...prev, [field]: message };
    });
  }, []);

  const requestFocus = useCallback((target: FocusTarget) => {
    setFocusRequest((prev) => ({ target, n: (prev?.n ?? 0) + 1 }));
  }, []);
  const handledFocus = useRef(0);
  const claimFocus = useCallback((n: number) => {
    if (n <= handledFocus.current) return false;
    handledFocus.current = n;
    return true;
  }, []);

  const value = useMemo<ResearchFormValue>(
    () => ({
      values,
      setField,
      replace,
      dirty,
      unparsable,
      setUnparsable,
      showErrors,
      setShowErrors,
      moreOpen,
      setMoreOpen,
      advancedOpen,
      setAdvancedOpen,
      tickerError,
      setTickerError,
      focusRequest,
      requestFocus,
      claimFocus,
    }),
    [values, setField, replace, dirty, unparsable, setUnparsable, showErrors, moreOpen, advancedOpen, tickerError, focusRequest, requestFocus, claimFocus],
  );
  return <ResearchFormContext.Provider value={value}>{children}</ResearchFormContext.Provider>;
}

// ---------------------------------------------------------------------------------------
// Validation + submission shared by the quick blocks and the full form
// ---------------------------------------------------------------------------------------
export interface ResearchActions {
  values: FormInputs | null;
  /** A run is computing or a request is being sent: every action button is disabled. */
  busy: boolean;
  /** Range/date/required checks plus unparsable number boxes (field errors of the full form). */
  formErrors: FieldErrors;
  /** Everything that blocks a run, including the server's verdict on a custom ticker. */
  clientErrors: FieldErrors;
  /**
   * Validate the draft (with `overrides` applied, e.g. `{ mode: "synthetic" }` for the demo) and
   * submit it. When something blocks the run, errors are shown, the disclosure holding the field
   * opens and the error summary of `scope` gets focus; nothing is sent. Returns the submit outcome,
   * or "blocked".
   */
  run: (action: RunAction, options?: { overrides?: Partial<FormInputs>; scope?: "rail" | "quick" }) => Promise<SubmitOutcome | "blocked">;
}

export function useResearchActions(): ResearchActions {
  const app = useAppState();
  const form = useResearchForm();
  const meta = app.meta.data;
  const values = form.values;
  const busy = app.running || app.submitting;
  const { unparsable, tickerError, setShowErrors, setMoreOpen, setAdvancedOpen, requestFocus, setField } = form;
  const submit = app.submit;

  const validate = useCallback(
    (v: FormInputs): FieldErrors => {
      if (!meta) return {};
      return {
        ...validateForm(v, {
          limits: meta.limits,
          minStartDate: meta.min_start_date,
          today: meta.today,
          refitChoices: meta.options.refit_choices,
        }),
        ...unparsable,
      };
    },
    [meta, unparsable],
  );

  const formErrors = useMemo(() => (values ? validate(values) : {}), [values, validate]);
  const clientErrors = useMemo(
    () => (tickerError && !formErrors.ticker ? { ...formErrors, ticker: tickerError } : formErrors),
    [formErrors, tickerError],
  );

  const run = useCallback<ResearchActions["run"]>(
    async (action, options = {}) => {
      if (!values) return "blocked";
      const scope = options.scope ?? "rail";
      const overrides = options.overrides ?? {};
      const next: FormInputs = { ...values, ...overrides };
      for (const [field, value] of Object.entries(overrides) as [FieldName, never][]) {
        if (values[field] !== value) setField(field, value);
      }
      const base = validate(next);
      // A custom-ticker verdict only applies to the ticker it was made for.
      const errors: FieldErrors = tickerError && !base.ticker && next.ticker === values.ticker ? { ...base, ticker: tickerError } : base;
      const list = Object.keys(errors) as FieldName[];
      if (list.length > 0) {
        setShowErrors(true);
        if (list.some((f) => !QUICK_FIELDS.has(f))) setMoreOpen(true);
        if (list.some((f) => ADVANCED_FIELDS.has(f))) setAdvancedOpen(true);
        requestFocus({ kind: "summary", scope });
        return "blocked";
      }
      setShowErrors(false);
      const inputs: FormInputs = { ...next, benchmark: next.benchmark === "" ? null : next.benchmark };
      const outcome = await submit(inputs, action);
      if (outcome === "invalid") {
        setMoreOpen(true);
        requestFocus({ kind: "summary", scope });
      }
      return outcome;
    },
    [values, validate, tickerError, setField, setShowErrors, setMoreOpen, setAdvancedOpen, requestFocus, submit],
  );

  return { values, busy, formErrors, clientErrors, run };
}
