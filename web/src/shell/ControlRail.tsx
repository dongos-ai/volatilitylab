/**
 * The research setup. At the top, the quick block (ticker, forecast period, Analyse; see
 * QuickStart.tsx). Every other control of the former sidebar sits under "More settings", grouped,
 * with help, client-side range checks and the server's 422 messages next to the fields: data
 * source, benchmark, dates, model, backtest target and costs, Advanced settings, and the Refresh
 * data / Retrain models actions with their captions. Nothing runs until an action button is
 * pressed. The Display section below only changes charts.
 */
import { useEffect, useMemo } from "react";
import type { FormInputs, Meta, RunAction } from "../api/types";
import { Icon } from "../components/Icon";
import { Markdown } from "../lib/markdown";
import { SegmentedControl, Switch } from "../components/SegmentedControl";
import { HelpTip } from "../components/GlossaryTerm";
import { fmtPercentValue } from "../lib/format";
import { FIELD_LABELS, INTEGER_FIELDS, limitFor, mapServerErrors, type FieldName } from "../lib/validation";
import { useAppState, type SubmitOutcome } from "../state/AppState";
import { ADVANCED_FIELDS, QUICK_FIELDS, useResearchActions, useResearchForm } from "../state/ResearchForm";
import { useMotionPreference } from "../motion/useReducedMotion";
import { DateField, NumberField, RadioList, RangeField, SelectField } from "./fields";
import { QuickFields } from "./QuickStart";

const ACTION_HELP: Record<Exclude<RunAction, "run">, string> = {
  refresh: "Download the prices again (bypassing the local cache), then run.",
  retrain: "Recompute every model, reusing cached data.",
};

const fieldId = (field: FieldName): string => `rf-${field.replace(/_/g, "-")}`;

/** One short, distinct hint per data source (the full explanation is the field's help tooltip). */
const MODE_HINTS: Record<string, string> = {
  market: "Daily end-of-day bars from Yahoo Finance.",
  synthetic: "Simulated prices for offline demos; every view says so.",
};

const pct0 = (v: number): string => fmtPercentValue(v, 0);

export interface ControlRailProps {
  /** Called after a submission settles (the phone sheet closes on success). */
  onSubmitted?: (outcome: SubmitOutcome | "blocked") => void;
  /** id of the "Research setup" heading. */
  headingId?: string;
  /** Hide the rail's own heading (the bottom sheet shows its own title). */
  hideHeading?: boolean;
}

export function ControlRail({ onSubmitted, headingId = "research-setup-title", hideHeading = false }: ControlRailProps) {
  const app = useAppState();
  const form = useResearchForm();
  const actions = useResearchActions();
  const meta = app.meta.data;
  const values = form.values;
  const busy = actions.busy;
  const { focusRequest, claimFocus, setMoreOpen, setAdvancedOpen } = form;

  const serverByField = useMemo(() => mapServerErrors(app.serverErrors), [app.serverErrors]);

  const errorFor = (field: FieldName): string | null => {
    const client = form.showErrors ? (actions.formErrors[field] ?? null) : null;
    const server = serverByField[field]?.join(" ") ?? null;
    return client ?? server;
  };

  // Open "More settings" (and "Advanced") when one of their fields has a server error.
  useEffect(() => {
    const fields = Object.keys(serverByField) as FieldName[];
    if (fields.some((f) => !QUICK_FIELDS.has(f))) setMoreOpen(true);
    if (fields.some((f) => ADVANCED_FIELDS.has(f))) setAdvancedOpen(true);
  }, [serverByField, setMoreOpen, setAdvancedOpen]);

  // "Go to this field" requests (from an error summary): open its disclosure, then focus it after
  // the commit (a timer, not rAF, which pauses in hidden tabs; also after a sheet's own focus).
  useEffect(() => {
    if (!focusRequest || focusRequest.target.kind !== "field") return;
    if (!claimFocus(focusRequest.n)) return;
    const field = focusRequest.target.field;
    if (!QUICK_FIELDS.has(field)) setMoreOpen(true);
    if (ADVANCED_FIELDS.has(field)) setAdvancedOpen(true);
    const timer = setTimeout(() => {
      if (field === "horizon") {
        document.querySelector<HTMLInputElement>('input[name="rf-horizon"]:checked, input[name="rf-horizon"]')?.focus();
        return;
      }
      const el = document.getElementById(fieldId(field));
      const target = el?.matches("fieldset") ? el.querySelector<HTMLInputElement>("input:checked, input") : el;
      target?.focus();
    }, 0);
    return () => clearTimeout(timer);
  }, [focusRequest, claimFocus, setMoreOpen, setAdvancedOpen]);

  if (!meta || !values) {
    return (
      <div className="rail-form rail-form--loading">
        {hideHeading ? null : (
          <h2 id={headingId} className="rail__title">
            Research setup
          </h2>
        )}
        <p className="muted">{app.meta.error ? "The research form needs the server. See the message on the right." : "Loading the research form…"}</p>
      </div>
    );
  }

  const help = (field: FieldName): string | null => meta.field_help[field] ?? null;
  const set = <K extends FieldName>(field: K) => (value: FormInputs[K]) => form.setField(field, value);
  const numberField = (field: FieldName, label: string, unit?: string) => (
    <NumberField
      id={fieldId(field)}
      label={label}
      value={values[field] as number}
      limit={limitFor(field, meta.limits)}
      onChange={(v) => form.setField(field, v as never)}
      onUnparsable={(msg) => form.setUnparsable(field, msg)}
      help={help(field)}
      error={errorFor(field)}
      integer={INTEGER_FIELDS.has(field)}
      unit={unit}
    />
  );

  const onAction = async (action: RunAction): Promise<void> => {
    const outcome = await actions.run(action, { scope: "rail" });
    onSubmitted?.(outcome);
  };

  const modeOptions = meta.options.modes.map((m) => ({ value: m.value, label: m.label, help: MODE_HINTS[m.value] ?? m.help ?? null }));
  const models = meta.options.models;
  const currentModel = models.find((m) => m.value === values.model);
  const tvLimit = limitFor("target_vol_pct", meta.limits) ?? { min: 5, max: 30, step: 1 };
  const bandLimit = limitFor("rebalance_band_pct", meta.limits) ?? { min: 0, max: 20, step: 1 };
  const holdoutLimit = limitFor("holdout_fraction", meta.limits) ?? { min: 0.15, max: 0.5, step: 0.05 };
  const statesLimit = limitFor("n_states", meta.limits) ?? { min: 2, max: 8, step: 1 };
  const refitChoices = meta.options.refit_choices.length ? meta.options.refit_choices : [5, 10, 21, 42, 63];
  const moreErrors = form.showErrors
    ? (Object.keys(actions.clientErrors) as FieldName[]).filter((f) => !QUICK_FIELDS.has(f)).length
    : 0;

  return (
    <form
      className="rail-form"
      aria-labelledby={hideHeading ? undefined : headingId}
      aria-label={hideHeading ? "Research setup" : undefined}
      noValidate
      onSubmit={(e) => e.preventDefault()}
    >
      {hideHeading ? null : (
        <div className="rail__head">
          <h2 id={headingId} className="rail__title">
            Research setup
          </h2>
          <p className="rail__lead">Pick a ticker and a period, then press Analyse.</p>
        </div>
      )}

      <QuickFields variant="rail" onSubmitted={onSubmitted} />
      <p className="rail-caption rail-caption--quick">Changing a setting never runs anything; only the buttons do.</p>

      <details
        className="disclosure disclosure--panel rail-more"
        open={form.moreOpen}
        onToggle={(e) => setMoreOpen((e.currentTarget as HTMLDetailsElement).open)}
      >
        <summary className="disclosure__summary">
          <Icon name="chevron-right" className="disclosure__chevron" />
          <span className="disclosure__label">More settings</span>
          {moreErrors > 0 ? (
            <span className="disclosure__count rail-more__errors">
              {moreErrors}
              <span className="visually-hidden"> {moreErrors === 1 ? "setting needs" : "settings need"} fixing</span>
            </span>
          ) : null}
        </summary>
        <div className="disclosure__body rail-more__body">
          <p className="rail-more__lead">Data source, dates, benchmark, model, backtest target and costs, and advanced options.</p>

          <fieldset className="rail-group">
            <legend className="rail-group__title">Data</legend>
            <RadioList
              id={fieldId("mode")}
              label={FIELD_LABELS.mode}
              value={values.mode}
              options={modeOptions}
              onChange={set("mode")}
              help={help("mode")}
              error={errorFor("mode")}
            />
            <SelectField
              id={fieldId("benchmark")}
              label={FIELD_LABELS.benchmark}
              value={values.benchmark ?? ""}
              options={meta.options.benchmarks.map((b) => ({ value: b.value, label: b.label }))}
              onChange={(v) => form.setField("benchmark", v === "" ? null : v)}
              help={help("benchmark")}
              error={errorFor("benchmark")}
            />
            <div className="field-pair">
              <DateField
                id={fieldId("start")}
                label={FIELD_LABELS.start}
                value={values.start}
                min={meta.min_start_date}
                max={meta.today}
                onChange={set("start")}
                help={help("start")}
                error={errorFor("start")}
              />
              <DateField
                id={fieldId("end")}
                label={FIELD_LABELS.end}
                value={values.end}
                min={meta.min_start_date}
                max={meta.today}
                onChange={set("end")}
                help={help("end")}
                error={errorFor("end")}
              />
            </div>
          </fieldset>

          <fieldset className="rail-group">
            <legend className="rail-group__title">Forecast model</legend>
            <SelectField
              id={fieldId("model")}
              label={FIELD_LABELS.model}
              value={values.model}
              options={models.map((m) => ({ value: m.value, label: m.label }))}
              onChange={(v) => form.setField("model", v as FormInputs["model"])}
              help={help("model")}
              error={errorFor("model")}
            />
            {currentModel?.description_md ? (
              <details className="disclosure disclosure--inline model-about">
                <summary className="disclosure__summary">
                  <Icon name="chevron-right" className="disclosure__chevron" />
                  <span className="disclosure__label">How this model works</span>
                </summary>
                <div className="disclosure__body">
                  <Markdown source={currentModel.description_md} className="small-prose" />
                </div>
              </details>
            ) : null}
          </fieldset>

          <fieldset className="rail-group">
            <legend className="rail-group__title">Backtest assumptions</legend>
            <RangeField
              id={fieldId("target_vol_pct")}
              label={FIELD_LABELS.target_vol_pct}
              value={values.target_vol_pct}
              limit={tvLimit}
              onChange={set("target_vol_pct")}
              format={pct0}
              help={help("target_vol_pct")}
              error={errorFor("target_vol_pct")}
            />
            <div className="field-pair">
              {numberField("commission_bps", "Commission (bps, illustrative)", "bps")}
              {numberField("slippage_bps", "Slippage (bps, illustrative)", "bps")}
            </div>
            <p className="rail-note">Transaction costs are illustrative assumptions, not measured costs.</p>
          </fieldset>

          <details
            className="disclosure disclosure--panel rail-advanced"
            open={form.advancedOpen}
            onToggle={(e) => setAdvancedOpen((e.currentTarget as HTMLDetailsElement).open)}
          >
            <summary className="disclosure__summary">
              <Icon name="chevron-right" className="disclosure__chevron" />
              <span className="disclosure__label">Advanced settings</span>
            </summary>
            <div className="disclosure__body rail-advanced__body">
              <RangeField
                id={fieldId("rebalance_band_pct")}
                label={FIELD_LABELS.rebalance_band_pct}
                value={values.rebalance_band_pct}
                limit={bandLimit}
                onChange={set("rebalance_band_pct")}
                format={pct0}
                help={help("rebalance_band_pct")}
                error={errorFor("rebalance_band_pct")}
              />
              {numberField("cash_rate_pct", "Cash rate (% per year)", "%")}
              <div className="field-pair">
                {numberField("min_train_size", "Minimum training size (trading days)")}
                {numberField("calibration_size", "Calibration size (trading days)")}
              </div>
              <SelectField
                id={fieldId("refit_every")}
                label="Refit frequency (trading days)"
                value={String(values.refit_every)}
                options={refitChoices.map((n) => ({ value: String(n), label: `Every ${n} trading days` }))}
                onChange={(v) => form.setField("refit_every", Number(v))}
                help={help("refit_every")}
                error={errorFor("refit_every")}
              />
              <RangeField
                id={fieldId("holdout_fraction")}
                label={FIELD_LABELS.holdout_fraction}
                value={values.holdout_fraction}
                limit={holdoutLimit}
                onChange={(v) => form.setField("holdout_fraction", Number(v.toFixed(4)))}
                format={(v) => v.toFixed(2)}
                help={help("holdout_fraction")}
                error={errorFor("holdout_fraction")}
              />
              <RangeField
                id={fieldId("n_states")}
                label={FIELD_LABELS.n_states}
                value={values.n_states}
                limit={statesLimit}
                onChange={set("n_states")}
                format={(v) => String(v)}
                help={help("n_states")}
                error={errorFor("n_states")}
              />
              <Switch
                id={fieldId("tune")}
                label="Tune hyper-parameters on the development period"
                checked={values.tune}
                onChange={set("tune")}
                labelAddon={<HelpTip text={help("tune")} label="Hyper-parameter tuning" />}
              />
              <RadioList
                id={fieldId("point_model_training")}
                label={FIELD_LABELS.point_model_training}
                value={values.point_model_training}
                options={meta.options.point_model.map((p) => ({
                  value: p.value as FormInputs["point_model_training"],
                  label: p.label,
                  help: p.help ?? null,
                }))}
                onChange={set("point_model_training")}
                help={help("point_model_training")}
                error={errorFor("point_model_training")}
              />
              {numberField("synthetic_seed", "Synthetic data seed")}
            </div>
          </details>

          <div className="rail-actions" aria-describedby={busy ? "rf-busy" : undefined}>
            <p className="rail-actions__title">Other actions</p>
            <div className="rail-actions__pair">
              <div>
                <button type="button" className="btn btn--secondary btn--block" disabled={busy} onClick={() => void onAction("refresh")} aria-describedby="rail-help-refresh">
                  <Icon name="refresh" />
                  Refresh data
                </button>
                <p id="rail-help-refresh" className="rail-actions__help">
                  {ACTION_HELP.refresh}
                </p>
              </div>
              <div>
                <button type="button" className="btn btn--secondary btn--block" disabled={busy} onClick={() => void onAction("retrain")} aria-describedby="rail-help-retrain">
                  <Icon name="retrain" />
                  Retrain models
                </button>
                <p id="rail-help-retrain" className="rail-actions__help">
                  {ACTION_HELP.retrain}
                </p>
              </div>
            </div>
            {busy ? <p className="rail-actions__help">The buttons unlock when the running analysis finishes.</p> : null}
            <p className="rail-caption">Nothing recomputes until you press Analyse, Refresh data or Retrain models.</p>
            {form.dirty ? (
              <button type="button" className="link-button rail-reset" onClick={() => form.replace(meta.defaults)}>
                Reset the form to the default settings
              </button>
            ) : null}
          </div>
        </div>
      </details>
    </form>
  );
}

/** Display-only settings (window, log scale, baselines, retrospective fit). */
export function DisplayPanel({ meta, headingId = "display-settings-title" }: { meta: Meta | undefined; headingId?: string }) {
  const { display, setDisplay } = useAppState();
  const windows = meta?.options.windows?.length ? meta.options.windows : (["All", "5y", "2y", "1y"] as const);
  return (
    <section className="display-panel" aria-labelledby={headingId}>
      <h2 id={headingId} className="rail__title rail__title--sm">
        Display
      </h2>
      <SegmentedControl
        label="Chart period"
        labelAddon={
          <HelpTip
            text="Trims price, forecast and regime charts to the most recent years. Backtest charts always show the full simulated period, and tables are never trimmed."
            label="Chart period"
          />
        }
        value={display.window}
        options={windows.map((w) => ({ value: w, label: w }))}
        onChange={(w) => setDisplay({ window: w })}
        size="sm"
        name="display-window"
      />
      <Switch
        label="Log price scale"
        checked={display.log}
        onChange={(log) => setDisplay({ log })}
        labelAddon={<HelpTip text="Applies to the observed price chart and the simulated equity chart." label="Log price scale" />}
      />
      <Switch
        label="Show the simple comparison forecasts (baselines)"
        checked={display.baselines}
        onChange={(baselines) => setDisplay({ baselines })}
        labelAddon={<HelpTip text="The historical-volatility and EWMA baseline forecasts, drawn on the forecast charts." label="Show baselines" />}
      />
      <Switch
        label="Show the hindsight regime fit (retrospective)"
        checked={display.retrospective}
        onChange={(retrospective) => setDisplay({ retrospective })}
        labelAddon={
          <HelpTip
            text="Adds a full-sample (in-sample, look-ahead) regime chart, labelled Retrospective. The default charts use causal out-of-sample assignments."
            label="Show the hindsight regime fit (retrospective)"
          />
        }
      />
      <MotionSwitch />
      <p className="rail-caption">Display settings only change how results are shown; they never rerun the research.</p>
    </section>
  );
}

/** "Reduce motion": follows the system setting; can force reduced motion in this browser. */
function MotionSwitch() {
  const { preference, system, set } = useMotionPreference();
  return (
    <div className="motion-switch">
      <Switch
        label="Reduce motion"
        checked={system || preference === "reduce"}
        disabled={system}
        onChange={(on) => set(on ? "reduce" : "system")}
        labelAddon={
          <HelpTip
            text="Stops entrance animations, view transitions, card tilt and 3D camera movement. It follows your system's reduced-motion setting; turn it on here to reduce motion in this browser even when the system does not ask for it."
            label="Reduce motion"
          />
        }
      />
      {system ? <p className="rail-caption">Your system asks for reduced motion, so animation is already off.</p> : null}
    </div>
  );
}
