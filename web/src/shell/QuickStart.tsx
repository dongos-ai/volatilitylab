/**
 * The quick way to start an analysis: ticker + forecast period + "Analyse".
 *
 * - `QuickFields` is the block itself. The research-setup rail shows it at the top (every other
 *   control sits under "More settings"); the empty state shows a big version of it.
 * - `QuickStart` is the empty state: the big block, example tickers, the offline demo, what you
 *   get, and links to more settings and the compare view.
 *
 * Both edit the shared research-form draft (state/ResearchForm.tsx) and submit through
 * useResearchActions(), so validation, server errors and the busy state are identical everywhere.
 */
import { useCallback, useEffect, useRef, type ReactNode } from "react";
import type { FormInputs } from "../api/types";
import { HelpTip } from "../components/GlossaryTerm";
import { Icon } from "../components/Icon";
import { ProvenanceMark } from "../components/ProvenanceMark";
import { SegmentedControl } from "../components/SegmentedControl";
import { Markdown } from "../lib/markdown";
import { EXAMPLE_TICKERS, HORIZON_PRESETS, TRADING_DAYS_NOTE, horizonFromPreset, presetLabel } from "../lib/presets";
import { FIELD_LABELS, mapServerErrors, type FieldName } from "../lib/validation";
import { buildHash } from "../lib/routes";
import { useAppState, type SubmitOutcome } from "../state/AppState";
import { QUICK_FIELDS, useResearchActions, useResearchForm } from "../state/ResearchForm";
import { TickerCombobox } from "./TickerCombobox";

export interface QuickFieldsProps {
  /** "hero": the big empty-state version; "rail": the compact block at the top of the rail. */
  variant: "hero" | "rail";
  /** Called after a submission settles (the phone sheet closes on success). */
  onSubmitted?: (outcome: SubmitOutcome | "blocked") => void;
  /**
   * A field outside the quick block needs attention (hero only): open the full settings there.
   * The rail handles its own fields.
   */
  onOpenSettings?: (field?: FieldName) => void;
  /** Extra actions next to "Analyse" (e.g. the offline demo). */
  secondary?: ReactNode;
  /** Content between the ticker and the forecast period (e.g. example chips). */
  afterTicker?: ReactNode;
}

const RUN_HELP = "Runs the analysis, or shows the stored result at once if these exact settings already ran.";

/** The ticker + forecast period + Analyse block (see the file comment). */
export function QuickFields({ variant, onSubmitted, onOpenSettings, secondary, afterTicker }: QuickFieldsProps) {
  const app = useAppState();
  const form = useResearchForm();
  const actions = useResearchActions();
  const meta = app.meta.data;
  const values = form.values;
  const hero = variant === "hero";
  const prefix = hero ? "qs" : "rf";
  const scope = hero ? "quick" : "rail";
  const summaryRef = useRef<HTMLDivElement>(null);
  const { focusRequest, claimFocus, requestFocus, setTickerError } = form;

  // A blocked or rejected run from this block moves focus to its error summary.
  useEffect(() => {
    if (!focusRequest || focusRequest.target.kind !== "summary" || focusRequest.target.scope !== scope) return;
    if (!claimFocus(focusRequest.n)) return;
    const timer = setTimeout(() => summaryRef.current?.focus(), 0);
    return () => clearTimeout(timer);
  }, [focusRequest, claimFocus, scope]);

  const onTickerValidation = useCallback((error: string | null) => setTickerError(error), [setTickerError]);

  if (!meta || !values) return null;

  const busy = actions.busy;
  const tickerId = `${prefix}-ticker`;
  const horizonName = `${prefix}-horizon`;
  const describeId = `${prefix}-analyse-what`;
  const serverByField = mapServerErrors(app.serverErrors);
  const errorFor = (field: FieldName): string | null => {
    const client = form.showErrors ? (actions.formErrors[field] ?? null) : null;
    return client ?? serverByField[field]?.join(" ") ?? null;
  };
  const summaryErrors = form.showErrors ? (Object.entries(actions.clientErrors) as [FieldName, string][]) : [];
  const serverErrors = app.serverErrors;
  const nProblems = summaryErrors.length + serverErrors.length;

  const focusQuickField = (field: FieldName): void => {
    if (field === "ticker") document.getElementById(tickerId)?.focus();
    else document.querySelector<HTMLInputElement>(`input[name="${horizonName}"]:checked, input[name="${horizonName}"]`)?.focus();
  };

  const onFieldClick = (field: FieldName): void => {
    if (QUICK_FIELDS.has(field)) {
      focusQuickField(field);
      return;
    }
    if (hero) onOpenSettings?.(field);
    else requestFocus({ kind: "field", field });
  };

  const analyse = async (): Promise<void> => {
    const outcome = await actions.run("run", { scope });
    onSubmitted?.(outcome);
  };

  const synthetic = values.mode === "synthetic";
  const what = `${values.ticker.trim() || "No ticker yet"}, ${presetLabel(values.horizon).toLowerCase()}, ${synthetic ? "synthetic demo data" : "market data"}`;

  return (
    <div className={`quick quick--${variant}`}>
      <TickerCombobox
        id={tickerId}
        label={hero ? "Stock or ETF (name or symbol)" : FIELD_LABELS.ticker}
        value={values.ticker}
        onChange={(v) => form.setField("ticker", v)}
        options={meta.options.tickers}
        help={meta.field_help.ticker ?? null}
        error={errorFor("ticker")}
        onValidation={onTickerValidation}
        size={hero ? "lg" : "md"}
        placeholder={hero ? "Search a name or type a symbol, e.g. SPY or VOD.L" : "Search a name or type a symbol"}
        showNote={!hero}
        onSubmit={busy ? undefined : () => void analyse()}
      />
      {afterTicker}
      <SegmentedControl<5 | 20>
        className="quick__preset"
        label={FIELD_LABELS.horizon}
        labelAddon={<HelpTip text={[TRADING_DAYS_NOTE, meta.field_help.horizon].filter(Boolean).join("\n\n")} label={FIELD_LABELS.horizon} />}
        value={values.horizon}
        options={HORIZON_PRESETS.map((p) => ({ value: p.horizon, label: p.label }))}
        onChange={(v) => form.setField("horizon", (horizonFromPreset(v) ?? values.horizon) as FormInputs["horizon"])}
        invalid={Boolean(errorFor("horizon"))}
        name={horizonName}
        size={hero ? "md" : "sm"}
      />
      <p className="quick__source">
        <ProvenanceMark kind={synthetic ? "simulated" : "observed"} label={synthetic ? "Synthetic demo data" : "Market data"} />
        <span>{synthetic ? "Simulated prices that work offline; every view says so." : "End-of-day prices from Yahoo Finance, not live."}</span>
        {hero && synthetic ? (
          <button type="button" className="link-button" onClick={() => form.setField("mode", "market")} disabled={busy}>
            Use market data instead
          </button>
        ) : null}
      </p>

      <div
        ref={summaryRef}
        id={`${prefix}-error-summary`}
        tabIndex={-1}
        className="error-summary"
        role="alert"
        hidden={nProblems === 0 && app.serverHints.length === 0}
        aria-labelledby={`${prefix}-error-summary-title`}
      >
        <p id={`${prefix}-error-summary-title`} className="error-summary__title">
          <Icon name="warning" size={16} />
          {nProblems === 1 ? "Fix this before running" : nProblems > 1 ? "Fix these before running" : "Before running again"}
        </p>
        <ul>
          {summaryErrors.map(([field, message]) => (
            <li key={field}>
              <button type="button" className="link-button" onClick={() => onFieldClick(field)}>
                {FIELD_LABELS[field]}: {message}
              </button>
            </li>
          ))}
          {serverErrors.map((message, i) => (
            <li key={`server-${i}`}>
              <Markdown source={message} inline />
            </li>
          ))}
          {app.serverHints.map((hint, i) => (
            <li key={`hint-${i}`} className="error-summary__hint">
              <Markdown source={hint} inline />
            </li>
          ))}
        </ul>
        {hero && summaryErrors.some(([f]) => !QUICK_FIELDS.has(f)) ? (
          <button type="button" className="btn btn--secondary btn--sm" onClick={() => onOpenSettings?.()}>
            <Icon name="sliders" />
            Open more settings
          </button>
        ) : null}
      </div>

      <div className="quick__actions">
        <button
          type="button"
          className={`btn btn--primary${hero ? " btn--lg" : " btn--block"}`}
          disabled={busy}
          onClick={() => void analyse()}
          aria-describedby={`${describeId}${hero ? "" : ` ${prefix}-analyse-help`}`}
        >
          <Icon name="play" />
          {app.submitting && app.lastAction === "run" ? "Starting…" : "Analyse"}
        </button>
        {secondary}
      </div>
      <p id={describeId} className="quick__what">
        {what}
      </p>
      {hero ? null : (
        <p id={`${prefix}-analyse-help`} className="rail-actions__help">
          {RUN_HELP}
        </p>
      )}
      {busy ? (
        <p id={`${prefix}-busy`} className="rail-actions__busy">
          <Icon name="clock" size={14} />
          <span>
            {app.submitting
              ? "Sending the request…"
              : `An analysis of ${app.job.job?.ticker ?? "the chosen ticker"} is running. The buttons unlock when it finishes.`}
          </span>
        </p>
      ) : null}
    </div>
  );
}

export interface QuickStartProps {
  /** Open the full settings (desktop: the rail's "More settings"; phones: the setup sheet). */
  onOpenSettings: (field?: FieldName) => void;
}

/** The empty state: a quick start instead of instructions. No numbers: nothing ran yet. */
export function QuickStart({ onOpenSettings }: QuickStartProps) {
  const app = useAppState();
  const form = useResearchForm();
  const actions = useResearchActions();
  const values = form.values;
  const meta = app.meta.data;
  if (!meta || !values) return null;
  const busy = actions.busy;
  const current = values.ticker.trim().toUpperCase();

  const tryDemo = async (): Promise<void> => {
    const ticker = values.ticker.trim() !== "" && !form.tickerError ? values.ticker : "SPY";
    await actions.run("run", { overrides: { mode: "synthetic", ticker }, scope: "quick" });
  };

  const chips = (
    <div className="quick__examples" role="group" aria-labelledby="qs-examples-label">
      <span id="qs-examples-label" className="quick__examples-label">
        Examples (not recommendations)
      </span>
      <ul className="chip-list" role="list">
        {EXAMPLE_TICKERS.map((symbol) => (
          <li key={symbol}>
            <button
              type="button"
              className="chip"
              aria-pressed={current === symbol}
              onClick={() => form.setField("ticker", symbol)}
              disabled={busy}
            >
              {symbol}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );

  return (
    <section className="quick-start" aria-labelledby="quick-start-title">
      <div className="quick-start__intro">
        <h2 id="quick-start-title" className="quick-start__title">
          Analyse a stock or ETF
        </h2>
        <p className="quick-start__lead">
          Search any stock or ETF by name or symbol, on any exchange Yahoo Finance covers, and pick a period. You get a forecast
          of how much the price may move (its volatility), what the market has been like lately, and how reliable such
          forecasts have been.
        </p>
      </div>

      <QuickFields
        variant="hero"
        onOpenSettings={onOpenSettings}
        afterTicker={chips}
        secondary={
          <button type="button" className="btn btn--secondary btn--lg" disabled={busy} onClick={() => void tryDemo()}>
            Try the offline demo (synthetic data)
          </button>
        }
      />

      <div className="quick-start__more">
        <button type="button" className="link-button" onClick={() => onOpenSettings()}>
          More settings: data source, dates, model and costs
        </button>
        <a className="quick-start__compare" href={buildHash("compare")}>
          Compare up to 10 tickers side by side
        </a>
      </div>

      <a className="study-entry" href={buildHash("intraday")}>
        <span className="study-entry__meta">Intraday study · 2023–2026</span>
        <strong>Does a fast reversal predict calmer trading?</strong>
        <span>Inspect the hourly forecasts, replay costs and check the public record.</span>
        <span className="study-entry__arrow" aria-hidden="true">→</span>
      </a>

      <a className="study-entry" href={buildHash("industry")}>
        <span className="study-entry__meta">Industry study · 2005–2024</span>
        <strong>Do other industries help forecast volatility?</strong>
        <span>Explore nine models across ten US industries. No download required.</span>
        <span className="study-entry__arrow" aria-hidden="true">→</span>
      </a>

      <div className="quick-start__get">
        <h3 className="quick-start__get-title">What you get</h3>
        <ul className="quick-start__bullets">
          <li>
            <strong>How big a typical move could be</strong> over your period, in % and in the listing’s own currency, with a
            range. It is about the size of moves, not their direction.
          </li>
          <li>
            <strong>Whether the market has been calm or stressed</strong> (the market regime), compared with the stock’s own
            history.
          </li>
          <li>
            <strong>How reliable the forecasts have been</strong> on data the model had not seen, next to simple rules, including
            where the model did worse.
          </li>
        </ul>
        <p className="quick-start__note">
          Newly listed? With less history you get a clearly labelled short-history or basic analysis instead of the full one.
        </p>
        <p className="quick-start__note">
          Research and education only, not investment advice. End-of-day data, never live prices. A first analysis takes from a
          few seconds to a minute or two.
        </p>
      </div>
    </section>
  );
}
