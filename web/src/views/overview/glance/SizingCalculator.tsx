/**
 * Sizing calculator: what the backtest's volatility-targeting rule implies for an account size,
 * target volatility and maximum weight the reader chooses, for the model-forecast rule and the
 * historical-volatility rule side by side. A mechanical rule output, not a recommendation: the
 * arithmetic is in sizing.ts (pure, tested) and every input volatility comes from the API.
 *
 * Analysis tiers: a basic analysis has no tested model forecast, so only the historical-volatility
 * rule is shown, and there is no backtest to report (the server's sentence says so).
 *
 * Currency: the account size and every amount are in the listing's major currency
 * (sizing.ts accountUnit). A price quoted in pence (GBp) or another minor unit is converted to
 * the major currency for the share count, and the conversion is stated under the inputs. Synthetic
 * runs use simulated price units.
 *
 * Simple mode keeps the block short: the arithmetic notes move into "How the rule works", and on
 * narrow screens the inputs and the rule panels sit in "Try the sizing calculator" (closed). The
 * framing line, the backtest result (negative results included), the currency conversion and the
 * caveat always stay visible. Detailed mode keeps the full layout.
 */
import { useEffect, useId, useMemo, useState, type ChangeEvent, type CSSProperties, type ReactNode } from "react";
import type { AnalysisTier, GlanceSizing } from "../../../api/types";
import { Disclosure, Icon, NoWrapDates, ProvenanceMark, useViewMode } from "../../../components";
import { fmtInt } from "../../../lib/format";
import { useMediaQuery } from "../../../lib/useMediaQuery";
import { COPY, SAME_RISK_NOTE, SIZING_FORMULA, SIZING_ROWS, fmtAccount, fmtPrice, fmtShares, fmtVolYear, fmtWeight } from "./glanceModel";
import {
  accountUnit,
  calculate,
  convertedClose,
  defaultInputs,
  isDefaultSetting,
  pctInputValue,
  visibleRules,
  type AccountUnit,
  type CalculatorField,
  type CalculatorInputs,
  type ParsedInputs,
  type RuleResult,
} from "./sizing";

export interface SizingCalculatorProps {
  sizing: GlanceSizing;
  synthetic: boolean;
  /** Horizon (sessions) of the forecast the rule divides by: the backtest's 20-session forecast. */
  ruleHorizon: number | null;
  /** Horizon of the glance being shown (a note appears when it differs from ruleHorizon). */
  glanceHorizon: number;
  /** Resets the inputs when the run changes. */
  runId: string;
  /** Listing currency of the prices (GlanceView.currency, the provider's code); null on synthetic runs. */
  currency?: string | null;
  /** Analysis tier: a basic analysis shows the historical-volatility rule only. */
  tier?: AnalysisTier;
}

interface FieldSpec {
  key: CalculatorField;
  label: string;
  /** Unit words after the input (visible) and in the accessible name. */
  unit: string;
  srUnit: string;
  prefix?: string | null;
  hint: (sizing: GlanceSizing, parsed: ParsedInputs) => string;
}

function fieldSpecs(unit: AccountUnit): FieldSpec[] {
  return [
    {
      key: "account",
      label: "Account size",
      // Short visible unit next to the input; the full words are in the label and the hint.
      unit: unit.currency === null ? "units" : unit.suffix,
      srUnit: `in ${unit.words}`,
      prefix: unit.prefix,
      hint: (_s, p) => `${p.account !== null ? `Reads as ${fmtAccount(p.account, unit.currency)}${unit.currency ? "" : ` ${unit.suffix}`}. ` : ""}${COPY.accountNote}`,
    },
    {
      key: "targetVolPct",
      label: "Target volatility",
      unit: "% a year",
      srUnit: "in % a year",
      hint: (s) => `This run's backtest used ${pctInputValue(s.target_vol)} % a year.`,
    },
    {
      key: "maxWeightPct",
      label: "Maximum weight",
      unit: "% of account",
      srUnit: "in % of the account",
      hint: () => "Up to 100 %: no borrowing, no leverage.",
    },
  ];
}

function Field({
  id,
  spec,
  value,
  error,
  hint,
  onChange,
}: {
  id: string;
  spec: FieldSpec;
  value: string;
  error: string | undefined;
  hint: string;
  onChange: (key: CalculatorField, value: string) => void;
}) {
  const hintId = `${id}-hint`;
  const errorId = `${id}-error`;
  const prefixStyle = spec.prefix ? ({ "--prefix-ch": String(spec.prefix.length) } as CSSProperties) : undefined;
  return (
    <div className="field glance-calc__field">
      <div className="field__label-row">
        <label className="field__label" htmlFor={id}>
          {spec.label}
          <span className="visually-hidden"> {spec.srUnit}</span>
        </label>
      </div>
      <div className={["glance-calc__input", spec.prefix ? "glance-calc__input--prefix" : ""].filter(Boolean).join(" ")} style={prefixStyle}>
        {spec.prefix ? (
          <span className="glance-calc__prefix" aria-hidden="true">
            {spec.prefix}
          </span>
        ) : null}
        <input
          id={id}
          className="input input--num"
          type="text"
          inputMode="decimal"
          autoComplete="off"
          spellCheck={false}
          value={value}
          aria-invalid={error ? true : undefined}
          aria-describedby={error ? `${errorId} ${hintId}` : hintId}
          onChange={(e: ChangeEvent<HTMLInputElement>) => onChange(spec.key, e.target.value)}
        />
        {spec.unit ? (
          <span className="glance-calc__unit" aria-hidden="true">
            {spec.unit}
          </span>
        ) : null}
      </div>
      {error ? (
        <p id={errorId} className="field__error">
          <Icon name="error" size={14} />
          <span>{error}</span>
        </p>
      ) : null}
      <p id={hintId} className="field__hint">
        {hint}
      </p>
    </div>
  );
}

function missingText(rule: RuleResult): string {
  return rule.missing === "vol" ? "No volatility available" : "Check the inputs above";
}

/** An amount in the account unit ("£50,000", or "50,000 simulated price units"). */
function amount(x: number | null, unit: AccountUnit): string {
  const text = fmtAccount(x, unit.currency);
  return x !== null && unit.currency === null ? `${text} ${unit.suffix}` : text;
}

function announce(rules: { name: string; rule: RuleResult }[], unit: AccountUnit): string {
  return rules
    .map(({ name, rule: r }) =>
      r.weight === null ? `${name}: no result (${missingText(r).toLowerCase()}).` : `${name}: ${fmtWeight(r.weight)} of the account, ${amount(r.notional, unit)}.`,
    )
    .join(" ");
}

function Row({ label, sub, value, valueSub, strong = false }: { label: string; sub?: ReactNode; value: ReactNode; valueSub?: ReactNode; strong?: boolean }) {
  return (
    <div className={strong ? "glance-rule__row glance-rule__row--strong" : "glance-rule__row"}>
      <dt>
        <span>{label}</span>
        {sub ? <span className="glance-rule__sub">{sub}</span> : null}
      </dt>
      <dd>
        <span className="glance-rule__value">{value}</span>
        {valueSub ? <span className="glance-rule__sub">{valueSub}</span> : null}
      </dd>
    </div>
  );
}

interface RulePanelProps {
  title: string;
  rule: RuleResult;
  vol: number | null;
  volSub: string;
  sharesLabel: string;
  closeText: string | null;
  unit: AccountUnit;
}

/** One rule's outputs as label / value rows (stacked on phones, side by side when there is room). */
function RulePanel({ title, rule, vol, volSub, sharesLabel, closeText, unit }: RulePanelProps) {
  const id = useId();
  const money = (x: number | null): string => fmtAccount(x, unit.currency);
  return (
    <div className="glance-rule" role="group" aria-labelledby={id}>
      <h4 id={id} className="glance-rule__title">
        {title}
      </h4>
      <dl className="glance-rule__list">
        <Row label={SIZING_ROWS.vol} sub={volSub} value={fmtVolYear(vol)} />
        <Row
          label={SIZING_ROWS.weight}
          value={fmtWeight(rule.weight)}
          valueSub={rule.weight === null ? missingText(rule) : rule.capped ? "Capped at the maximum weight" : undefined}
          strong
        />
        <Row label={SIZING_ROWS.notional} value={money(rule.notional)} valueSub={unit.currency === null && rule.notional !== null ? unit.suffix : undefined} strong />
        <Row label={sharesLabel} sub={closeText ?? undefined} value={fmtShares(rule.shares)} />
        <Row
          label={SIZING_ROWS.daily}
          sub={SIZING_ROWS.dailySub}
          value={rule.dailyMove !== null ? `±${money(rule.dailyMove)}` : money(null)}
          valueSub={unit.currency === null && rule.dailyMove !== null ? unit.suffix : undefined}
          strong
        />
      </dl>
    </div>
  );
}

/** Below this viewport width, Simple mode puts the inputs and rule panels in a closed disclosure. */
const NARROW_QUERY = "(max-width: 639.98px)";

export function SizingCalculator({ sizing, synthetic, ruleHorizon, glanceHorizon, runId, currency = null, tier = "full" }: SizingCalculatorProps) {
  const headingId = useId();
  const fieldBase = useId();
  const fieldId = (key: CalculatorField): string => `${fieldBase}-${key}`;
  const { simple } = useViewMode();
  const narrow = useMediaQuery(NARROW_QUERY);
  const collapse = simple && narrow;
  const unit = useMemo(() => accountUnit(currency, synthetic), [currency, synthetic]);
  const fields = useMemo(() => fieldSpecs(unit), [unit]);
  const rules = visibleRules(tier);
  const showMl = rules.includes("ml");
  const noModel = !showMl;
  const [state, setState] = useState<{ runId: string; inputs: CalculatorInputs }>(() => ({ runId, inputs: defaultInputs(sizing) }));
  const [resetNote, setResetNote] = useState("");
  // A different run starts from its own settings (the inputs are kept while the horizon switches).
  const inputs = state.runId === runId ? state.inputs : defaultInputs(sizing);
  const setField = (key: CalculatorField, value: string): void => {
    setResetNote("");
    setState({ runId, inputs: { ...inputs, [key]: value } });
  };
  // The reset button disappears once the inputs match the run again: keep focus in the form.
  const reset = (): void => {
    setState({ runId, inputs: { ...defaultInputs(sizing), account: inputs.account } });
    setResetNote("Reset to this run's settings.");
    setTimeout(() => document.getElementById(fieldId("targetVolPct"))?.focus(), 0);
  };

  const result = useMemo(() => calculate(inputs, sizing, unit.priceDivisor), [inputs, sizing, unit.priceDivisor]);
  const { parsed, ml, hist } = result;
  const atRunSettings = isDefaultSetting(parsed, sizing);
  const shown = [...(showMl ? [{ name: COPY.mlRule, rule: ml }] : []), { name: COPY.histRule, rule: hist }];

  // Screen readers hear the new results once typing pauses (not on every keystroke).
  const liveText = announce(shown, unit);
  const [spoken, setSpoken] = useState(liveText);
  useEffect(() => {
    const timer = setTimeout(() => setSpoken(liveText), 700);
    return () => clearTimeout(timer);
  }, [liveText]);

  const mlVolSub = ruleHorizon !== null ? `Model forecast, next ${fmtInt(ruleHorizon)} trading days` : "Model forecast";
  const histVolSub = "Last 20 trading days (historical)";
  const sharesLabel = synthetic ? SIZING_ROWS.sharesSynthetic : SIZING_ROWS.shares;
  const converted = convertedClose(sizing.last_close, unit);
  const closeText =
    sizing.last_close !== null
      ? `${fmtPrice(sizing.last_close, currency, synthetic)}${synthetic ? " simulated units" : ""}${converted ? ` (${converted})` : ""}`
      : null;

  // The arithmetic in words: under the outputs in Detailed mode, in "How the rule works" in Simple mode.
  const notes: ReactNode[] = [SIZING_FORMULA];
  if (showMl && ml.dailyMove !== null && hist.dailyMove !== null && !ml.capped && !hist.capped) notes.push(SAME_RISK_NOTE);
  if (showMl && ruleHorizon !== null && ruleHorizon !== glanceHorizon) {
    notes.push(
      `The rule uses the ${fmtInt(ruleHorizon)}-trading-day forecast, the one the backtest used, so its volatility differs from the ${fmtInt(glanceHorizon)}-trading-day outlook above.`,
    );
  }
  const syntheticNote = "Synthetic demo data: amounts are in simulated price units and share counts use a simulated price; for illustration only.";

  const body = (
    <div className="glance-calc__body">
      <form className="glance-calc__inputs" noValidate onSubmit={(e) => e.preventDefault()} aria-label="Calculator inputs">
        {fields.map((spec) => (
          <Field
            key={spec.key}
            id={fieldId(spec.key)}
            spec={spec}
            value={inputs[spec.key]}
            error={parsed.errors[spec.key]}
            hint={spec.hint(sizing, parsed)}
            onChange={setField}
          />
        ))}
        {!atRunSettings ? (
          <button type="button" className="btn btn--quiet btn--sm glance-calc__reset" onClick={reset}>
            <Icon name="refresh" size={14} />
            <span>{COPY.sizingReset}</span>
          </button>
        ) : null}
      </form>

      <div className="glance-calc__out">
        <div className={["glance-calc__rules", showMl ? "" : "glance-calc__rules--single"].filter(Boolean).join(" ")}>
          {showMl ? (
            <RulePanel title={COPY.mlRule} rule={ml} vol={sizing.forecast_vol} volSub={mlVolSub} sharesLabel={sharesLabel} closeText={closeText} unit={unit} />
          ) : null}
          <RulePanel title={COPY.histRule} rule={hist} vol={sizing.hist_vol} volSub={histVolSub} sharesLabel={sharesLabel} closeText={closeText} unit={unit} />
        </div>
        {simple
          ? null
          : notes.map((n, i) => (
              <p key={i} className="glance-calc__formula">
                {n}
              </p>
            ))}
        {synthetic && !collapse ? <p className="glance-calc__formula">{syntheticNote}</p> : null}
      </div>
    </div>
  );

  return (
    <section className="glance-calc" aria-labelledby={headingId}>
      {/* Always mounted (outside the disclosure), so results and resets are announced. */}
      <p className="visually-hidden" aria-live="polite">
        {spoken}
      </p>
      <p className="visually-hidden" aria-live="polite">
        {resetNote}
      </p>
      <div className="glance-calc__head">
        <h3 id={headingId} className="glance-calc__title">
          {COPY.sizingTitle}
        </h3>
        <ProvenanceMark kind={noModel ? "observed" : "forecast"} synthetic={synthetic} />
      </div>
      <p className="glance-calc__framing">
        <Icon name="info" size={16} />
        <span>{noModel ? COPY.sizingFramingEstimate : COPY.sizingFraming}</span>
      </p>
      {/* The listing's unit and any conversion, visible in both modes (never a silent conversion). */}
      {unit.note ? (
        <p className="glance-calc__currency">
          <Icon name="info" size={14} />
          <span>{unit.note}</span>
        </p>
      ) : null}

      {collapse ? (
        <Disclosure summary="Try the sizing calculator" className="glance-calc__try">
          {body}
        </Disclosure>
      ) : (
        body
      )}
      {collapse && synthetic ? <p className="glance-calc__formula">{syntheticNote}</p> : null}

      <div className="glance-calc__backtest">
        <h4 className="glance-calc__subhead">
          <span>{noModel ? COPY.sizingNoBacktest : COPY.sizingBacktest}</span>
          {noModel ? null : <ProvenanceMark kind="simulated" label="Simulated (backtest)" />}
        </h4>
        <p>
          <NoWrapDates text={sizing.backtest_sentence} />
        </p>
      </div>

      <p className="glance-calc__caveat">
        <ProvenanceMark kind="warning" glyphOnly />
        <span>{sizing.caveat}</span>
      </p>

      <Disclosure summary={COPY.sizingHow} variant="inline" className="glance-calc__how">
        <p className="vw-note">{sizing.sentence}</p>
        {!atRunSettings ? <p className="vw-note">That sentence uses this run's settings; the numbers above use yours.</p> : null}
        {simple ? notes.map((n, i) => <p key={i} className="vw-note">{n}</p>) : null}
      </Disclosure>
    </section>
  );
}
