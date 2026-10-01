/**
 * The latest forecast (a separate fit at the last session, never part of the evaluation) and the
 * definition of what is forecast. Values are the backend's display strings, shown unchanged; the
 * four headline labels read plain words first (plainLabels.ts).
 *
 * Simple mode: the headline figures, any caution and the "use of this forecast" note. Detailed
 * mode adds how the forecast was made and the exact definition of the target.
 */
import type { Fact, ForecastsView } from "../../api/types";
import { Callout, Detail, FactList, GlossaryTerm, KpiGrid, Markdown, Section, type KpiCardProps } from "../../components";
import { fmtDate, fmtInt } from "../../lib/format";
import { plainFactLabel } from "./plainLabels";

const USE_LABEL = "Use of this forecast";

function toKpi(fact: Fact): KpiCardProps {
  return {
    label: plainFactLabel(fact.label),
    value: fact.value,
    sub: fact.sub,
    help: fact.help,
    provenance: fact.provenance,
    tone: fact.tone,
  };
}

/** The target formula, one expression per line, in Fira Code (plain Unicode text from the API). */
function Formula({ formula }: { formula: string }) {
  const parts = formula.split(/,\s{2,}/).map((p) => p.trim()).filter(Boolean);
  return (
    <div className="fc-formula" role="group" aria-label="Target formula">
      {parts.map((part, i) => (
        <code key={i} className="fc-formula__line">
          {part}
          {i < parts.length - 1 ? "," : ""}
        </code>
      ))}
    </div>
  );
}

export function TargetDefinition({ target, horizon }: { target: ForecastsView["target"]; horizon: number }) {
  return (
    <div className="fc-target" role="group" aria-labelledby="fc-target-title">
      <h3 id="fc-target-title" className="vw-subhead">
        What is forecast
      </h3>
      <p className="fc-target__lead">
        How much the price will move over the next {fmtInt(horizon)} trading days, up or down: the{" "}
        <GlossaryTerm term="Realised volatility">realised volatility</GlossaryTerm>, stated as % a year (
        <GlossaryTerm term="Annualisation">annualised</GlossaryTerm>).
      </p>
      <Formula formula={target.formula} />
      <Markdown source={target.definition_md} className="fc-target__text" />
      <p className="fc-target__units">{target.units_note}</p>
    </div>
  );
}

export interface LatestSectionProps {
  id: string;
  latest: ForecastsView["latest"];
  target: ForecastsView["target"];
  runId: string;
  synthetic: boolean;
}

export function LatestSection({ id, latest, target, runId, synthetic }: LatestSectionProps) {
  // The first four facts are the headline figures (point, interval, holdout coverage, baselines);
  // the rest describe how the forecast was made. "Use of this forecast" is shown as a note.
  const useFact = latest.facts.find((f) => f.label === USE_LABEL) ?? null;
  const rest = latest.facts.filter((f) => f !== useFact);
  const headline = rest.slice(0, 4);
  const details = rest.slice(4);
  return (
    <Section
      id={id}
      title={`Latest forecast: next ${fmtInt(latest.horizon)} trading days`}
      provenance="forecast"
      synthetic={synthetic}
      subtitle={<>Made at the close of {fmtDate(latest.date)}. A forecast, not an observation.</>}
    >
      <KpiGrid items={headline.map(toKpi)} entranceKey={`forecasts:${runId}`} minCardWidth={200} synthetic={synthetic} />
      {latest.warnings.length > 0 ? (
        <div className="vw-stack">
          {latest.warnings.map((w, i) => (
            <Callout key={i} kind="warning" title="Caution about this forecast">
              <Markdown source={w} inline />
            </Callout>
          ))}
        </div>
      ) : null}
      {useFact ? (
        <Callout kind="info" title={useFact.value}>
          {useFact.sub ?? null}
        </Callout>
      ) : null}
      <Detail label="How this forecast was made" id={`${id}-how`}>
        <div className="fc-latest">
          <div className="fc-latest__facts">
            <h3 className="vw-subhead">How this forecast was made</h3>
            <FactList facts={details} layout="rows" label="How the latest forecast was made" synthetic={synthetic} />
          </div>
          <TargetDefinition target={target} horizon={latest.horizon} />
        </div>
      </Detail>
    </Section>
  );
}
