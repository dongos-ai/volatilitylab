/**
 * The current regime: the last session's mixture state and its posterior probability (KPI cards),
 * every state's probability as a compact bar list with exact percentages, the probability
 * disclaimer right next to them, and the final fit's dates and method.
 *
 * Simple mode leaves the "How to read" note out: the "In short" block above already states the
 * same caveat (`shortDisclaimer`), and the probability card's sub-line repeats it next to the
 * number. Detailed mode shows the API's full text and the final fit's facts.
 */
import type { RegimesView } from "../../api/types";
import { Callout, Detail, FactList, KpiGrid, ProvenanceMark, Section } from "../../components";
import type { KpiCardProps } from "../../components";
import { fmtDate, toFiniteNumber } from "../../lib/format";
import { lookupTerm } from "../../lib/glossary";
import { regimeCssColor } from "../../tokens";
import { EmptyNote } from "../common/blocks";
import { RegimeGlyph } from "./RegimeGlyph";
import { fmtProbability } from "./regimeFormat";

export interface CurrentStateProps {
  id: string;
  view: RegimesView;
  runId: string;
  glossary: Record<string, string> | undefined;
  synthetic: boolean;
  /** The probability caveat in a few plain sentences (Simple mode). */
  shortDisclaimer: string;
}

/**
 * The probability caveat in full (Detailed mode). In Simple mode the "In short" block states it
 * in short form (`short`), so it is not repeated a third time on the page.
 */
function Disclaimer({ title, full, short }: { title: string; full: string; short: string }) {
  return (
    <Detail>
      <Callout kind="info" title={title}>
        {full || short}
      </Callout>
    </Detail>
  );
}

function colorIndexOf(view: RegimesView, stateId: number): number {
  return view.states.find((s) => s.state_id === stateId)?.color_index ?? stateId - 1;
}

function ProbabilityList({ view }: { view: RegimesView }) {
  const cur = view.current;
  const probs = cur.probabilities ?? [];
  if (probs.length === 0) {
    return <EmptyNote>No state probabilities are available for the last session.</EmptyNote>;
  }
  return (
    <ul className="rg-probs" aria-label={`Membership probability of each state, session of ${fmtDate(cur.date)}`}>
      {probs.map((p) => {
        const isCurrent = p.state_id === cur.state_id;
        const ci = colorIndexOf(view, p.state_id);
        const share = Math.min(1, Math.max(0, toFiniteNumber(p.probability) ?? 0));
        return (
          <li key={p.state_id} className={isCurrent ? "rg-probs__row is-current" : "rg-probs__row"}>
            <span className="rg-probs__head">
              <RegimeGlyph colorIndex={ci} />
              <span className="rg-probs__name">{p.display}</span>
              {isCurrent ? <span className="rg-probs__tag">Current state</span> : null}
              <data className="rg-probs__value" value={String(p.probability)}>
                {fmtProbability(p.probability)}
              </data>
            </span>
            <span className="rg-probs__track" aria-hidden="true">
              <span className="rg-probs__fill" style={{ transform: `scaleX(${share})`, background: regimeCssColor(ci) }} />
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function CurrentState({ id, view, runId, glossary, synthetic, shortDisclaimer }: CurrentStateProps) {
  const cur = view.current;
  const hasState = cur.state_id !== null && cur.state_id !== undefined && Boolean(cur.display);
  const posteriorHelp = lookupTerm(glossary, "Posterior probability")?.[1] ?? null;
  const cards: KpiCardProps[] = hasState
    ? [
        {
          label: "Current state",
          value: cur.display,
          wrapValue: true,
          provenance: "model_probability",
          help:
            "The group the regime model (a Gaussian mixture) placed the last session in. The number is a name, not a ranking. " +
            "It is kept across refits by matching, but a state's meaning can drift.",
          footer: (
            <span className="rg-kpi-marker">
              <RegimeGlyph colorIndex={colorIndexOf(view, cur.state_id)} size={14} />
              Marker of this state in the charts and the 3D view
            </span>
          ),
        },
        {
          label: "Membership probability (posterior)",
          value: fmtProbability(cur.probability),
          sub: "How well the last session fits this state inside the model; not a probability of profit or direction",
          provenance: "model_probability",
          help: posteriorHelp,
        },
      ]
    : [];
  const facts = [
    { label: "Session classified", value: fmtDate(cur.date), sub: "End-of-day close" },
    {
      label: "Latest model fitted on",
      value: cur.fit_train_start || cur.fit_train_end ? `${fmtDate(cur.fit_train_start)} to ${fmtDate(cur.fit_train_end)}` : "n/a",
    },
    { label: "Method", value: cur.method || "n/a" },
  ];

  return (
    <Section
      id={id}
      title="Current state"
      provenance="model_probability"
      synthetic={synthetic}
      subtitle={
        hasState
          ? `Session of ${fmtDate(cur.date)}: the group the model placed the last session in, and how well it fits`
          : "The group the model placed the last session in"
      }
    >
      {hasState ? (
        <div className="rg-current">
          <div className="rg-current__cards">
            <KpiGrid items={cards} entranceKey={runId} minCardWidth={240} synthetic={synthetic} />
          </div>
          <div className="rg-current__probs">
            <h3 className="vw-subhead">
              Membership probability of each state <ProvenanceMark kind="model_probability" synthetic={synthetic} glyphOnly />
            </h3>
            <ProbabilityList view={view} />
            <Disclaimer title="How to read these probabilities" full={view.disclaimer} short={shortDisclaimer} />
          </div>
        </div>
      ) : (
        <>
          <Callout kind="warning" title="No current state">
            The regime model produced no current state for this run, so no state or probability is shown for the last session.
          </Callout>
          <Disclaimer title="How to read regime probabilities" full={view.disclaimer} short={shortDisclaimer} />
        </>
      )}
      <Detail>
        <FactList facts={facts} layout="rows" label="Latest regime fit" className="rg-current__facts" synthetic={synthetic} />
      </Detail>
    </Section>
  );
}
