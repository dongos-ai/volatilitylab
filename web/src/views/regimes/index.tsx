/**
 * Market regimes view. Order: "In short" (the current state, what it looked like, what regimes
 * are for, the probability caveat), the 3D state-space hero with its flat twin, the current state
 * and its probabilities (with the disclaimer beside them), the regime-model caveats, the causal
 * regime history (plus the retrospective fit only when the display toggle is on), then the full
 * evidence: state profiles and why each description was chosen, transitions and durations,
 * refit history and the method.
 *
 * Simple mode keeps the summary, the hero, the current state (short disclaimer), every caveat and
 * the history chart; the probabilities over time and the full evidence are in Detailed mode.
 *
 * State ids (S1, S2, ...) are identifiers carried across refits by matching, never a ranking: the
 * view never says which state is "calm"; every description is shown with the training-period
 * characteristics behind it.
 */
import { useMemo } from "react";
import { useGlance, useView } from "../../api/hooks";
import type { ChartRef, DisplaySettings, RegimesView as RegimesPayload } from "../../api/types";
import { Callout, Chart, Detail, Disclosure, GlossaryTerm, Markdown, MetricTable, ProvenanceMark, Section } from "../../components";
import type { ViewProps } from "../../shell/viewTypes";
import { ViewSkeleton } from "../../shell/StateViews";
import { CaveatList, EmptyNote } from "../common/blocks";
import { JumpList, type JumpItem } from "../common/nav";
import { leadAndRest } from "../common/text";
import { ViewError, ViewTierCallout } from "../common/tier";
import { CurrentState } from "./CurrentState";
import { RegimeGlyph } from "./RegimeGlyph";
import { StateSpace } from "./StateSpace";
import { MoreRegimeSummary, RegimeSummary, shortDisclaimer } from "./Summary";
import { flaggedRefits, refitsForDisplay, withoutColumns } from "./regimeFormat";
import "./regimes.css";

const IDS = {
  summary: "rg-summary",
  space: "rg-space",
  current: "rg-current",
  caveats: "rg-caveats",
  history: "rg-history",
  profiles: "rg-profiles",
  transitions: "rg-transitions",
  refits: "rg-refits",
  method: "rg-method",
  more: "rg-more",
} as const;

const JUMPS: JumpItem[] = [
  { id: IDS.summary, label: "In short" },
  { id: IDS.space, label: "Regime map" },
  { id: IDS.current, label: "Current state" },
  { id: IDS.caveats, label: "Caveats" },
  { id: IDS.history, label: "History" },
  { id: IDS.profiles, label: "State profiles" },
  { id: IDS.transitions, label: "Transitions" },
  { id: IDS.refits, label: "Refits" },
  { id: IDS.method, label: "Method" },
];

interface PartProps {
  view: RegimesPayload;
  runId: string;
  synthetic: boolean;
}

function Caveats({ warnings, synthetic }: { warnings: string[]; synthetic: boolean }) {
  return (
    <Section
      id={IDS.caveats}
      title="Caveats for this regime model"
      provenance="warning"
      synthetic={synthetic}
      subtitle="Limits on how the states and their names can be read"
    >
      {warnings.length > 0 ? (
        <CaveatList items={warnings} label="Regime-model caveats" />
      ) : (
        <EmptyNote>No regime-model warnings were raised for this run.</EmptyNote>
      )}
    </Section>
  );
}

function Retrospective({ view, runId, display, synthetic }: PartProps & { display: DisplaySettings }) {
  const ref = view.charts.regime_retrospective;
  // The label is shown in the banner, so the chart header keeps only its title and mark.
  const chart = useMemo<ChartRef | null>(() => (ref ? { ...ref, subtitle: null } : null), [ref]);
  if (!display.retrospective) {
    return view.retrospective_available ? (
      <p className="vw-empty">
        A hindsight fit (retrospective: in-sample, it has seen later data) is also available. Turn on “Show the hindsight regime
        fit (retrospective)” in the display settings to compare it with the chart above.
      </p>
    ) : null;
  }
  if (!view.retrospective_available || !chart) {
    return (
      <Callout kind="info" title="No hindsight fit in this run">
        The hindsight (retrospective) display is on, but this run computed no full-sample fit, so only the day-by-day assignments
        made with earlier data are shown.
      </Callout>
    );
  }
  // The backend label opens with an upper-case stamp ("RETROSPECTIVE (in-sample): ..."): shown in sentence case.
  const { lead, rest } = leadAndRest(view.retrospective_label);
  return (
    <div className="rg-retro">
      <p className="rg-retro__text">
        <ProvenanceMark kind="retrospective" synthetic={synthetic} size="md" glyphOnly className="rg-retro__mark" />
        <span>
          {lead ? <strong>{lead} </strong> : null}
          {rest}
        </span>
      </p>
      {/* The banner above says what the figure's own title lines say (retrospective, in-sample). */}
      <Chart runId={runId} chart={chart} synthetic={synthetic} showFigureCaption={false} />
    </div>
  );
}

function History({ view, runId, display, synthetic }: PartProps & { display: DisplaySettings }) {
  return (
    <Section
      id={IDS.history}
      title="Regime history"
      provenance="out_of_sample"
      synthetic={synthetic}
      subtitle="Each trading day is placed in a state by a model fitted on earlier data only (causal, walk-forward). The chart period follows the display settings."
    >
      {/* The chart header (title, subtitle with the start of the causal assignments) says what the figure's own title lines say. */}
      <Chart runId={runId} chart={view.charts.regime_price} synthetic={synthetic} showFigureCaption={false} />
      <Retrospective view={view} runId={runId} display={display} synthetic={synthetic} />
      <Detail>
        <Chart
          runId={runId}
          chart={view.charts.regime_probability}
          synthetic={synthetic}
          note="How to read these probabilities: see Current state above."
        />
      </Detail>
    </Section>
  );
}

function Profiles({ view, runId, synthetic }: PartProps) {
  const table = useMemo(() => withoutColumns(view.profiles, ["rationale"]), [view.profiles]);
  // The section subtitle says what the profiles are; the chart header keeps its own title only.
  const chart = useMemo<ChartRef>(
    () => ({ ...view.charts.regime_profile, title: "Profile characteristics compared", subtitle: null }),
    [view.charts.regime_profile],
  );
  const hasRationale = view.profiles.columns.some((c) => c.key === "rationale");
  const displayOf = (id: unknown, fallback: string): string => view.states.find((s) => s.state_id === id)?.display ?? fallback;
  return (
    <Section
      id={IDS.profiles}
      title="State profiles"
      provenance="model_probability"
      synthetic={synthetic}
      subtitle="Averages over the training days assigned to each state in the latest fit"
    >
      <p className="vw-note">
        State numbers are identifiers carried across refits, not a ranking: S1 is not necessarily the calmest or the safest state.
        Read each state by its measured characteristics below.
      </p>
      <MetricTable table={table} className="rg-profiles" synthetic={synthetic} emptyText="No state profiles are available." />
      <Chart runId={runId} chart={chart} synthetic={synthetic} />
      <div className="vw-block rg-why">
        <h3 className="vw-subhead">Why each description</h3>
        {hasRationale && view.profiles.rows.length > 0 ? (
          <ul className="rg-why__list">
            {view.profiles.rows.map((row, i) => {
              const ci = typeof row.color_index === "number" ? row.color_index : i;
              return (
                <li key={String(row.state ?? i)} className="rg-why__item">
                  <p className="rg-why__state">
                    <RegimeGlyph colorIndex={ci} />
                    <span>{displayOf(row.state_id, `${String(row.state ?? "")} ${String(row.description ?? "")}`.trim())}</span>
                  </p>
                  <p className="rg-why__text">{String(row.rationale ?? "n/a")}</p>
                </li>
              );
            })}
          </ul>
        ) : (
          <EmptyNote>No explanation of the descriptions is available for this run.</EmptyNote>
        )}
        <Disclosure summary="How descriptions are derived" count={view.label_rules.length} variant="inline">
          {view.label_rules.length > 0 ? (
            <ul className="rg-rules">
              {view.label_rules.map((rule, i) => (
                <li key={i}>{rule}</li>
              ))}
            </ul>
          ) : (
            <EmptyNote>No description rules were reported for this run.</EmptyNote>
          )}
        </Disclosure>
      </div>
    </Section>
  );
}

function Transitions({ view, runId, synthetic }: PartProps) {
  const ref = view.charts.regime_transitions;
  // The section subtitle already says "over consecutive causal assignments".
  const chart = useMemo<ChartRef | null>(() => (ref ? { ...ref, title: "Transition probabilities", subtitle: null } : null), [ref]);
  const transitions = view.transitions ?? null;
  return (
    <Section
      id={IDS.transitions}
      title="How often states switch (transitions and durations)"
      provenance="out_of_sample"
      synthetic={synthetic}
      subtitle="Over consecutive day-by-day assignments made with earlier data only (causal)"
    >
      {transitions && chart ? (
        <>
          <Chart runId={runId} chart={chart} synthetic={synthetic} />
          <MetricTable table={transitions} dense className="rg-matrix" synthetic={synthetic} />
          {view.transition_counts ? (
            <Disclosure summary="Transition counts" variant="inline">
              <MetricTable table={view.transition_counts} dense className="rg-matrix" synthetic={synthetic} />
            </Disclosure>
          ) : null}
        </>
      ) : (
        <Callout kind="info" title="Not enough data for transition statistics">
          {view.transitions_note ??
            "This run has too few consecutive day-by-day state assignments (out-of-sample) to estimate how often the states switch."}
        </Callout>
      )}
      <MetricTable table={view.durations} showTitle synthetic={synthetic} emptyText="No run lengths are available." />
    </Section>
  );
}

function Refits({ view, synthetic }: { view: RegimesPayload; synthetic: boolean }) {
  const table = useMemo(() => refitsForDisplay(view.refits), [view.refits]);
  const n = view.refits.rows.length;
  const flagged = flaggedRefits(view.refits);
  return (
    <Section
      id={IDS.refits}
      title="Refit history: the model re-estimated over time"
      provenance="out_of_sample"
      synthetic={synthetic}
      subtitle={
        n > 0
          ? `${n} fits, ${flagged} flagged for a large move of a matched state. After a flagged refit a state id may not describe comparable conditions.`
          : undefined
      }
    >
      {n > 0 ? (
        <Disclosure summary="Every refit, with relabel warnings" count={n}>
          <MetricTable
            table={table}
            className="rg-refits"
            dense
            maxHeight={480}
            synthetic={synthetic}
            highlightRow={(row) => row.relabel_warning === true}
            caption={
              <>
                {view.refits.caption ?? view.refits.title ?? "Refit history"} Highlighted rows have “Relabel warning: yes”.
              </>
            }
          />
        </Disclosure>
      ) : (
        <EmptyNote>No refits were recorded for this run.</EmptyNote>
      )}
    </Section>
  );
}

export default function RegimesView({ runId, header, meta, display }: ViewProps) {
  const res = useView(runId, "regimes");
  const glance = useGlance(runId);
  if (res.status === "error") {
    return (
      <div className="view view--regimes">
        <ViewError error={res.error} header={header} title="The market regimes could not be loaded" what="Market regimes" onRetry={res.reload} />
      </div>
    );
  }
  if (!res.data) return <ViewSkeleton label="Loading the market regimes" />;
  const view = res.data;
  const synthetic = header.is_synthetic;
  return (
    <div className="view view--regimes">
      <RegimeSummary
        id={IDS.summary}
        view={view}
        glance={glance}
        synthetic={synthetic}
        callout={<ViewTierCallout header={header} id="rg-tier" />}
      />
      <JumpList items={JUMPS} />
      <StateSpace id={IDS.space} runId={runId} view={view} isSynthetic={synthetic} />
      <CurrentState
        id={IDS.current}
        view={view}
        runId={runId}
        glossary={meta.glossary}
        synthetic={synthetic}
        shortDisclaimer={shortDisclaimer(glance.data)}
      />
      <Caveats warnings={view.warnings} synthetic={synthetic} />
      <History view={view} runId={runId} display={display} synthetic={synthetic} />
      <Detail label="State profiles, switches, refits and method" id={IDS.more} summary={<MoreRegimeSummary view={view} />}>
        <Profiles view={view} runId={runId} synthetic={synthetic} />
        <Transitions view={view} runId={runId} synthetic={synthetic} />
        <Refits view={view} synthetic={synthetic} />
        <Section id={IDS.method} title="Method: how the regime model works" subtitle="How the regime model is fitted and how its states are named">
          <Markdown source={view.method_summary} className="vw-prose" />
          <p className="vw-terms">
            Terms used in this view: <GlossaryTerm term="Gaussian mixture model">grouping model (Gaussian mixture)</GlossaryTerm>,{" "}
            <GlossaryTerm term="Posterior probability">membership probability (posterior)</GlossaryTerm> and{" "}
            <GlossaryTerm term="Walk-forward">retraining on past data only (walk-forward)</GlossaryTerm>.
          </p>
        </Section>
      </Detail>
    </div>
  );
}
