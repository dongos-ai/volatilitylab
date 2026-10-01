/**
 * Feature importance view: held-out block permutation importance, an audit of the fixed model
 * on the final holdout (never used for tuning). Reading order: what was measured and how, the
 * per-feature and per-group results, what the leading features measure, then every caveat.
 * When importance is not available the reason is stated and the feature documentation remains.
 *
 * Importance is a change in loss, not a gain or a loss for an investor: the API sends its columns
 * unsigned and without a "better" direction, so the tables show plain numbers (a negative mean
 * increase keeps its minus sign).
 *
 * Simple mode: "In short", the per-input and per-group charts and the caveats in short form.
 * Detailed mode adds how importance was measured, every table, what each leading input measures,
 * the full caveats and the documentation of every input.
 *
 * Analysis tier: a short-history analysis shows its tier callout in "In short", and its tier
 * caveat (the first of the API's caveats) is kept in the short caveat list of Simple mode too.
 */
import "./importance.css";
import type { ImportanceView as ImportancePayload, Table } from "../../api/types";
import { useView } from "../../api/hooks";
import { Callout, Chart, Detail, Disclosure, FactList, Markdown, MetricTable, ProvenanceMark, Section, SimpleOnly } from "../../components";
import { fmtInt } from "../../lib/format";
import { presetLabel } from "../../lib/presets";
import { ViewSkeleton } from "../../shell/StateViews";
import type { ViewProps } from "../../shell/viewTypes";
import { CaveatList, EmptyNote } from "../common/blocks";
import { JumpList, type JumpItem } from "../common/nav";
import { sentenceCase } from "../common/text";
import { ViewError, ViewTierCallout } from "../common/tier";
import { splitTierCaveats } from "../common/tierText";
import { LeadingFeatures } from "./Leading";
import { ImportanceSummary, SHORT_CAVEATS } from "./Summary";

const IDS = {
  summary: "imp-summary",
  how: "imp-how",
  features: "imp-features",
  groups: "imp-groups",
  leading: "imp-leading",
  caveats: "imp-caveats",
  docs: "imp-docs",
} as const;

/** Space-separated CSS classes that let the named text columns wrap (and set formulas in Fira Code). */
function columnClasses(table: Table, wrap: string[], mono: string[] = []): string {
  const classes: string[] = [];
  table.columns.forEach((c, i) => {
    if (wrap.includes(c.key)) classes.push(`imp-wrap-col-${i + 1}`);
    if (mono.includes(c.key)) classes.push(`imp-mono-col-${i + 1}`);
  });
  return classes.join(" ");
}

function FeatureDocs({ docs, defaultOpen = false }: { docs: Table; defaultOpen?: boolean }) {
  const used = docs.rows.filter((r) => r.used === true).length;
  return (
    <Section
      id={IDS.docs}
      title="Documentation of every input (features)"
      subtitle={`Every input with its group, lookback and formula; ${fmtInt(used)} of ${fmtInt(docs.rows.length)} were used in this run.`}
    >
      <Disclosure summary={docs.title ?? "Documentation of every feature"} count={docs.rows.length} defaultOpen={defaultOpen}>
        <MetricTable
          table={docs}
          className={columnClasses(docs, ["formula", "description"], ["formula"])}
          maxHeight={560}
          dense
          sortable
          emptyText="No features are documented."
        />
      </Disclosure>
    </Section>
  );
}

function Caveats({ caveats, errorBarNote }: { caveats: string[]; errorBarNote: string }) {
  const items = caveats.length > 0 ? caveats : [errorBarNote];
  // The analysis-tier caveat (short-history run) is part of the short form too, in the API's words.
  const tierCaveats = splitTierCaveats(caveats).tier;
  return (
    <Section id={IDS.caveats} title="Caveats: how to read these results" provenance="warning" subtitle="Read every result on this page with these limits in mind.">
      <SimpleOnly>
        <ul className="vw-short-list" aria-label="Feature importance caveats, short form">
          {tierCaveats.map((c, i) => (
            <li key={`tier-${i}`}>
              <ProvenanceMark kind="warning" glyphOnly />
              <span>
                <Markdown source={c} inline />
              </span>
            </li>
          ))}
          {SHORT_CAVEATS.map((c, i) => (
            <li key={i}>
              <ProvenanceMark kind="warning" glyphOnly />
              <span>{c}</span>
            </li>
          ))}
        </ul>
      </SimpleOnly>
      <Detail label={`Every caveat in full (${fmtInt(items.length)})`}>
        <CaveatList items={items} label="Feature importance caveats" />
      </Detail>
    </Section>
  );
}

function Unavailable({ data, synthetic }: { data: ImportancePayload; synthetic: boolean }) {
  return (
    <>
      <JumpList
        items={[
          { id: IDS.features, label: "Input importance" },
          { id: IDS.docs, label: "Input documentation" },
        ]}
      />
      <Section
        id={IDS.features}
        title="Which inputs the model relies on"
        provenance="out_of_sample"
        synthetic={synthetic}
        subtitle="Measured by shuffling inputs on the final test period (held-out block permutation importance)."
      >
        <Callout kind="info" title="Input importance is not available for this run">
          {data.reason ?? "The server gave no reason."}
        </Callout>
        {data.caveats.length > 0 ? <CaveatList items={data.caveats} label="Feature importance caveats" /> : null}
        <p className="vw-note">{data.audit_note}</p>
      </Section>
      <FeatureDocs docs={data.feature_docs} defaultOpen />
    </>
  );
}

const JUMPS: JumpItem[] = [
  { id: IDS.summary, label: "In short" },
  { id: IDS.features, label: "By input" },
  { id: IDS.groups, label: "By group" },
  { id: IDS.leading, label: "Leading inputs" },
  { id: IDS.caveats, label: "Caveats" },
  { id: IDS.docs, label: "Input documentation" },
];

function Available({ data, runId, synthetic }: { data: ImportancePayload; runId: string; synthetic: boolean }) {
  const featuresChart = data.charts.features;
  const groupsChart = data.charts.groups;
  const features = data.features;
  const groups = data.groups;
  return (
    <>
      <JumpList items={JUMPS} />
      <Section
        id={IDS.features}
        title="By input: which inputs the model relies on"
        provenance="out_of_sample"
        synthetic={synthetic}
        subtitle={`Each input shuffled on its own on the final test period (${sentenceCase(featuresChart?.subtitle ?? "held-out block permutation importance").toLowerCase()}), forecasts for the ${presetLabel(data.horizon).toLowerCase()}.`}
      >
        <Detail label="How importance was measured" id={IDS.how}>
          <h3 className="vw-subhead">How importance was measured</h3>
          <FactList facts={data.facts} layout="grid" minColumn={220} label="How importance was measured" synthetic={synthetic} />
          <Callout kind="info" title="An audit, not a tuning input">
            {data.audit_note}
          </Callout>
        </Detail>
        {featuresChart ? (
          <Chart runId={runId} chart={featuresChart} showHeader={false} synthetic={synthetic} note={data.error_bar_note} />
        ) : (
          <p className="vw-note">{data.error_bar_note}</p>
        )}
        <Detail>
          {features ? (
            <MetricTable
              table={features}
              caption={`All ${fmtInt(features.rows.length)} inputs: rise in the final-test forecast error score (QLIKE) when each one is shuffled in blocks`}
              synthetic={synthetic}
              maxHeight={440}
              sortable
              dense
            />
          ) : (
            <EmptyNote>No per-input importance table was returned for this run.</EmptyNote>
          )}
        </Detail>
      </Section>

      <Section
        id={IDS.groups}
        title="By group: related inputs shuffled together"
        provenance="out_of_sample"
        synthetic={synthetic}
        subtitle={sentenceCase(groupsChart?.subtitle) || undefined}
      >
        {groupsChart ? <Chart runId={runId} chart={groupsChart} showHeader={false} synthetic={synthetic} /> : null}
        <Detail>
          {groups ? (
            <MetricTable
              table={groups}
              caption="Input groups: rise in the final-test forecast error score (QLIKE) when all members of a group are shuffled together"
              className={columnClasses(groups, ["features"])}
              synthetic={synthetic}
              sortable
              dense
            />
          ) : (
            <EmptyNote>No group importance table was returned for this run.</EmptyNote>
          )}
        </Detail>
      </Section>

      <Detail label="What each leading input measures">
        <Section
          id={IDS.leading}
          title="What the leading inputs measure"
          provenance="out_of_sample"
          synthetic={synthetic}
          subtitle="Inputs whose shuffling raised the final-test forecast error score (QLIKE), in rank order, with the measured effect."
        >
          {data.leading.length === 0 ? (
            <EmptyNote>
              No input raised the final-test forecast error score (QLIKE) when shuffled, so none is described as one the model relies on.
            </EmptyNote>
          ) : (
            <LeadingFeatures leading={data.leading} features={data.features} />
          )}
        </Section>
      </Detail>

      <Caveats caveats={data.caveats} errorBarNote={data.error_bar_note} />
      <Detail>
        <FeatureDocs docs={data.feature_docs} />
      </Detail>
    </>
  );
}

export default function ImportanceView({ runId, header }: ViewProps) {
  const view = useView(runId, "importance");
  if (view.status === "error") {
    return (
      <div className="view imp-view">
        <ViewError
          error={view.error}
          header={header}
          title="The feature importance audit could not be loaded"
          what="Input importance (feature importance)"
          onRetry={view.reload}
        />
      </div>
    );
  }
  if (!view.data) {
    return (
      <div className="view imp-view">
        <ViewSkeleton label="Loading the feature importance audit" />
      </div>
    );
  }
  const data = view.data;
  return (
    <div className="view imp-view">
      <ImportanceSummary
        id={IDS.summary}
        data={data}
        synthetic={header.is_synthetic}
        callout={<ViewTierCallout header={header} id="imp-tier" />}
      />
      {data.available ? (
        <Available data={data} runId={runId} synthetic={header.is_synthetic} />
      ) : (
        <Unavailable data={data} synthetic={header.is_synthetic} />
      )}
    </div>
  );
}
