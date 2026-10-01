/**
 * Model and protocol details: the model description, the QLIKE and Diebold-Mariano conventions,
 * the walk-forward protocol facts, the hyper-parameter search and the refit schedule.
 */
import type { AnalysisTier, ForecastsView, Table } from "../../api/types";
import { Disclosure, FactList, GlossaryTerm, Markdown, MetricTable, Section } from "../../components";
import { EmptyNote } from "../common/blocks";

/** Plain-text paragraphs (the API joins notes with blank lines). */
function Paragraphs({ text, className }: { text: string; className?: string }) {
  const parts = text
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean);
  return (
    <>
      {parts.map((p, i) => (
        <p key={i} className={className}>
          {p}
        </p>
      ))}
    </>
  );
}

/** Column position (1-based) of `key`, for the CSS that lets long text columns wrap. */
function columnPosition(table: Table, key: string): number {
  return table.columns.findIndex((c) => c.key === key) + 1;
}

export interface DetailsSectionProps {
  id: string;
  model: ForecastsView["model"];
  tuning: ForecastsView["tuning"];
  refits: ForecastsView["refits"];
  synthetic: boolean;
  /** The analysis tier: a short-history analysis never tunes (too few development rows), and says why. */
  tier?: AnalysisTier;
}

export function DetailsSection({ id, model, tuning, refits, synthetic, tier = "full" }: DetailsSectionProps) {
  const paramsCol = tuning ? columnPosition(tuning, "params") : 0;
  return (
    <Section id={id} title="Model settings and test protocol" subtitle="How the forecasts were made and how they are scored.">
      <div className="fc-details">
        <div className="fc-details__prose">
          <h3 className="vw-subhead">{model.label}</h3>
          <Markdown source={model.description_md} className="vw-prose" />
          <h3 className="vw-subhead">
            How the <GlossaryTerm term="QLIKE">forecast error score (QLIKE)</GlossaryTerm> and the{" "}
            <GlossaryTerm term="Diebold-Mariano test">statistical test (Diebold-Mariano)</GlossaryTerm> are applied
          </h3>
          <div className="vw-prose">
            <Paragraphs text={model.qlike_convention} />
            <Paragraphs text={model.dm_note} />
          </div>
        </div>
        <div className="fc-details__facts">
          <h3 className="vw-subhead">
            How the model was retrained over time (<GlossaryTerm term="Walk-forward">walk-forward</GlossaryTerm>)
          </h3>
          <FactList facts={model.protocol} layout="rows" label="Walk-forward protocol" synthetic={synthetic} />
        </div>
      </div>
      <div className="fc-disclosures">
        {tuning ? (
          <Disclosure summary="Model tuning (hyper-parameters, development period only)" count={tuning.rows.length}>
            <MetricTable
              table={tuning}
              className={paramsCol > 0 ? `fc-wrap-col-${paramsCol}` : undefined}
              highlightRow={(row) => row.selected === true}
              maxHeight={440}
              synthetic={synthetic}
              dense
            />
          </Disclosure>
        ) : (
          <EmptyNote>
            {tier === "short"
              ? "No hyper-parameter search was run: a short-history analysis has too few development rows to tune the model honestly, so its default settings were used."
              : "No hyper-parameter search was run for this horizon."}{" "}
            The settings used are listed as “Parameters used” in this section.
          </EmptyNote>
        )}
        <Disclosure summary={refits.title ?? "Refit schedule"}>
          <MetricTable table={refits} maxHeight={480} synthetic={synthetic} dense emptyText="No refits were recorded." />
        </Disclosure>
      </div>
    </Section>
  );
}
