/**
 * "In short" for the Forecasts view, and the Simple-mode stand-in for the full evaluation.
 *
 * The forecast sentence quotes the latest forecast panel; the evidence line is the run's glance
 * for the same horizon (GlanceEvidence: grade + plain sentence, computed and tested in
 * src/reporting/glance.py, negative results and the development/holdout flip included). If the
 * glance cannot be loaded, the holdout's own summary sentence is shown instead, so the result of
 * the main test is always stated.
 */
import type { ReactNode } from "react";
import type { ForecastsView, GlanceView } from "../../api/types";
import type { Resource } from "../../api/cache";
import { NoWrapDates, ProvenanceMark, ShowEvidenceButton, Skeleton } from "../../components";
import { fmtDate, fmtFractionPct, fmtVol } from "../../lib/format";
import { presetLabel } from "../../lib/presets";
import { EvidenceBadge, Lead, ViewSummary } from "../common/Summary";
import { countWords, weakPeriodSentence } from "../common/summaryText";
import { worseNote } from "./holdoutNotes";

export interface ForecastSummaryProps {
  id: string;
  data: ForecastsView;
  glance: Resource<GlanceView>;
  ticker: string;
  synthetic: boolean;
  /** The analysis-tier callout (common/tier.tsx ViewTierCallout); nothing for a full analysis. */
  callout?: ReactNode;
}

function EvidenceLine({ data, glance }: { data: ForecastsView; glance: Resource<GlanceView> }) {
  const g = glance.data;
  if (g && g.horizon === data.horizon) {
    return (
      <Lead label="Does it beat simple forecasts?">
        <EvidenceBadge grade={g.evidence.grade} label={g.evidence.label} /> <NoWrapDates text={g.evidence.sentence} />
      </Lead>
    );
  }
  if (glance.status === "error" || (g && g.horizon !== data.horizon)) {
    return <Lead label="Final test (holdout):">{data.holdout.summary}</Lead>;
  }
  return <Skeleton lines={2} height={16} label="Loading the plain summary of the evidence" />;
}

export function ForecastSummary({ id, data, glance, ticker, synthetic, callout }: ForecastSummaryProps) {
  const l = data.latest;
  const range = `${fmtFractionPct(l.coverage, 0)} range`;
  return (
    <ViewSummary
      id={id}
      synthetic={synthetic}
      callout={callout}
      points={[
        {
          kind: "forecast",
          content: (
            <Lead label="Latest forecast:">
              {ticker}’s volatility over the {presetLabel(data.horizon).toLowerCase()} is forecast at {fmtVol(l.point)} a year
              ({range} {fmtVol(l.lower)} to {fmtVol(l.upper)}), made at the close of {fmtDate(l.date)}.
            </Lead>
          ),
        },
        {
          content: "Volatility is the typical size of price moves, up or down. The forecast is about size only: it does not predict the direction of the price.",
        },
        { kind: "out_of_sample", content: <EvidenceLine data={data} glance={glance} /> },
      ]}
    />
  );
}

/**
 * What the full evaluation adds (Simple mode), with every negative result it holds stated in one
 * short sentence each: weaker calendar years or folds, a worse development period, and warnings
 * about the reliability of the range.
 */
export function MoreEvaluationSummary({ data, intervalsId }: { data: ForecastsView; intervalsId?: string }) {
  const weak = weakPeriodSentence(data.years.weak_periods);
  const devWorse = worseNote(data.development.verdicts, "development");
  const intervalWarnings = data.intervals.warnings.length;
  const lines: string[] = [];
  if (data.tuning !== null) {
    lines.push("The earlier development period was used to tune the model, so its results are optimistic. Judge the model on the final test (holdout).");
  }
  if (weak) lines.push(weak);
  if (devWorse) lines.push(`${devWorse.title}.`);
  if (intervalWarnings > 0) {
    lines.push(
      `The check of the ${fmtFractionPct(data.latest.coverage, 0)} range raised ${countWords(intervalWarnings, "warning", "warnings")}.`,
    );
  }
  return (
    <>
      <p className="vw-short">
        The full evaluation adds the earlier development period, results by test fold and by calendar year, how often the actual
        volatility landed inside the range, and the model settings.
      </p>
      {lines.length > 0 ? (
        <ul className="vw-short-list" aria-label="Caveats and weaker results in the full evaluation">
          {lines.map((line, i) => (
            <li key={i}>
              <ProvenanceMark kind="warning" glyphOnly />
              <span>{line}</span>
            </li>
          ))}
        </ul>
      ) : null}
      {intervalWarnings > 0 && intervalsId ? <ShowEvidenceButton label="How reliable the range was" targetId={intervalsId} /> : null}
    </>
  );
}
