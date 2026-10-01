/**
 * Prediction-interval reliability: why realised coverage can differ from the nominal level,
 * holdout and development coverage side by side, warnings, rolling coverage (segment switch)
 * and coverage by fold.
 */
import { useMemo, useState } from "react";
import type { ChartRef, Fact, ForecastsView, Option } from "../../api/types";
import { Callout, Chart, Disclosure, FactList, Markdown, MetricTable, ProvenanceMark, Section, SegmentedControl } from "../../components";
import { EmptyNote } from "../common/blocks";
import { sentenceCase } from "../common/text";

const FALLBACK_SEGMENTS: Option[] = [
  { value: "holdout", label: "Holdout" },
  { value: "dev", label: "Development" },
];

/** The "Segment" fact names the column; the other facts are listed under it. */
function splitSegment(facts: Fact[], fallback: string): { name: string; facts: Fact[] } {
  const seg = facts.find((f) => f.label === "Segment");
  return { name: seg?.value ?? fallback, facts: facts.filter((f) => f !== seg) };
}

export interface IntervalSectionProps {
  id: string;
  runId: string;
  intervals: ForecastsView["intervals"];
  chart: ChartRef;
  synthetic: boolean;
}

export function IntervalSection({ id, runId, intervals, chart, synthetic }: IntervalSectionProps) {
  const segments = intervals.segments.length > 0 ? intervals.segments : FALLBACK_SEGMENTS;
  const initial = String(chart.params?.segment ?? segments[0]?.value ?? "holdout");
  const [segment, setSegment] = useState<string>(segments.some((s) => s.value === initial) ? initial : (segments[0]?.value ?? "holdout"));
  const segmentLabel = segments.find((s) => s.value === segment)?.label ?? segment;
  const holdout = splitSegment(intervals.holdout, "Holdout");
  const development = splitSegment(intervals.development, "Development");
  const shown = useMemo<ChartRef>(
    () => ({ ...chart, alt: `${chart.alt} Showing the ${segmentLabel.toLowerCase()} segment.` }),
    [chart, segmentLabel],
  );
  return (
    <Section
      id={id}
      title="How reliable the range was (prediction-interval coverage)"
      provenance={chart.provenance ?? "out_of_sample"}
      synthetic={synthetic}
      subtitle={sentenceCase(chart.subtitle)}
    >
      <Callout kind="info">{intervals.explanation}</Callout>
      <div className="fc-pair">
        {[holdout, development].map((seg, i) => (
          <div key={`${seg.name}-${i}`} className="fc-pair__col" role="group" aria-labelledby={`${id}-seg-${i}-title`}>
            <h3 id={`${id}-seg-${i}-title`} className="vw-subhead">
              {seg.name} <ProvenanceMark kind="out_of_sample" synthetic={synthetic} glyphOnly />
            </h3>
            <FactList facts={seg.facts} layout="rows" label={`${seg.name} interval coverage`} synthetic={synthetic} />
          </div>
        ))}
      </div>
      {intervals.warnings.length > 0 ? (
        <Callout kind="warning" title={intervals.warnings.length === 1 ? "Warning about the range" : `Warnings about the range (${intervals.warnings.length})`}>
          <ul className="fc-list">
            {intervals.warnings.map((w, i) => (
              <li key={i}>
                <Markdown source={w} inline />
              </li>
            ))}
          </ul>
        </Callout>
      ) : (
        <EmptyNote>No warnings about the range were raised for the final test or the development period.</EmptyNote>
      )}
      <div className="fc-chartbar">
        <h3 className="vw-subhead">Share inside the range over time (rolling coverage)</h3>
        <SegmentedControl
          label="Rolling coverage segment"
          hideLabel
          value={segment}
          options={segments.map((s) => ({ value: s.value, label: s.label }))}
          onChange={setSegment}
          size="sm"
        />
      </div>
      <Chart runId={runId} chart={shown} params={{ segment }} showHeader={false} synthetic={synthetic} />
      <Disclosure summary="Table: coverage by test fold" count={intervals.by_fold.rows.length}>
        <MetricTable table={intervals.by_fold} synthetic={synthetic} dense emptyText="No fold-level coverage is available." />
      </Disclosure>
    </Section>
  );
}
