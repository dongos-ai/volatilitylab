/**
 * Where the out-of-sample result comes from: losses per validation fold (with a metric switch)
 * and per calendar year, plus every period in which the ML model did worse than the better
 * baseline ("where it struggled"). Weak periods are listed in words, never only drawn.
 */
import { useMemo, useState } from "react";
import type { ChartRef, ForecastsView, Option } from "../../api/types";
import { Chart, Disclosure, MetricTable, Section, SegmentedControl } from "../../components";
import { CaveatList } from "../common/blocks";
import { sentenceCase } from "../common/text";

const FALLBACK_METRICS: Option[] = [
  { value: "qlike", label: "QLIKE" },
  { value: "mae", label: "MAE" },
  { value: "rmse", label: "RMSE" },
];

export interface FoldSectionProps {
  id: string;
  runId: string;
  folds: ForecastsView["folds"];
  chart: ChartRef;
  synthetic: boolean;
}

export function FoldSection({ id, runId, folds, chart, synthetic }: FoldSectionProps) {
  const metrics = folds.metrics.length > 0 ? folds.metrics : FALLBACK_METRICS;
  const initial = String(chart.params?.metric ?? metrics[0]?.value ?? "qlike");
  const [metric, setMetric] = useState<string>(metrics.some((m) => m.value === initial) ? initial : (metrics[0]?.value ?? "qlike"));
  const label = metrics.find((m) => m.value === metric)?.label ?? metric.toUpperCase();
  // A stable ChartRef per metric (the chart redraws only when its inputs change).
  const shown = useMemo<ChartRef>(() => ({ ...chart, alt: `${chart.alt} Showing ${label}.` }), [chart, label]);
  return (
    <Section
      id={id}
      title="Results by test fold (validation folds)"
      provenance={chart.provenance ?? "out_of_sample"}
      synthetic={synthetic}
      subtitle={sentenceCase(chart.subtitle)}
      actions={
        <SegmentedControl
          label="Error measure"
          value={metric}
          options={metrics.map((m) => ({ value: m.value, label: m.label }))}
          onChange={setMetric}
          size="sm"
        />
      }
    >
      <Chart runId={runId} chart={shown} params={{ metric }} showHeader={false} synthetic={synthetic} />
      <Disclosure summary="Table: results by test fold" count={folds.table.rows.length}>
        <MetricTable table={folds.table} synthetic={synthetic} dense emptyText="No fold results are available." />
      </Disclosure>
    </Section>
  );
}

export interface YearSectionProps {
  id: string;
  runId: string;
  years: ForecastsView["years"];
  chart: ChartRef;
  synthetic: boolean;
}

export function YearSection({ id, runId, years, chart, synthetic }: YearSectionProps) {
  const weak = years.weak_periods;
  return (
    <Section
      id={id}
      title="Where it struggled: results by calendar year"
      provenance={chart.provenance ?? "out_of_sample"}
      synthetic={synthetic}
      subtitle={sentenceCase(chart.subtitle)}
    >
      <div className="vw-block" role="group" aria-labelledby={`${id}-weak-title`}>
        <h3 id={`${id}-weak-title`} className="vw-subhead">
          {weak.length > 0
            ? `Periods where the model’s forecast error score (QLIKE) was worse than the better simple forecast (${weak.length})`
            : "Periods where the model’s forecast error score (QLIKE) was worse than the better simple forecast"}
        </h3>
        {weak.length > 0 ? (
          <CaveatList items={weak} label="Periods where the ML model did worse" />
        ) : (
          <p className="vw-note">
            In no calendar year or test fold was the model’s forecast error score (QLIKE) worse than the better simple forecast of
            that period.
          </p>
        )}
        {years.table.caption ? <p className="vw-note">{years.table.caption}</p> : null}
      </div>
      <Chart runId={runId} chart={chart} showHeader={false} synthetic={synthetic} />
      <Disclosure summary="Table: results by calendar year" count={years.table.rows.length}>
        <MetricTable
          table={years.table}
          synthetic={synthetic}
          dense
          caption="Forecast error score (QLIKE) by calendar year of the forecast date"
          emptyText="No calendar-year results are available."
        />
      </Disclosure>
    </Section>
  );
}
