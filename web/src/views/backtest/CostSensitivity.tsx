/**
 * Sensitivity to transaction costs: a metric selector (Sharpe ratio, CAGR, total costs), the
 * chart for that metric, the same values as a cost × strategy table, and every value (including
 * final equity) in a disclosure. Money (total costs, final equity) is in the listing currency.
 */
import { useMemo } from "react";
import type { BacktestView, ChartRef } from "../../api/types";
import { Chart, Disclosure, MetricTable, Section, SegmentedControl } from "../../components";
import { EmptyNote } from "../common/blocks";
import { pivotCostTable } from "./backtestData";

export interface CostSensitivityProps {
  id: string;
  runId: string;
  view: BacktestView;
  metric: string;
  onMetric: (metric: string) => void;
  /** Listing currency of the money columns (StatusStrip.currency; null on synthetic runs). */
  currency: string | null;
  synthetic: boolean;
}

export function CostSensitivity({ id, runId, view, metric, onMetric, currency, synthetic }: CostSensitivityProps) {
  const label = view.cost_metrics.find((m) => m.value === metric)?.label ?? metric;
  const chart = useMemo<ChartRef>(
    // The section subtitle already says how the costs vary; the chart header names the metric shown.
    () => ({ ...view.charts.cost_sensitivity, title: `${label} at each cost level`, subtitle: null }),
    [view.charts.cost_sensitivity, label],
  );
  const pivot = useMemo(() => pivotCostTable(view.cost_sensitivity, metric, view.strategies), [view.cost_sensitivity, metric, view.strategies]);
  return (
    <Section
      id={id}
      title="What if trading costs were higher (cost sensitivity)"
      provenance="simulated"
      subtitle="The same trades re-costed at each illustrative cost per side; all other settings unchanged"
      actions={
        <SegmentedControl
          label="Metric shown"
          size="sm"
          value={metric}
          options={view.cost_metrics.map((m) => ({ value: m.value, label: m.label }))}
          onChange={onMetric}
        />
      }
    >
      <div className="bt-split">
        <Chart runId={runId} chart={chart} params={{ metric }} className="bt-split__main" />
        <div className="bt-split__side">
          {pivot ? (
            <MetricTable table={pivot} dense currency={currency} synthetic={synthetic} />
          ) : (
            <EmptyNote>No cost-sensitivity values for {label} are available in this run.</EmptyNote>
          )}
        </div>
      </div>
      {view.cost_sensitivity.caption ? <p className="vw-note">{view.cost_sensitivity.caption}</p> : null}
      <Disclosure summary="Every cost level and strategy, with final equity" count={view.cost_sensitivity.rows.length} variant="inline">
        <MetricTable
          table={view.cost_sensitivity}
          dense
          caption="All cost-sensitivity values, net of the stated cost per side."
          currency={currency}
          synthetic={synthetic}
        />
      </Disclosure>
    </Section>
  );
}
