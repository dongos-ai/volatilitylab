/**
 * Forecasts & evaluation view. Order of reading: "In short" (the latest forecast and the strength
 * of the evidence in plain words), the latest forecast (the headline numbers), the holdout
 * comparison (the primary test, negative and inconclusive verdicts shown as plainly as favourable
 * ones), the out-of-sample history, then the full evaluation: the holdout scatter of realised
 * against forecast, the development period (secondary), folds, years (where it struggled),
 * interval reliability and the model and protocol details (tuning and refit schedule in
 * disclosures).
 *
 * Simple mode shows the summary, the latest forecast, the holdout verdicts with every callout and
 * the forecast history; the full evaluation is one "Show full evidence" block whose stand-in
 * states each weaker result it holds in one sentence. Detailed mode shows everything.
 *
 * The evaluation horizon is display state kept in the URL (#/forecasts?h=20): switching it
 * refetches the view for that horizon and never reruns the research.
 */
import "./forecasts.css";
import { useEffect } from "react";
import type { ChartRef, DisplaySettings, ForecastsView as ForecastsPayload, RunHeader } from "../../api/types";
import { useGlance, useView } from "../../api/hooks";
import { Chart, Detail, Section, SegmentedControl } from "../../components";
import { fmtInt } from "../../lib/format";
import { tierOf } from "../../lib/tier";
import { presetLabel } from "../../lib/presets";
import { ViewSkeleton } from "../../shell/StateViews";
import type { ViewProps } from "../../shell/viewTypes";
import { JumpList, type JumpItem } from "../common/nav";
import { sentenceCase } from "../common/text";
import { ViewError, ViewTierCallout } from "../common/tier";
import { FoldSection, YearSection } from "./Breakdown";
import { DevelopmentSection, HoldoutSection } from "./Comparison";
import { DetailsSection } from "./Details";
import { IntervalSection } from "./Intervals";
import { LatestSection } from "./Latest";
import { ForecastSummary, MoreEvaluationSummary } from "./Summary";

const IDS = {
  summary: "fc-summary",
  latest: "fc-latest",
  holdout: "fc-holdout",
  history: "fc-history",
  scatter: "fc-scatter",
  development: "fc-development",
  folds: "fc-folds",
  years: "fc-years",
  intervals: "fc-intervals",
  details: "fc-details",
  more: "fc-more",
} as const;

const JUMPS: JumpItem[] = [
  { id: IDS.summary, label: "In short" },
  { id: IDS.latest, label: "Latest forecast" },
  { id: IDS.holdout, label: "Final test" },
  { id: IDS.history, label: "Forecast history" },
  { id: IDS.scatter, label: "Actual vs forecast" },
  { id: IDS.development, label: "Development period" },
  { id: IDS.folds, label: "By test fold" },
  { id: IDS.years, label: "Where it struggled" },
  { id: IDS.intervals, label: "How reliable the range was" },
  { id: IDS.details, label: "Model settings" },
];

/** Plain titles of the server charts shown as whole sections (the chart header is not repeated). */
const CHART_TITLES: Partial<Record<ChartRef["id"], string>> = {
  forecast: "Past forecasts against actual volatility",
  forecast_scatter: "Actual against forecast volatility, final test (holdout)",
};

const WINDOW_TEXT: Record<DisplaySettings["window"], string> = {
  All: "full history",
  "5y": "last 5 years",
  "2y": "last 2 years",
  "1y": "last year",
};

/** The horizon from the URL when this run computed it, otherwise the run's selected horizon. */
function pickHorizon(raw: string | undefined, horizons: number[], selected: number): number {
  const n = raw === undefined || raw === "" ? Number.NaN : Number(raw);
  if (Number.isInteger(n) && horizons.includes(n)) return n;
  return horizons.includes(selected) ? selected : (horizons[0] ?? selected);
}

/** Which display settings a chart follows, in words (they are changed in the research setup). */
function displayNote(chart: ChartRef, display: DisplaySettings): string | null {
  const parts: string[] = [];
  for (const key of chart.display ?? []) {
    if (key === "window") parts.push(`chart period: ${WINDOW_TEXT[display.window] ?? display.window}`);
    else if (key === "baselines") parts.push(`simple comparison forecasts (baselines) ${display.baselines ? "shown" : "hidden"}`);
    else if (key === "log") parts.push(`log scale ${display.log ? "on" : "off"}`);
  }
  if (parts.length === 0) return null;
  return `${sentenceCase(parts.join(", "))}. Change these under Display in the research setup; they never rerun the research.`;
}

interface HorizonBarProps {
  horizons: number[];
  selected: number;
  value: number;
  note: string | null;
  onChange: (h: number) => void;
}

function HorizonBar({ horizons, selected, value, note, onChange }: HorizonBarProps) {
  return (
    <div className="fc-horizon">
      <SegmentedControl
        label="Forecast period shown (display only)"
        value={value}
        options={horizons.map((h) => ({
          value: h,
          label: `${presetLabel(h, true)} ${h === selected ? "(selected)" : "(used by the backtest)"}`,
        }))}
        onChange={onChange}
        size="sm"
        className="fc-horizon__control"
      />
      {note ? <p className="fc-horizon__note">{note}</p> : null}
      <p className="visually-hidden" aria-live="polite">
        Showing the forecasts for the next {fmtInt(value)} trading days.
      </p>
    </div>
  );
}

/** A section holding one server chart: the section heading is the panel title (no second header). */
function ChartSection({ id, runId, chart, synthetic, note }: { id: string; runId: string; chart: ChartRef; synthetic: boolean; note?: string | null }) {
  return (
    <Section
      id={id}
      title={CHART_TITLES[chart.id] ?? chart.title}
      provenance={chart.provenance ?? "out_of_sample"}
      synthetic={synthetic}
      subtitle={sentenceCase(chart.subtitle)}
    >
      <Chart runId={runId} chart={chart} showHeader={false} synthetic={synthetic} note={note ?? undefined} />
    </Section>
  );
}

interface BodyProps {
  data: ForecastsPayload;
  runId: string;
  display: DisplaySettings;
  header: RunHeader;
  glance: ReturnType<typeof useGlance>;
}

function ForecastsBody({ data, runId, display, header, glance }: BodyProps) {
  const synthetic = header.is_synthetic;
  return (
    <>
      <ForecastSummary
        id={IDS.summary}
        data={data}
        glance={glance}
        ticker={header.status.ticker}
        synthetic={synthetic}
        callout={<ViewTierCallout header={header} id="fc-tier" />}
      />
      <JumpList items={JUMPS} />
      <LatestSection id={IDS.latest} latest={data.latest} target={data.target} runId={runId} synthetic={synthetic} />
      <HoldoutSection id={IDS.holdout} holdout={data.holdout} synthetic={synthetic} />
      <ChartSection id={IDS.history} runId={runId} chart={data.charts.forecast} synthetic={synthetic} note={displayNote(data.charts.forecast, display)} />
      <Detail label="Full evaluation" id={IDS.more} summary={<MoreEvaluationSummary data={data} intervalsId={IDS.intervals} />}>
        <ChartSection id={IDS.scatter} runId={runId} chart={data.charts.forecast_scatter} synthetic={synthetic} />
        <DevelopmentSection id={IDS.development} development={data.development} tuned={data.tuning !== null} synthetic={synthetic} />
        <FoldSection id={IDS.folds} runId={runId} folds={data.folds} chart={data.charts.fold_metric} synthetic={synthetic} />
        <YearSection id={IDS.years} runId={runId} years={data.years} chart={data.charts.per_year} synthetic={synthetic} />
        <IntervalSection id={IDS.intervals} runId={runId} intervals={data.intervals} chart={data.charts.rolling_coverage} synthetic={synthetic} />
        <DetailsSection id={IDS.details} model={data.model} tuning={data.tuning} refits={data.refits} synthetic={synthetic} tier={tierOf(header)} />
      </Detail>
    </>
  );
}

export default function ForecastsView({ runId, header, display, params, navigate }: ViewProps) {
  const horizons = header.horizons.length > 0 ? [...header.horizons].sort((a, b) => a - b) : [header.selected_horizon];
  const selected = header.selected_horizon;
  const h = pickHorizon(params.h, horizons, selected);
  const view = useView(runId, "forecasts", { horizon: h });
  // The plain evidence grade for the horizon shown (the selected horizon shares the Overview's request).
  const glance = useGlance(runId, h === selected ? null : h);

  // A horizon in the URL that this run did not compute (e.g. after switching runs) is dropped
  // from the URL, so the address always matches what is shown.
  const staleParam = params.h !== undefined && Number(params.h) !== h;
  useEffect(() => {
    if (!staleParam) return;
    const rest: Record<string, string> = { ...params };
    delete rest.h;
    navigate("forecasts", rest, { replace: true });
  }, [staleParam, params, navigate]);

  const setHorizon = (next: number): void => {
    const rest: Record<string, string> = { ...params };
    delete rest.h;
    navigate("forecasts", next === selected ? rest : { ...rest, h: next }, { replace: true });
  };

  let body;
  if (view.status === "error") {
    body = (
      <ViewError
        error={view.error}
        header={header}
        title={`The forecasts for the next ${fmtInt(h)} trading days could not be loaded`}
        what="Model forecasts"
        onRetry={view.reload}
      />
    );
  } else if (!view.data) {
    body = <ViewSkeleton label={`Loading the forecasts for the next ${fmtInt(h)} trading days`} />;
  } else {
    body = (
      <ForecastsBody data={view.data} runId={runId} display={display} header={header} glance={glance} />
    );
  }

  return (
    <div className="view fc-view">
      {horizons.length > 1 ? (
        <HorizonBar horizons={horizons} selected={selected} value={h} note={view.data?.horizon_note ?? null} onChange={setHorizon} />
      ) : null}
      {body}
    </div>
  );
}
