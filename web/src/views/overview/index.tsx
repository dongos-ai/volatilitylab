/**
 * Overview. At the top, "At a glance" (glance/AtAGlance.tsx): the forecast in plain words, the
 * typical move, the market state, the evidence strength and the sizing calculator. Then the 3D
 * volatility landscape with its exact readout, the summary cards (with the server's
 * callouts next to them), price history, recent forecasts, measured findings, grouped warnings,
 * every sampled landscape value, and the data notes. Numbers and display strings are the API's,
 * unchanged.
 *
 * Analysis tiers (web/src/README.md, "Any stock or ETF"): a short-history or basic analysis opens
 * with the tier callout (what is included, why, and what more history would allow). A basic
 * analysis has no model, so there is no recent-forecast chart (OverviewView.charts.recent_forecast
 * is null), its cards are simple estimates, the landscape draws observed volatility only, and a
 * landscape the history is too short for shows the server's plain reason instead.
 *
 * Reading levels (web/src/README.md, "Simple and Detailed modes"):
 * - Detailed: everything above, exactly as before Simple mode existed.
 * - Simple: At a glance, the 3D hero, the observed-history numbers, the callouts, the price and
 *   recent-forecast charts and the warnings in short form (group, count, first point). The cards,
 *   the findings, the full warning groups, the landscape table and the data notes are one
 *   "Show full evidence" click away.
 */
import "./overview.css";
import { useCallback } from "react";
import { useScene, useView } from "../../api/hooks";
import type { ChartRef, Provenance } from "../../api/types";
import { Chart, Detail, ErrorPanel, Section, SimpleOnly, TierCallout, WarningGroups, useViewMode } from "../../components";
import { tierOf } from "../../lib/tier";
import { ViewSkeleton } from "../../shell/StateViews";
import type { ViewProps } from "../../shell/viewTypes";
import { EmptyNote, LabelledText } from "../common/blocks";
import { focusSection } from "../common/nav";
import { sentenceCase } from "../common/text";
import { DataNotes } from "./DataNotes";
import { AtAGlance } from "./glance/AtAGlance";
import { COPY } from "./glance/glanceModel";
import { LANDSCAPE_RETURN_KEY, LANDSCAPE_SECTION_ID } from "./landscape";
import { LandscapeHero } from "./LandscapeHero";
import { LandscapeNumbers } from "./LandscapeNumbers";
import { CardCallouts, HistoryDigest, OverviewCards } from "./OverviewCards";
import { WarningsDigest } from "./WarningsDigest";

/** Detailed-mode targets of the "Show full evidence" buttons. */
const IDS = {
  cards: "ov-cards-block",
  findings: "ov-findings-block",
  warnings: "ov-warnings",
  data: "ov-data-block",
} as const;

function ChartSection({ runId, chart, synthetic }: { runId: string; chart: ChartRef; synthetic: boolean }) {
  return (
    <Section title={chart.title} provenance={chart.provenance} synthetic={synthetic} subtitle={sentenceCase(chart.subtitle) || undefined}>
      <Chart runId={runId} chart={chart} showHeader={false} synthetic={synthetic} />
    </Section>
  );
}

export default function OverviewView({ runId, header, navigate }: ViewProps) {
  const view = useView(runId, "overview");
  // Requested here (not only in the hero) so the scene loads in parallel with the overview.
  const scene = useScene(runId, "volatility_landscape");
  const { simple, showEvidence } = useViewMode();
  // In Simple mode the landscape table is behind "Show full evidence": switch, then land on it.
  const showAllValues = useCallback(
    () => (simple ? showEvidence(LANDSCAPE_SECTION_ID, LANDSCAPE_RETURN_KEY) : focusSection(LANDSCAPE_SECTION_ID)),
    [simple, showEvidence],
  );
  const openForecasts = useCallback(() => navigate("forecasts"), [navigate]);
  const openForecastsAt = useCallback((h: number) => navigate("forecasts", { h }), [navigate]);
  const openNotes = useCallback(() => navigate("notes"), [navigate]);

  const tier = tierOf(header);
  // Short-history and basic analyses open with what is included and why (nothing for a full one).
  const tierCallout =
    tier === "full" ? null : (
      <TierCallout info={header.tier} ticker={header.status.ticker} requestedStart={header.inputs?.start ?? null} headingLevel={2} id="ov-tier" />
    );
  // Simple mode: the glance leaves out its own tier line when the callout is right above it.
  const glance = <AtAGlance runId={runId} header={header} onOpenForecasts={openForecastsAt} tierShownAbove={tierCallout !== null} />;

  if (view.status === "error") {
    return (
      <div className="view ov">
        {tierCallout}
        {glance}
        <ErrorPanel error={view.error} title="The overview could not be loaded" onRetry={view.reload} />
      </div>
    );
  }
  if (!view.data) {
    return (
      <div className="view ov">
        {tierCallout}
        {glance}
        <ViewSkeleton label="Loading the overview" />
      </div>
    );
  }
  const v = view.data;
  const synthetic = header.is_synthetic;
  const observed: Provenance = synthetic ? "simulated" : "observed";
  // Findings mix observed, out-of-sample and backtest results (no single mark fits a market run);
  // on a synthetic run every one of them is simulated.
  const findingsProvenance: Provenance | null = synthetic ? "simulated" : null;

  return (
    <div className="view ov">
      {tierCallout}
      {glance}

      <LandscapeHero
        runId={runId}
        scene={scene}
        observed={observed}
        synthetic={synthetic}
        onShowAllValues={showAllValues}
        ticker={header.status.ticker}
        noModel={tier === "basic"}
      />

      <Detail label={COPY.cardsLabel} id={IDS.cards} summary={<HistoryDigest cards={v.cards} isSynthetic={synthetic} />} className="ov-detail ov-detail--cards">
        <OverviewCards
          cards={v.cards}
          callouts={v.callouts}
          runId={runId}
          isSynthetic={synthetic}
          currency={header.status.currency ?? null}
          horizon={header.status.horizon}
          onOpenForecasts={openForecasts}
        />
      </Detail>
      <SimpleOnly>
        <CardCallouts
          cards={v.cards}
          callouts={v.callouts}
          horizon={header.status.horizon}
          onOpenForecasts={openForecasts}
          className="ov-simple-callouts"
        />
      </SimpleOnly>

      <ChartSection runId={runId} chart={v.charts.price} synthetic={synthetic} />
      {/* A basic analysis has no model, so no recent forecasts (null). */}
      {v.charts.recent_forecast ? <ChartSection runId={runId} chart={v.charts.recent_forecast} synthetic={synthetic} /> : null}

      <Detail label={`${COPY.findingsLabel} (${v.findings.length})`} id={IDS.findings} className="ov-detail ov-detail--findings">
        <Section
          title="Measured key findings"
          provenance={findingsProvenance}
          subtitle="Numbers and dates measured in this run. Hypotheses and future work are kept apart, in the research notes."
          actions={
            <button type="button" className="btn btn--secondary btn--sm" onClick={openNotes}>
              Open research notes
            </button>
          }
        >
          {v.findings.length > 0 ? (
            <ol className="ov-findings" role="list">
              {v.findings.map((f, i) => (
                <li key={i}>
                  <LabelledText text={f} />
                </li>
              ))}
            </ol>
          ) : (
            <EmptyNote>No measured findings were produced for this run.</EmptyNote>
          )}
        </Section>
      </Detail>

      {simple ? (
        <WarningsDigest groups={v.warning_groups} targetId={IDS.warnings} />
      ) : (
        <Section
          id={IDS.warnings}
          title="Warnings and caveats"
          provenance="warning"
          subtitle="Grouped by what they concern. Negative results are listed here, not hidden."
        >
          <WarningGroups groups={v.warning_groups} />
        </Section>
      )}

      <Detail label={COPY.dataLabel} id={IDS.data} className="ov-detail ov-detail--data">
        <LandscapeNumbers runId={runId} scene={scene} observed={observed} synthetic={synthetic} />

        <DataNotes notes={v.data_notes} observed={observed} synthetic={synthetic} />
      </Detail>
    </div>
  );
}
