/**
 * The flat twin of the volatility landscape with every sampled value: the server-rendered heatmap
 * and the full table (newest first, sortable, scrolling inside its own region).
 */
import { useMemo } from "react";
import type { Resource } from "../../api/hooks";
import type { Provenance, VolatilityLandscapeScene } from "../../api/types";
import { Chart, ErrorPanel, MetricTable, Section, Skeleton } from "../../components";
import { LANDSCAPE_SECTION_ID, heatmapChartRef, landscapeTable, notAvailableMessage } from "./landscape";

export interface LandscapeNumbersProps {
  runId: string;
  scene: Resource<VolatilityLandscapeScene>;
  observed: Provenance;
  synthetic: boolean;
}

function Body({ runId, scene, observed, synthetic }: { runId: string; scene: VolatilityLandscapeScene; observed: Provenance; synthetic: boolean }) {
  const table = useMemo(() => landscapeTable(scene, observed), [scene, observed]);
  const chart = useMemo(() => heatmapChartRef(scene, observed), [scene, observed]);
  return (
    <>
      <Chart runId={runId} chart={chart} synthetic={synthetic} />
      <MetricTable table={table} maxHeight={420} sortable dense synthetic={synthetic} />
    </>
  );
}

export function LandscapeNumbers({ runId, scene, observed, synthetic }: LandscapeNumbersProps) {
  // No landscape in this analysis (too little history): the hero spot already says why.
  if (scene.status === "error" && notAvailableMessage(scene.error)) return null;
  return (
    <Section
      id={LANDSCAPE_SECTION_ID}
      title="Volatility landscape in numbers"
      provenance={observed}
      synthetic={synthetic}
      subtitle="The flat view of the 3D surface at the top of this page: the same sampled values as a heatmap and as a table."
    >
      {scene.status === "error" ? (
        <ErrorPanel error={scene.error} title="The landscape values could not be loaded" onRetry={scene.reload} />
      ) : scene.data ? (
        <Body runId={runId} scene={scene.data} observed={observed} synthetic={synthetic} />
      ) : (
        <Skeleton height={320} radius="md" label="Loading the landscape values" />
      )}
    </Section>
  );
}
