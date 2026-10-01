/**
 * Scaffolding used by the placeholder views until each view is built: title, provenance-aware
 * section, "View under construction" and a JSON-safe summary of the view payload.
 */
import { useView } from "../api/hooks";
import type { ViewName } from "../api/client";
import type { Provenance } from "../api/types";
import { Callout } from "../components/Callout";
import { ErrorPanel } from "../components/ErrorPanel";
import { Section } from "../components/Section";
import { VIEWS } from "../lib/routes";
import type { ViewProps } from "../shell/viewTypes";
import { ViewSkeleton } from "../shell/StateViews";
import { PayloadSummary } from "./PayloadSummary";

export interface PlaceholderViewProps extends ViewProps {
  view: ViewName;
  /** Provenance of the view's main content (observed data become "simulated" on synthetic runs). */
  provenance: Provenance;
}

export function PlaceholderView({ view, runId, header, provenance }: PlaceholderViewProps) {
  const payload = useView(runId, view);
  const info = VIEWS.find((v) => v.id === view);
  const kind: Provenance = header.is_synthetic && provenance === "observed" ? "simulated" : provenance;
  return (
    <div className="view view--placeholder">
      <Section title={info?.label ?? view} provenance={kind} subtitle={info?.description}>
        <Callout kind="info" title="View under construction">
          This view’s layout is still being built. The data it will show, as returned by the server for run {runId}, is summarised
          below.
        </Callout>
        {payload.status === "error" ? (
          <ErrorPanel error={payload.error} title={`The ${info?.label ?? view} data could not be loaded`} onRetry={payload.reload} />
        ) : payload.data === undefined ? (
          <ViewSkeleton label={`Loading the ${info?.label ?? view} data`} />
        ) : (
          <PayloadSummary data={payload.data} label={`${info?.label ?? view} payload`} />
        )}
      </Section>
    </div>
  );
}
