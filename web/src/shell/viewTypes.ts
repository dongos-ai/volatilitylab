import type { DisplaySettings, FormInputs, Meta, RunHeader } from "../api/types";
import type { ViewId } from "../lib/routes";
import type { Navigate } from "../lib/useRoute";

/**
 * Props every run view receives (the default export of src/views/<id>/index.tsx).
 *
 * - `runId` / `header`: the active run (the shell only renders a view once the header loaded).
 * - `display`: display settings for charts (already applied by <Chart> by default).
 * - `params`: the hash route's query parameters (e.g. #/forecasts?h=5 -> { h: "5" }).
 * - `navigate`: change view or view parameters (each call is a history entry unless replace).
 *
 * Simple / Detailed: read it with `useViewMode()` or wrap evidence in `<Detail>` (components).
 */
export interface ViewProps {
  runId: string;
  header: RunHeader;
  meta: Meta;
  display: DisplaySettings;
  params: Record<string, string>;
  navigate: Navigate;
  viewId: ViewId;
}

/**
 * Props of the compare view (src/views/compare/index.tsx, default export). It works without an
 * active analysis, so there is no runId / header requirement.
 */
export interface CompareViewProps {
  meta: Meta;
  /** The research setup's current settings (the draft, else Meta.defaults): the batch template. */
  settings: FormInputs;
  /** The active analysis, if any (e.g. to mark its row). */
  activeRunId: string | null;
  header: RunHeader | null;
  display: DisplaySettings;
  params: Record<string, string>;
  navigate: Navigate;
  /**
   * Open a row's full analysis: activates the run (GET /api/runs/{id}, which also makes it the
   * server's active run) and navigates to Overview.
   */
  openRun: (runId: string) => void;
  /** A single-ticker analysis is running or being submitted (the server runs one thing at a time). */
  busy: boolean;
}
