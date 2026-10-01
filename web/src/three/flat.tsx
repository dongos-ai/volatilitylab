/**
 * Flat twins of the 3D scenes: the same data as a 2D chart (served by the backend) plus tables
 * with the exact values. Views pass them to <SceneHeroSlot flat={...}>; SceneHero also shows one
 * in its "Flat view" mode (or, when the page already shows the twin, a link to it).
 *
 * These components import nothing from three.js: they live in the main bundle.
 */
import { useEffect, useMemo, useSyncExternalStore } from "react";
import { useScene } from "../api/hooks";
import type { ChartRef, RegimeSpaceScene, VolatilityLandscapeScene } from "../api/types";
import { Chart } from "../components/Chart";
import { Disclosure } from "../components/Disclosure";
import { ErrorPanel } from "../components/ErrorPanel";
import { MetricTable } from "../components/MetricTable";
import { Skeleton } from "../components/Skeleton";
import { fmtInt, fmtVol } from "../lib/format";
import {
  LANDSCAPE_NO_MODEL_NOTE,
  landscapeForecastTable,
  landscapeHasForecast,
  landscapeValuesTable,
  landscapeWindowTable,
  regimeCurrentTable,
  regimeStatesTable,
} from "./mapping";

type SceneId = "volatility_landscape" | "regime_space";

// ---------------------------------------------------------------------------------------
// Which flat twins are on the page (so SceneHero's flat mode does not repeat one)
// ---------------------------------------------------------------------------------------
const mounted = new Map<string, number>();
const listeners = new Set<() => void>();

function emit(): void {
  for (const l of listeners) l();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function flatTwinKey(scene: SceneId, runId: string): string {
  return `${scene}:${runId}`;
}

/** DOM id of a registered flat twin (SceneHero scrolls to it and focuses it). */
export function flatTwinDomId(scene: SceneId, runId: string): string {
  return `scene-flat-${scene}-${runId.replace(/[^A-Za-z0-9_-]/g, "-")}`;
}

function useRegisterFlatTwin(key: string, enabled: boolean): void {
  useEffect(() => {
    if (!enabled) return;
    mounted.set(key, (mounted.get(key) ?? 0) + 1);
    emit();
    return () => {
      const n = (mounted.get(key) ?? 1) - 1;
      if (n <= 0) mounted.delete(key);
      else mounted.set(key, n);
      emit();
    };
  }, [key, enabled]);
}

/** True while a registered flat twin for (scene, run) is mounted somewhere on the page. */
export function useFlatTwinPresent(scene: SceneId, runId: string): boolean {
  const key = flatTwinKey(scene, runId);
  return useSyncExternalStore(
    subscribe,
    () => (mounted.get(key) ?? 0) > 0,
    () => false,
  );
}

/** Scene payload hook for views: GET /api/runs/{runId}/scenes/{scene}, cached per run. */
export const useSceneData = useScene;

export interface FlatTwinProps {
  runId: string;
  /** Heading level of the chart and table titles (default 4: under a SceneHeroSlot h3). */
  headingLevel?: 3 | 4;
  /** Override the 2D chart reference (e.g. the regimes view's charts.regime_scatter). */
  chart?: ChartRef;
  /** Show the 2D chart (default true); the tables are always shown. */
  showChart?: boolean;
  /** A payload already loaded (otherwise it is fetched; the request is shared and cached). */
  data?: VolatilityLandscapeScene | RegimeSpaceScene;
  /**
   * Register as the page's flat twin of this scene (default true), so that SceneHero's
   * "Flat view" links here instead of repeating it. SceneHero's own copy passes false.
   */
  register?: boolean;
}

function heatmapRef(scene: VolatilityLandscapeScene): ChartRef {
  const first = scene.dates[0] ?? "n/a";
  const last = scene.dates[scene.dates.length - 1] ?? "n/a";
  let lo = Infinity;
  let hi = -Infinity;
  for (const row of scene.z) {
    for (const v of row) {
      if (typeof v === "number" && Number.isFinite(v)) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
    }
  }
  const range = hi >= lo ? ` Lighter cells are higher values, from ${fmtVol(lo, 1)} to ${fmtVol(hi, 1)}.` : "";
  return {
    id: "vol_landscape_heatmap",
    title: "Trailing realised volatility by window",
    subtitle: null,
    provenance: scene.provenance,
    params: {},
    display: [],
    height: null,
    alt:
      `Heatmap of the ${scene.provenance === "simulated" ? "simulated" : "observed"} trailing realised volatility drawn in the 3D landscape: ` +
      `one row per window (${scene.windows.join(", ")} sessions), one column per sampled session from ${first} to ${last}.${range} ` +
      (landscapeHasForecast(scene)
        ? "The tables next to it give the latest values, the range per window and the forecast."
        : "The table next to it gives the latest values and the range per window; this analysis has no model forecast."),
  };
}

function regimeScatterRef(scene: RegimeSpaceScene): ChartRef {
  const counts = scene.states.map((s) => `${s.display} ${fmtInt(s.n)} sessions`).join("; ");
  return {
    id: "regime_scatter",
    title: "Regime state space",
    subtitle: "volatility versus 60-session momentum; colour and shape show the state",
    provenance: scene.provenance,
    params: {},
    display: [],
    height: null,
    alt:
      "Two-dimensional view of the regime state space: each causal out-of-sample session placed by its 20-session " +
      `volatility and 60-session momentum, with colour and marker shape showing its state (${counts}); the last session is ringed. ` +
      "Flat equivalent of the 3D view; drawdown, the third axis, is in the tables.",
  };
}

function Loading({ label, error, onRetry }: { label: string; error: unknown; onRetry: () => void }) {
  if (error) return <ErrorPanel error={error} title={`The ${label} could not be loaded`} onRetry={onRetry} />;
  return <Skeleton height={240} radius="md" label={`Loading the ${label}`} />;
}

export function VolatilityLandscapeFlat({ runId, headingLevel = 4, chart, showChart = true, data, register = true }: FlatTwinProps) {
  const given = data && data.scene === "volatility_landscape" ? data : undefined;
  const res = useScene(given ? null : runId, "volatility_landscape");
  const scene = given ?? res.data;
  useRegisterFlatTwin(flatTwinKey("volatility_landscape", runId), register);
  const tables = useMemo(
    () => (scene ? { windows: landscapeWindowTable(scene), forecast: landscapeForecastTable(scene), values: landscapeValuesTable(scene) } : null),
    [scene],
  );
  if (!scene || !tables) return <Loading label="volatility landscape data" error={res.status === "error" ? res.error : null} onRetry={res.reload} />;
  return (
    <div className="scene-flat" id={register ? flatTwinDomId("volatility_landscape", runId) : undefined} tabIndex={register ? -1 : undefined}>
      {showChart ? <Chart runId={runId} chart={chart ?? heatmapRef(scene)} headingLevel={headingLevel} /> : null}
      <div className="scene-flat__tables">
        <MetricTable table={tables.windows} showTitle titleLevel={headingLevel} dense />
        {/* A basic analysis has no model: say so instead of a forecast table of "n/a" cells. */}
        {tables.forecast ? (
          <MetricTable table={tables.forecast} showTitle titleLevel={headingLevel} dense />
        ) : (
          <p className="vw-note">{LANDSCAPE_NO_MODEL_NOTE}</p>
        )}
      </div>
      <Disclosure summary="Every value drawn in the landscape" count={scene.dates.length}>
        <MetricTable table={tables.values} sortable maxHeight={360} dense />
      </Disclosure>
    </div>
  );
}

export function RegimeSpaceFlat({ runId, headingLevel = 4, chart, showChart = true, data, register = true }: FlatTwinProps) {
  const given = data && data.scene === "regime_space" ? data : undefined;
  const res = useScene(given ? null : runId, "regime_space");
  const scene = given ?? res.data;
  useRegisterFlatTwin(flatTwinKey("regime_space", runId), register);
  const tables = useMemo(() => (scene ? { current: regimeCurrentTable(scene), states: regimeStatesTable(scene) } : null), [scene]);
  if (!scene || !tables) return <Loading label="regime state space data" error={res.status === "error" ? res.error : null} onRetry={res.reload} />;
  return (
    <div className="scene-flat" id={register ? flatTwinDomId("regime_space", runId) : undefined} tabIndex={register ? -1 : undefined}>
      {showChart ? <Chart runId={runId} chart={chart ?? regimeScatterRef(scene)} headingLevel={headingLevel} /> : null}
      <div className="scene-flat__tables">
        <MetricTable table={tables.current} showTitle titleLevel={headingLevel} dense rowHeader="date" />
        <MetricTable table={tables.states} showTitle titleLevel={headingLevel} dense />
      </div>
    </div>
  );
}

/** The flat twin of either scene. */
export function SceneFlatTwin({ scene, ...props }: FlatTwinProps & { scene: SceneId }) {
  return scene === "volatility_landscape" ? <VolatilityLandscapeFlat {...props} /> : <RegimeSpaceFlat {...props} />;
}
