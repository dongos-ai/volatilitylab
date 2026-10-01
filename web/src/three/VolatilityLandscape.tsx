/**
 * Volatility landscape (lazy chunk): trailing realised volatility of the 5/10/20/60-session
 * windows over the sampled sessions as a lit surface (x = session, z = window, y = volatility on
 * a linear scale from 0 %), with the exact data rows drawn as lines on it, a reference grid, and
 * the latest forecast as a translucent teal slab spanning its 80 % interval after the last
 * session (on the row of the matching window), the point forecast as a bright bar. The slab, its
 * edges, the bar and the leader to the forecast note are drawn without depth testing, on top of
 * the surface, so the forecast stays visible from every orbit angle (also from behind or the side).
 */
import { useEffect, useMemo } from "react";
import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  EdgesGeometry,
  LineBasicMaterial,
  MeshBasicMaterial,
  MeshStandardMaterial,
} from "three";
import type { VolatilityLandscapeScene } from "../api/types";
import { ProvenanceMark } from "../components/ProvenanceMark";
import { fmtFractionPct, fmtVol } from "../lib/format";
import { color, motionTokens } from "../tokens";
import type { ViewSpec } from "./CameraRig";
import type { LabelSpec } from "./labels";
import {
  LANDSCAPE_NO_MODEL_LEGEND,
  LANDSCAPE_SIZE,
  LANDSCAPE_VIEW,
  volRange,
  forecastNoteY,
  landscapeCurtains,
  landscapeDataLines,
  landscapeGridLines,
  landscapeHasForecast,
  landscapeLayout,
  landscapeRamp,
  landscapeSurface,
  padBounds,
  type LandscapeLayout,
  type MeshArrays,
} from "./mapping";
import { SceneFrame, type StageCommonProps } from "./SceneFrame";

/** Draw order of the forecast marks (after the surface, grid and data lines). */
const FORECAST_ORDER = 10;

function meshGeometry(a: MeshArrays): BufferGeometry {
  const g = new BufferGeometry();
  g.setAttribute("position", new BufferAttribute(a.positions, 3));
  g.setAttribute("color", new BufferAttribute(a.colors, 3));
  g.setIndex(new BufferAttribute(a.indices, 1));
  g.computeVertexNormals();
  return g;
}

function lineGeometry(positions: Float32Array): BufferGeometry {
  const g = new BufferGeometry();
  g.setAttribute("position", new BufferAttribute(positions, 3));
  return g;
}

function LandscapeMeshes({ scene, layout }: { scene: VolatilityLandscapeScene; layout: LandscapeLayout }) {
  const geometries = useMemo(() => {
    const ramp = landscapeRamp(color.bg, color.blue, color.text);
    const slab = layout.slab;
    let slabGeo: BoxGeometry | null = null;
    let slabEdges: EdgesGeometry | null = null;
    let barGeo: BoxGeometry | null = null;
    let leader: BufferGeometry | null = null;
    if (slab) {
      const cx = (slab.x0 + slab.x1) / 2;
      const cz = (slab.z0 + slab.z1) / 2;
      const w = slab.x1 - slab.x0;
      const d = slab.z1 - slab.z0;
      const h = Math.max(slab.yUpper - slab.yLower, 0.004);
      slabGeo = new BoxGeometry(w, h, d);
      slabGeo.translate(cx, slab.yLower + h / 2, cz);
      slabEdges = new EdgesGeometry(slabGeo);
      barGeo = new BoxGeometry(w + 0.07, 0.03, d + 0.07);
      barGeo.translate(cx, slab.yPoint, cz);
      // Leader from the top of the slab to the forecast note floating above it.
      leader = lineGeometry(Float32Array.from([slab.x1, slab.yUpper, cz, slab.x1, forecastNoteY(scene, layout), cz]));
    }
    return {
      surface: meshGeometry(landscapeSurface(scene, layout, ramp)),
      curtains: meshGeometry(landscapeCurtains(scene, layout, ramp)),
      dataLines: lineGeometry(landscapeDataLines(scene, layout)),
      grid: lineGeometry(landscapeGridLines(layout)),
      slab: slabGeo,
      slabEdges,
      bar: barGeo,
      leader,
    };
  }, [scene, layout]);

  const materials = useMemo(
    () => ({
      // polygonOffset keeps the data lines (lifted slightly) crisp on top of the surface.
      surface: new MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.7,
        metalness: 0,
        side: DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      }),
      curtain: new MeshStandardMaterial({ vertexColors: true, roughness: 0.9, metalness: 0, side: DoubleSide }),
      dataLines: new LineBasicMaterial({ color: color.text, transparent: true, opacity: 0.34, depthWrite: false }),
      grid: new LineBasicMaterial({ color: color.grid, transparent: true, opacity: 0.5, depthWrite: false }),
      // The forecast marks ignore depth: never hidden behind the surface at any angle.
      slab: new MeshBasicMaterial({ color: color.teal, transparent: true, opacity: 0.26, depthWrite: false, depthTest: false, side: DoubleSide }),
      slabEdges: new LineBasicMaterial({ color: color.teal, depthWrite: false, depthTest: false }),
      bar: new MeshBasicMaterial({ color: color.teal, depthWrite: false, depthTest: false }),
    }),
    [],
  );

  useEffect(
    () => () => {
      for (const g of Object.values(geometries)) g?.dispose();
    },
    [geometries],
  );
  useEffect(
    () => () => {
      for (const m of Object.values(materials)) m.dispose();
    },
    [materials],
  );

  return (
    <group>
      <lineSegments geometry={geometries.grid} material={materials.grid} />
      <mesh geometry={geometries.surface} material={materials.surface} />
      <mesh geometry={geometries.curtains} material={materials.curtain} />
      <lineSegments geometry={geometries.dataLines} material={materials.dataLines} />
      {geometries.slab && geometries.slabEdges && geometries.bar && geometries.leader ? (
        <>
          <mesh geometry={geometries.slab} material={materials.slab} renderOrder={FORECAST_ORDER} />
          <lineSegments geometry={geometries.slabEdges} material={materials.slabEdges} renderOrder={FORECAST_ORDER + 1} />
          <lineSegments geometry={geometries.leader} material={materials.slabEdges} renderOrder={FORECAST_ORDER + 1} />
          <mesh geometry={geometries.bar} material={materials.bar} renderOrder={FORECAST_ORDER + 2} />
        </>
      ) : null}
    </group>
  );
}

function landscapeLabels(scene: VolatilityLandscapeScene, layout: LandscapeLayout): LabelSpec[] {
  const { width: W, depth: D } = LANDSCAPE_SIZE;
  const labels: LabelSpec[] = [];
  layout.yTicks.forEach((t, i) => {
    if (i === 0) return; // 0 % is the floor (named in the caption); its spot belongs to the back row label
    labels.push({
      id: `y${i}`,
      position: [-W / 2 - 0.08, t.pos, -D / 2],
      content: t.label,
      align: "right",
      valign: "middle",
      minor: layout.yTicks.length > 4 && i % 2 === 1,
    });
  });
  // A line above the top tick, starting over the tick column (never on the same line as a tick).
  labels.push({
    id: "y-title",
    position: [-W / 2, layout.yScale.r1, -D / 2],
    content: (
      <>
        <span className="scene-label__full">Annualised realised volatility</span>
        <span className="scene-label__short">Volatility</span>
      </>
    ),
    align: "left",
    valign: "bottom",
    offset: [-36, -12],
    variant: "title",
  });
  // Compact stages keep the back and front windows only: the rows are too close for four labels.
  layout.rowLabels.forEach((r, i, all) => {
    labels.push({
      id: `row${i}`,
      position: [-W / 2 - 0.1, 0, r.z],
      content: (
        <>
          {r.window}
          <span className="scene-label__unit"> sessions</span>
        </>
      ),
      align: "right",
      valign: "middle",
      minor: all.length > 2 && i > 0 && i < all.length - 1,
    });
  });
  layout.dateTicks.forEach((t, i) => {
    labels.push({
      id: `d${t.index}`,
      position: [t.x, 0, D / 2 + 0.12],
      content: t.label,
      align: "center",
      valign: "top",
      minor: layout.dateTicks.length > 2 && i % 2 === 1,
    });
  });
  const slab = layout.slab;
  if (slab) {
    labels.push({
      id: "forecast",
      position: [slab.x1, forecastNoteY(scene, layout), (slab.z0 + slab.z1) / 2],
      // Reads as forecastLabel(): "Forecast, next 20 sessions: 10.3 % (80 % interval 6.0–12.7 %)";
      // narrow stages drop "next 20 sessions" and the date (the caption and flat view keep them).
      content: (
        <>
          <span className="scene-label__strong">
            Forecast<span className="scene-label__long">, next {scene.latest.horizon} sessions</span>: {fmtVol(scene.latest.point, 1)}
          </span>
          <span>
            ({fmtFractionPct(scene.latest.coverage, 0)} interval {volRange(scene.latest.lower, scene.latest.upper)})
          </span>
          <span className="scene-label__sub">Made at the close of {scene.latest.date}</span>
        </>
      ),
      align: "right",
      valign: "bottom",
      offset: [0, -6],
      variant: "note",
      className: "scene-label--forecast",
    });
  }
  return labels;
}

function LandscapeLegend({ scene, layout }: { scene: VolatilityLandscapeScene; layout: LandscapeLayout }) {
  return (
    <>
      <p className="scene-legend__row">
        <span className="scene-ramp" />
        <span className="scene-legend__figure">
          {fmtVol(layout.vMin, 1)} to {fmtVol(layout.vMax, 1)}
        </span>
        <span className="scene-legend__long">trailing realised volatility</span>
        <ProvenanceMark kind={scene.provenance} />
      </p>
      {layout.slab ? (
        <p className="scene-legend__row">
          <span className="scene-swatch scene-swatch--slab" />
          <span>{fmtFractionPct(scene.latest.coverage, 0)} forecast interval</span>
          <span className="scene-swatch scene-swatch--bar" />
          <span>point forecast</span>
          <ProvenanceMark kind="forecast" glyphOnly />
        </p>
      ) : (
        <p className="scene-legend__row">{landscapeHasForecast(scene) ? "No forecast interval for this run" : LANDSCAPE_NO_MODEL_LEGEND}</p>
      )}
    </>
  );
}

export function LandscapeStage({ data, ...common }: StageCommonProps & { data: VolatilityLandscapeScene }) {
  const layout = useMemo(() => landscapeLayout(data, 5), [data]);
  const labels = useMemo(() => landscapeLabels(data, layout), [data, layout]);
  const view = useMemo<ViewSpec>(
    () => ({
      yaw0: LANDSCAPE_VIEW.yaw0,
      pitch0: LANDSCAPE_VIEW.pitch0,
      swayAmp: LANDSCAPE_VIEW.swayAmp,
      periodS: motionTokens.orbitPeriodS,
      fov: LANDSCAPE_VIEW.fov,
      bounds: padBounds(layout.bounds, LANDSCAPE_VIEW.boundsPad),
    }),
    [layout],
  );
  return (
    <SceneFrame
      {...common}
      alt={common.alt ?? data.alt}
      view={view}
      labels={labels}
      labelPad={LANDSCAPE_VIEW.labelPad}
      labelPadCompact={LANDSCAPE_VIEW.labelPadCompact}
      legend={<LandscapeLegend scene={data} layout={layout} />}
      legendPlacement="below"
    >
      <LandscapeMeshes scene={data} layout={layout} />
    </SceneFrame>
  );
}
