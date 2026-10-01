/**
 * Regime state space (lazy chunk): every causal out-of-sample session as a point at
 * (annualised 20-session volatility, 60-session momentum, drawdown from the 252-session high),
 * each axis on its own linear scale. A state is shown by shape (tokens.regime_glyph) AND colour
 * (tokens.regime); points are instanced meshes, one per state. The last session is enlarged,
 * ringed (the ring breathes slowly only when motion is allowed) and dropped to the floor with a
 * dashed line so its depth reads.
 */
import { useEffect, useMemo, useRef, type ReactNode } from "react";
import { useFrame } from "@react-three/fiber";
import {
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  InstancedMesh,
  Line,
  LineBasicMaterial,
  LineDashedMaterial,
  Matrix4,
  type Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  RingGeometry,
} from "three";
import type { RegimeSpaceScene } from "../api/types";
import { ProvenanceMark } from "../components/ProvenanceMark";
import { fmtFractionPct, fmtInt } from "../lib/format";
import { color, motionTokens, regimeColors } from "../tokens";
import type { ViewSpec } from "./CameraRig";
import { glyphGeometry } from "./glyphGeometry";
import type { LabelSpec } from "./labels";
import {
  REGIME_SIZE,
  REGIME_VIEW,
  padBounds,
  regimeAxisLines,
  regimeGridLines,
  regimeLayout,
  type RegimeLayout,
} from "./mapping";
import { RegimeGlyph } from "./RegimeGlyph";
import { SceneFrame, type StageCommonProps } from "./SceneFrame";

const POINT_R = 0.045;
const PULSE_S = 3.2;

const regimeHex = (index: number): string => {
  const n = regimeColors.length;
  return regimeColors[((index % n) + n) % n] ?? color.teal;
};

function lineGeometry(positions: Float32Array): BufferGeometry {
  const g = new BufferGeometry();
  g.setAttribute("position", new BufferAttribute(positions, 3));
  return g;
}

function RegimeMeshes({ layout, animate }: { layout: RegimeLayout; animate: boolean }) {
  const groups = useMemo(() => {
    const m = new Matrix4();
    return layout.groups.map((g) => {
      const geometry = glyphGeometry(g.glyph, POINT_R);
      const hex = regimeHex(g.colorIndex);
      const material = new MeshLambertMaterial({ color: hex, emissive: hex, emissiveIntensity: 0.14 });
      const mesh = new InstancedMesh(geometry, material, Math.max(1, g.count));
      mesh.count = g.count;
      for (let k = 0; k < g.count; k++) {
        m.makeTranslation(g.positions[k * 3] ?? 0, g.positions[k * 3 + 1] ?? 0, g.positions[k * 3 + 2] ?? 0);
        mesh.setMatrixAt(k, m);
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.frustumCulled = false;
      return { key: g.stateId, mesh, geometry, material };
    });
  }, [layout]);

  const current = useMemo(() => {
    const p = layout.current;
    if (!p) return null;
    const g = layout.currentGroup;
    const geometry = glyphGeometry(g ? g.glyph : "circle", POINT_R * 1.9);
    const hex = g ? regimeHex(g.colorIndex) : color.text;
    const material = new MeshLambertMaterial({ color: hex, emissive: hex, emissiveIntensity: 0.25 });
    const ring = new RingGeometry(POINT_R * 3.3, POINT_R * 4.1, 48);
    const ringMaterial = new MeshBasicMaterial({ color: color.text, transparent: true, opacity: 0.95, side: DoubleSide, depthTest: false });
    const floorY = -REGIME_SIZE.y / 2;
    const drop = lineGeometry(Float32Array.from([p[0], p[1], p[2], p[0], floorY, p[2]]));
    const dropMaterial = new LineDashedMaterial({ color: color.text, dashSize: 0.06, gapSize: 0.05, transparent: true, opacity: 0.7 });
    const dropLine = new Line(drop, dropMaterial);
    dropLine.computeLineDistances();
    return { position: p, geometry, material, ring, ringMaterial, drop, dropMaterial, dropLine };
  }, [layout]);

  const lines = useMemo(
    () => ({
      grid: lineGeometry(regimeGridLines(layout)),
      axes: lineGeometry(regimeAxisLines(layout)),
      gridMaterial: new LineBasicMaterial({ color: color.grid, transparent: true, opacity: 0.4, depthWrite: false }),
      axisMaterial: new LineBasicMaterial({ color: color.axis }),
    }),
    [layout],
  );

  useEffect(
    () => () => {
      for (const g of groups) {
        g.mesh.dispose();
        g.geometry.dispose();
        g.material.dispose();
      }
    },
    [groups],
  );
  useEffect(
    () => () => {
      if (!current) return;
      current.geometry.dispose();
      current.material.dispose();
      current.ring.dispose();
      current.ringMaterial.dispose();
      current.drop.dispose();
      current.dropMaterial.dispose();
    },
    [current],
  );
  useEffect(
    () => () => {
      lines.grid.dispose();
      lines.axes.dispose();
      lines.gridMaterial.dispose();
      lines.axisMaterial.dispose();
    },
    [lines],
  );

  // The ring always faces the camera; it breathes slowly only while motion runs.
  const ringRef = useRef<Mesh>(null);
  const clock = useRef(0);
  useFrame((state, delta) => {
    const ring = ringRef.current;
    if (!ring || !current) return;
    ring.quaternion.copy(state.camera.quaternion);
    if (animate) {
      clock.current += Math.min(delta, 0.1);
      const phase = 0.5 - 0.5 * Math.cos((2 * Math.PI * clock.current) / PULSE_S);
      ring.scale.setScalar(1 + 0.14 * phase);
      current.ringMaterial.opacity = 0.95 - 0.4 * phase;
    } else if (ring.scale.x !== 1) {
      ring.scale.setScalar(1);
      current.ringMaterial.opacity = 0.95;
    }
  });

  return (
    <group>
      <lineSegments geometry={lines.grid} material={lines.gridMaterial} />
      <lineSegments geometry={lines.axes} material={lines.axisMaterial} />
      {groups.map((g) => (
        <primitive key={g.key} object={g.mesh} />
      ))}
      {current ? (
        <>
          <primitive object={current.dropLine} />
          <mesh position={current.position} geometry={current.geometry} material={current.material} />
          <mesh ref={ringRef} position={current.position} geometry={current.ring} material={current.ringMaterial} renderOrder={10} />
        </>
      ) : null}
    </group>
  );
}

function regimeLabels(scene: RegimeSpaceScene, layout: RegimeLayout): LabelSpec[] {
  const { x: X, y: Y, z: Z } = REGIME_SIZE;
  // Full axis names from the payload; narrow stages show a one-word name (the caption has the rest).
  const axis = (key: string, short: string): ReactNode => (
    <>
      <span className="scene-label__full">{scene.axes.find((a) => a.key === key)?.label ?? short}</span>
      <span className="scene-label__short">{short}</span>
    </>
  );
  const labels: LabelSpec[] = [];
  const minor = (count: number, i: number): boolean => count > 4 && i % 2 === 1;
  layout.ticks.x.forEach((t, i, all) => {
    labels.push({ id: `x${i}`, position: [t.pos, -Y / 2, Z / 2 + 0.06], content: t.label, align: "center", valign: "top", minor: minor(all.length, i) });
  });
  // Axis titles sit a line below (x, z) or above (y) their tick labels, never on the same line.
  // The x title starts at the left end of its axis so it stays clear of the drawdown title,
  // which hangs below the front end of the drawdown axis on the right.
  labels.push({ id: "x-title", position: [-X / 2, -Y / 2, Z / 2 + 0.06], content: axis("x", "Volatility"), align: "left", valign: "top", offset: [0, 26], variant: "title" });
  layout.ticks.y.forEach((t, i, all) => {
    labels.push({ id: `y${i}`, position: [-X / 2 - 0.06, t.pos, -Z / 2], content: t.label, align: "right", valign: "middle", minor: minor(all.length, i) });
  });
  labels.push({ id: "y-title", position: [-X / 2, Y / 2, -Z / 2], content: axis("y", "Momentum"), align: "left", valign: "bottom", offset: [-36, -12], variant: "title" });
  layout.ticks.z.forEach((t, i, all) => {
    labels.push({ id: `z${i}`, position: [X / 2 + 0.06, -Y / 2, t.pos], content: t.label, align: "left", valign: "middle", minor: minor(all.length, i) });
  });
  labels.push({ id: "z-title", position: [X / 2 + 0.06, -Y / 2, Z / 2], content: axis("z", "Drawdown"), align: "left", valign: "top", offset: [6, 26], variant: "title" });
  if (layout.current) {
    const [x, y, z] = layout.current;
    labels.push({ id: "current", position: [x, y + POINT_R * 4.6, z], content: "Last session", align: "center", valign: "bottom", offset: [0, -4], variant: "note" });
  }
  return labels;
}

function RegimeLegend({ scene }: { scene: RegimeSpaceScene }) {
  const cur = scene.current;
  const curState = scene.states.find((s) => s.state_id === cur.state_id);
  return (
    <>
      <p className="scene-legend__title">
        States, causal sessions <ProvenanceMark kind={scene.provenance} />
      </p>
      <ul className="scene-legend__list">
        {scene.states.map((s) => (
          <li key={s.state_id} className="scene-legend__item">
            <RegimeGlyph glyph={s.glyph} colorIndex={s.color_index} />
            <span className="scene-legend__id">S{s.state_id}</span>
            <span className="scene-legend__long scene-legend__name">{s.label}</span>
            <span className="scene-legend__figure">{fmtInt(s.n)}</span>
          </li>
        ))}
      </ul>
      {cur.state_id && cur.x !== null ? (
        <p className="scene-legend__row">
          <span className="scene-ring" />
          <span>
            Last session, S{cur.state_id}
            {curState ? <span className="scene-legend__long"> ({curState.label})</span> : null}
            <span className="scene-legend__long">: membership probability {fmtFractionPct(cur.probability, 1)} within the fitted mixture</span>
          </span>
        </p>
      ) : (
        <p className="scene-legend__row">No last-session assignment</p>
      )}
    </>
  );
}

export function RegimeStage({ data, ...common }: StageCommonProps & { data: RegimeSpaceScene }) {
  const layout = useMemo(() => regimeLayout(data), [data]);
  const labels = useMemo(() => regimeLabels(data, layout), [data, layout]);
  const view = useMemo<ViewSpec>(
    () => ({
      yaw0: REGIME_VIEW.yaw0,
      pitch0: REGIME_VIEW.pitch0,
      swayAmp: REGIME_VIEW.swayAmp,
      periodS: motionTokens.orbitPeriodS,
      fov: REGIME_VIEW.fov,
      bounds: padBounds(layout.bounds, REGIME_VIEW.boundsPad),
    }),
    [layout],
  );
  return (
    <SceneFrame
      {...common}
      alt={common.alt ?? data.alt}
      view={view}
      labels={labels}
      labelPad={REGIME_VIEW.labelPad}
      labelPadCompact={REGIME_VIEW.labelPadCompact}
      legend={<RegimeLegend scene={data} />}
      legendPlacement="side"
    >
      <RegimeMeshes layout={layout} animate={common.active && !common.reducedMotion && !common.paused} />
    </SceneFrame>
  );
}
