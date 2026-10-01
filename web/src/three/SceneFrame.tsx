/**
 * The 3D stage shared by both scenes: an r3f <Canvas> with the house lighting and fog, the camera
 * rig and the DOM label layer in the view box (role="img", labelled by the scene's text
 * alternative), and the legend in its own box beside or below the view, never over the data.
 *
 * Legend: "below" is a band under the view; "side" is a right-hand column on stages at least
 * 640 px wide (a band below on narrower ones). The camera frames the data in the whole view box
 * minus the room its labels need (`labelPad`, turned with the scene; `labelPadCompact` on views
 * narrower than COMPACT_WIDTH).
 *
 * Loop: "always" only while on screen, motion is allowed and the user has not paused it;
 * "demand" (a frame per change) when paused or under reduced motion; "never" off screen or in a
 * hidden tab. A change of loop mode asks for one frame (r3f does not draw on its own when the loop
 * comes back from "never", e.g. after a resize while off screen). Pixel ratio is clamped to [1, 1.75].
 *
 * Input: drag to turn the scene (mouse, pen, or a horizontal swipe on touch screens; vertical
 * swipes and the mouse wheel always scroll the page: `touch-action: pan-y`, no wheel handler).
 * The toolbar buttons in SceneHero do the same for keyboard users.
 */
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { Canvas, useThree, type RootState } from "@react-three/fiber";
import { FINE_POINTER_QUERY, useMediaQuery } from "../lib/useMediaQuery";
import { color } from "../tokens";
import { CameraRig, type FrameInsets, type ViewSpec } from "./CameraRig";
import { PITCH_MAX, PITCH_MIN, type SceneControls } from "./controls";
import { LabelLayer, LabelProjector, type LabelRegistry, type LabelSpec } from "./labels";
import { COMPACT_WIDTH, type Insets } from "./mapping";

export { COMPACT_WIDTH };

export interface StageCommonProps {
  active: boolean;
  reducedMotion: boolean;
  paused: boolean;
  controls: SceneControls;
  height: number;
  onContextLost?: () => void;
  /** Text alternative of the stage; defaults to the scene payload's `alt`. */
  alt?: string;
}

export interface SceneFrameProps extends Omit<StageCommonProps, "alt"> {
  /** Text alternative of the view box (role="img"). */
  alt: string;
  view: ViewSpec;
  labels: LabelSpec[];
  /** Pixels kept free around the data for anchored labels, front view. */
  labelPad: Insets;
  /** The same below COMPACT_WIDTH px (narrow stages hide minor labels and units). */
  labelPadCompact?: Insets;
  legend?: ReactNode;
  /** "below": a band under the view; "side": a right-hand column on wide stages, a band on narrow ones. */
  legendPlacement?: "below" | "side";
  children: ReactNode;
}

const DRAG_YAW = 0.006; // radians per px
const DRAG_PITCH = 0.004;
const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);

function sameInsets(a: Insets, b: Insets): boolean {
  return a.top === b.top && a.right === b.right && a.bottom === b.bottom && a.left === b.left;
}

/** One frame whenever the loop mode changes (r3f ignores invalidate() while it is "never"). */
function LoopKick({ frameloop }: { frameloop: string }) {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    invalidate();
  }, [frameloop, invalidate]);
  return null;
}

export function SceneFrame({
  active,
  reducedMotion,
  paused,
  controls,
  height,
  onContextLost,
  alt,
  view,
  labels,
  labelPad,
  labelPadCompact,
  legend,
  legendPlacement = "below",
  children,
}: SceneFrameProps) {
  const viewRef = useRef<HTMLDivElement>(null);
  const registry = useMemo<LabelRegistry>(() => new Map(), []);
  const frame = useMemo<FrameInsets>(() => ({ insets: { ...labelPad }, version: 0 }), [labelPad]);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);
  const finePointer = useMediaQuery(FINE_POINTER_QUERY);
  const animate = active && !reducedMotion && !paused;
  const frameloop = !active ? "never" : animate ? "always" : "demand";

  // Label room: the compact set on narrow views (the same threshold as the CSS container queries).
  useLayoutEffect(() => {
    const box = viewRef.current;
    if (!box) return;
    const measure = (): void => {
      const width = box.getBoundingClientRect().width;
      const next: Insets = { ...(width > 0 && width < COMPACT_WIDTH && labelPadCompact ? labelPadCompact : labelPad) };
      if (!sameInsets(next, frame.insets)) {
        frame.insets = next;
        frame.version += 1;
        controls.wake();
      }
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(box);
    return () => ro.disconnect();
  }, [frame, labelPad, labelPadCompact, controls]);

  useEffect(
    () => () => {
      controls.dragging = false;
      controls.pointerX = 0;
      controls.pointerY = 0;
    },
    [controls],
  );

  // r3f releases the context itself when the canvas unmounts (forceContextLoss): that is not a
  // loss to report. This layout cleanup runs before the child canvas is torn down.
  const disposing = useRef(false);
  useLayoutEffect(() => {
    disposing.current = false;
    return () => {
      disposing.current = true;
    };
  }, []);

  const onCreated = useCallback(
    (state: RootState) => {
      const canvas = state.gl.domElement;
      canvas.addEventListener(
        "webglcontextlost",
        (event) => {
          if (disposing.current) return;
          event.preventDefault();
          onContextLost?.();
        },
        { once: true },
      );
    },
    [onContextLost],
  );

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    drag.current = { id: e.pointerId, x: e.clientX, y: e.clientY };
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Capture is best effort (e.g. the pointer already went away).
    }
    controls.dragging = true;
    e.currentTarget.setAttribute("data-dragging", "");
  };

  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const d = drag.current;
    if (d && d.id === e.pointerId) {
      const dx = e.clientX - d.x;
      const dy = e.clientY - d.y;
      d.x = e.clientX;
      d.y = e.clientY;
      // Grab semantics: dragging right turns the scene right (the camera moves left).
      controls.yaw -= dx * DRAG_YAW;
      controls.pitch = clamp(controls.pitch + dy * DRAG_PITCH, PITCH_MIN - view.pitch0, PITCH_MAX - view.pitch0);
      controls.wake();
      return;
    }
    if (!animate || !finePointer || e.pointerType !== "mouse") return;
    const r = e.currentTarget.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    controls.pointerX = clamp(((e.clientX - r.left) / r.width) * 2 - 1, -1, 1);
    controls.pointerY = clamp(((e.clientY - r.top) / r.height) * 2 - 1, -1, 1);
  };

  const endDrag = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (drag.current?.id !== e.pointerId) return;
    drag.current = null;
    controls.dragging = false;
    e.currentTarget.removeAttribute("data-dragging");
    controls.wake();
  };

  const onPointerLeave = (): void => {
    controls.pointerX = 0;
    controls.pointerY = 0;
  };

  return (
    <div className={`scene-frame scene-frame--${legendPlacement}`} style={{ height }}>
      <div
        ref={viewRef}
        className="scene-frame__view"
        role="img"
        aria-label={alt}
        data-grab={finePointer || undefined}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onPointerLeave={onPointerLeave}
      >
        <Canvas
          className="scene-frame__canvas"
          frameloop={frameloop}
          dpr={[1, 1.75]}
          flat
          gl={{ antialias: true, alpha: false, powerPreference: "default" }}
          camera={{ manual: true, fov: view.fov, near: 0.1, far: 200, position: [0, 4, 14] }}
          onCreated={onCreated}
          aria-hidden="true"
        >
          <color attach="background" args={[color.bg]} />
          <fog attach="fog" args={[color.bg, 10, 40]} />
          <hemisphereLight args={[color.text, color.surface, 1.5]} />
          <directionalLight position={[5, 9, 7]} intensity={2.1} />
          <directionalLight position={[-6, 3, -5]} intensity={0.45} />
          <LoopKick frameloop={frameloop} />
          <CameraRig view={view} controls={controls} frame={frame} animate={animate} reducedMotion={reducedMotion} />
          {children}
          <LabelProjector labels={labels} registry={registry} />
        </Canvas>
        <LabelLayer labels={labels} registry={registry} />
      </div>
      {legend ? (
        <div className={`scene-legend scene-legend--${legendPlacement}`} aria-hidden="true">
          {legend}
        </div>
      ) : null}
    </div>
  );
}
