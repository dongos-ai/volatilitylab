/**
 * DOM labels anchored to 3D points (tick labels, axis titles, notes such as the forecast).
 *
 * Why not drei <Html>: it mounts one React root per label, allocates on every frame and stacks
 * labels with z-indexes in the millions (above the app's sticky header). Here one ordinary React
 * list renders every label in the page's own tree, and a single projector inside the canvas
 * writes `transform: translate3d(...)` to each label only when the camera or the canvas size
 * changed. Labels are plain HTML: legible text tokens, tabular figures, never colour alone.
 *
 * Two placements:
 * - ticks: CSS aligns the box to the anchor (`scene-label__box--{align}-{valign}`);
 * - titles and notes ("kept inside"): the projector measures the box once, places it from the
 *   anchor plus a pixel offset, mirrors it to the other side of the anchor when it would run off
 *   the stage on its side, and clamps it inside the stage, so it stays readable at every angle.
 */
import { useEffect, useMemo, useRef, type ReactNode } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Vector3 } from "three";
import { placeInside, type LabelAlign, type LabelValign, type Vec3 } from "./mapping";

export type { LabelAlign, LabelValign };

export interface LabelSpec {
  id: string;
  position: Vec3;
  content: ReactNode;
  /** Horizontal edge of the label at the anchor ("right" = the label ends at the anchor). */
  align?: LabelAlign;
  /** Vertical edge of the label at the anchor ("bottom" = the label sits above the anchor). */
  valign?: LabelValign;
  /** "tick" (small, muted), "title" (axis title), "note" (boxed note). */
  variant?: "tick" | "title" | "note";
  /** Hidden on compact stages (every other tick). */
  minor?: boolean;
  /**
   * Pixel offset from the projected anchor before aligning, for labels kept inside (titles and
   * notes): e.g. [-36, -12] puts an axis title a line above the top tick, over the tick column.
   */
  offset?: [number, number];
  /** Keep the whole label inside the stage (default: titles and notes). */
  keepInside?: boolean;
  /** Extra class on the label element (e.g. "scene-label--forecast"). */
  className?: string;
}

export type LabelRegistry = Map<string, HTMLElement>;

const keptInside = (l: LabelSpec): boolean => l.keepInside ?? (l.variant === "title" || l.variant === "note");

export function LabelLayer({ labels, registry }: { labels: LabelSpec[]; registry: LabelRegistry }) {
  return (
    <div className="scene-labels" aria-hidden="true">
      {labels.map((l) => (
        <div
          key={l.id}
          ref={(el) => {
            if (el) registry.set(l.id, el);
            else registry.delete(l.id);
          }}
          className={["scene-label", `scene-label--${l.variant ?? "tick"}`, l.minor ? "scene-label--minor" : "", l.className ?? ""].filter(Boolean).join(" ")}
        >
          <div className={`scene-label__box scene-label__box--${keptInside(l) ? "free" : `${l.align ?? "center"}-${l.valign ?? "middle"}`}`}>
            {l.content}
          </div>
        </div>
      ))}
    </div>
  );
}

/**
 * Inside <Canvas>: projects each label anchor with the current camera and moves its element.
 * Runs after the camera rig (priority 0 vs the rig's -1) and skips frames where nothing moved.
 */
export function LabelProjector({ labels, registry }: { labels: LabelSpec[]; registry: LabelRegistry }) {
  const camera = useThree((s) => s.camera);
  const size = useThree((s) => s.size);
  const invalidate = useThree((s) => s.invalidate);
  const v = useMemo(() => new Vector3(), []);
  const last = useMemo(() => new Float64Array(34), []);
  const stale = useRef(true);
  const retries = useRef(0);
  /** Measured box sizes of the labels kept inside (cleared when labels, size or fonts change). */
  const sizes = useMemo(() => new Map<string, [number, number]>(), []);

  useEffect(() => {
    stale.current = true;
    retries.current = 0;
    sizes.clear();
    invalidate();
  }, [labels, invalidate, sizes]);

  // Web fonts can finish loading after the first placement: measure again then.
  useEffect(() => {
    let live = true;
    const fonts = typeof document !== "undefined" ? document.fonts : undefined;
    fonts?.ready.then(() => {
      if (!live) return;
      sizes.clear();
      stale.current = true;
      invalidate();
    });
    return () => {
      live = false;
    };
  }, [sizes, invalidate]);

  useFrame(() => {
    const mw = camera.matrixWorld.elements;
    const pm = camera.projectionMatrix.elements;
    const resized = last[32] !== size.width || last[33] !== size.height;
    let same = !stale.current && !resized;
    for (let i = 0; same && i < 16; i++) same = last[i] === mw[i] && last[16 + i] === pm[i];
    if (same) return;
    if (resized) sizes.clear(); // container queries may have changed what the labels show
    for (let i = 0; i < 16; i++) {
      last[i] = mw[i] ?? 0;
      last[16 + i] = pm[i] ?? 0;
    }
    last[32] = size.width;
    last[33] = size.height;
    stale.current = false;

    // Measure first (all reads before any write, so layout is flushed at most once).
    for (let k = 0; k < labels.length; k++) {
      const spec = labels[k];
      if (!spec || !keptInside(spec) || sizes.has(spec.id)) continue;
      const box = registry.get(spec.id)?.firstElementChild as HTMLElement | null | undefined;
      if (box) sizes.set(spec.id, [box.offsetWidth, box.offsetHeight]);
    }

    for (let k = 0; k < labels.length; k++) {
      const spec = labels[k];
      if (!spec) continue;
      const el = registry.get(spec.id);
      if (!el) {
        stale.current = true; // not mounted yet: try again next frame
        continue;
      }
      v.set(spec.position[0], spec.position[1], spec.position[2]).project(camera);
      if (v.z > 1 || v.z < -1) {
        el.style.visibility = "hidden";
        continue;
      }
      let x = (v.x * 0.5 + 0.5) * size.width;
      let y = (-v.y * 0.5 + 0.5) * size.height;
      if (keptInside(spec)) {
        const box = sizes.get(spec.id);
        if (!box) {
          stale.current = true;
          continue;
        }
        [x, y] = placeInside([x, y], box, [size.width, size.height], spec.align ?? "center", spec.valign ?? "middle", spec.offset);
      }
      el.style.transform = `translate3d(${x.toFixed(1)}px,${y.toFixed(1)}px,0)`;
      el.style.visibility = "";
      if (!el.hasAttribute("data-placed")) el.setAttribute("data-placed", "");
    }
    // A label element that was not mounted yet: ask for a few more frames (on-demand loop).
    if (stale.current && retries.current < 10) {
      retries.current += 1;
      invalidate();
    }
  });
  return null;
}
