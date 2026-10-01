/**
 * Camera rig for the hero scenes: frames the data box in the part of the canvas that labels do not
 * need, sways slowly around the default view, follows the toolbar and drag commands with damping,
 * and adds a small pointer parallax.
 *
 * - Orbit: yaw = yaw0 + A sin(2 pi t / T) with T = tokens.motion.orbit_period_s. The angular
 *   velocity is a cosine, so the camera eases in and out at the ends of each swing; the default
 *   (best) view is the centre of the swing, and time keeps running left to right.
 * - Framing (fitCamera in mapping.ts): for the current view direction the camera is placed so the
 *   projected box fills the safe rectangle (canvas minus label room) on its binding axis, with
 *   FRAME_FILL breathing room, and is centred on the other axis. The fit follows the orbit, so
 *   the box stays whole, centred and as large as the stage allows at every angle; the target and
 *   the distance ease towards each new fit, so the change is continuous.
 * - Label room turns with the scene (orientedInsets): labels hanging off the left of the box in
 *   the front view are on the right when the camera is behind it.
 * - Parallax: at most 2.5 deg yaw and 1.5 deg pitch, fine pointers only, motion allowed only.
 * - Reduced motion: no orbit, no parallax, no easing (button presses jump), a static camera.
 * - No per-frame allocations: plain numbers in a memoised state object, a reused fit result.
 */
import { useEffect, useMemo } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Fog, type PerspectiveCamera } from "three";
import { PITCH_MAX, PITCH_MIN, type SceneControls } from "./controls";
import { boundsRadius, fitCamera, orientedInsets, safeProjection, type Bounds, type CameraFit, type Insets } from "./mapping";

export interface ViewSpec {
  /** Default yaw (radians, 0 = camera in front on +z, positive = to the right). */
  yaw0: number;
  /** Default pitch (elevation, radians). */
  pitch0: number;
  /** Half-amplitude of the slow orbit (radians). */
  swayAmp: number;
  /** Seconds per full swing. */
  periodS: number;
  /** Vertical field of view of the virtual full image (degrees). */
  fov: number;
  /** Box that must stay in view (data plus room for the label anchors). */
  bounds: Bounds;
}

/** Label room measured by SceneFrame (px, front view), with a version bumped on every change. */
export interface FrameInsets {
  insets: Insets;
  version: number;
}

const DEG = Math.PI / 180;
const PARALLAX_YAW = 2.5 * DEG;
const PARALLAX_PITCH = 1.5 * DEG;
/** Refit when the framed yaw or pitch moved more than this (radians). */
const REFIT_STEP = 1e-4;
/** Re-project when the turned label room moved more than this (px). */
const INSET_STEP = 0.25;

const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);

export interface CameraRigProps {
  view: ViewSpec;
  controls: SceneControls;
  frame: FrameInsets;
  /** Motion allowed, on screen and not paused: orbit and parallax run. */
  animate: boolean;
  reducedMotion: boolean;
}

export function CameraRig({ view, controls, frame, animate, reducedMotion }: CameraRigProps) {
  const camera = useThree((s) => s.camera) as PerspectiveCamera;
  const size = useThree((s) => s.size);
  const invalidate = useThree((s) => s.invalidate);
  const scene = useThree((s) => s.scene);

  const st = useMemo(
    () => ({
      yaw: controls.yaw,
      pitch: controls.pitch,
      parYaw: 0,
      parPitch: 0,
      clock: 0,
      // eased camera: look-at point and distance, and their goals from the latest fit
      tx: 0,
      ty: 0,
      tz: 0,
      dist: 0,
      fit: { target: [0, 0, 0], distance: 0, near: 0, far: 0 } as CameraFit,
      // projection fitted for this canvas size, label room (turned) and view
      projW: 0,
      projH: 0,
      projVersion: -1,
      projView: null as ViewSpec | null,
      insLeft: Number.NaN,
      tanX: 1,
      tanY: 1,
      // fit made for this yaw and pitch
      fitYaw: Number.NaN,
      fitPitch: Number.NaN,
      radius: 1,
      resetSeq: controls.resetSeq,
    }),
    [controls],
  );

  useEffect(() => {
    controls.wake = () => invalidate();
    invalidate();
    return () => {
      controls.wake = () => undefined;
    };
  }, [controls, invalidate]);

  // A new frame whenever the loop mode changes (e.g. resumed, or motion turned off).
  useEffect(() => {
    invalidate();
  }, [animate, reducedMotion, invalidate]);

  useFrame((_, delta) => {
    const w = size.width;
    const h = size.height;
    if (w < 2 || h < 2) return;
    const dt = Math.min(Math.max(delta, 0), 0.1);

    // Reset: fold the current orbit angle into the user yaw, then ease everything home.
    if (st.resetSeq !== controls.resetSeq) {
      st.resetSeq = controls.resetSeq;
      if (!reducedMotion) st.yaw += view.swayAmp * Math.sin((2 * Math.PI * st.clock) / view.periodS);
      st.clock = 0;
    }
    if (animate && !controls.dragging) st.clock += dt;
    const sway = reducedMotion ? 0 : view.swayAmp * Math.sin((2 * Math.PI * st.clock) / view.periodS);

    const k = reducedMotion ? 1 : 1 - Math.exp(-dt * 6);
    st.yaw += (controls.yaw - st.yaw) * k;
    st.pitch += (controls.pitch - st.pitch) * k;
    const kp = reducedMotion ? 1 : 1 - Math.exp(-dt * 3);
    const parYawTarget = animate ? -controls.pointerX * PARALLAX_YAW : 0;
    const parPitchTarget = animate ? controls.pointerY * PARALLAX_PITCH : 0;
    st.parYaw += (parYawTarget - st.parYaw) * kp;
    st.parPitch += (parPitchTarget - st.parPitch) * kp;

    const basePitch = clamp(view.pitch0 + st.pitch, PITCH_MIN, PITCH_MAX);
    const frameYaw = view.yaw0 + st.yaw + sway;

    // Projection: an off-axis frustum centred on the safe area (canvas minus the turned label room).
    const pad = frame.insets;
    const insLeft = pad.left + (pad.right - pad.left) * ((1 - Math.cos(frameYaw)) / 2); // = orientedInsets().left
    let refit = false;
    if (
      st.projW !== w ||
      st.projH !== h ||
      st.projVersion !== frame.version ||
      st.projView !== view ||
      !(Math.abs(insLeft - st.insLeft) < INSET_STEP)
    ) {
      const p = safeProjection(w, h, orientedInsets(pad, frameYaw), view.fov);
      camera.fov = view.fov;
      camera.aspect = p.fullWidth / p.fullHeight;
      camera.setViewOffset(p.fullWidth, p.fullHeight, p.offsetX, p.offsetY, w, h);
      st.tanX = p.tanX;
      st.tanY = p.tanY;
      st.radius = boundsRadius(view.bounds);
      if (st.projView !== view) st.dist = 0; // new data: frame it at once
      st.projW = w;
      st.projH = h;
      st.projVersion = frame.version;
      st.projView = view;
      st.insLeft = insLeft;
      refit = true;
    }

    // Fit for the current direction (without the parallax: FRAME_FILL leaves room for it).
    if (refit || !(Math.abs(frameYaw - st.fitYaw) < REFIT_STEP) || !(Math.abs(basePitch - st.fitPitch) < REFIT_STEP)) {
      const fit = fitCamera(view.bounds, frameYaw, basePitch, st.tanX, st.tanY, undefined, st.fit);
      st.fitYaw = frameYaw;
      st.fitPitch = basePitch;
      if (st.dist === 0 || reducedMotion) {
        st.dist = fit.distance;
        st.tx = fit.target[0];
        st.ty = fit.target[1];
        st.tz = fit.target[2];
      }
      camera.near = Math.max(0.05, fit.near * 0.5);
      camera.far = fit.far * 1.6 + st.radius;
      camera.updateProjectionMatrix();
    }
    const kd = reducedMotion ? 1 : 1 - Math.exp(-dt * 8);
    const goal = st.fit.target;
    st.dist += (st.fit.distance - st.dist) * kd;
    st.tx += (goal[0] - st.tx) * kd;
    st.ty += (goal[1] - st.ty) * kd;
    st.tz += (goal[2] - st.tz) * kd;

    const yaw = frameYaw + st.parYaw;
    const pitch = clamp(basePitch + st.parPitch, PITCH_MIN, PITCH_MAX);
    const cp = Math.cos(pitch);
    camera.position.set(st.tx + st.dist * Math.sin(yaw) * cp, st.ty + st.dist * Math.sin(pitch), st.tz + st.dist * Math.cos(yaw) * cp);
    camera.lookAt(st.tx, st.ty, st.tz);
    camera.updateMatrixWorld();

    // Subtle depth fog: the far side of the box fades by about a fifth towards the canvas colour.
    const fog = scene.fog;
    if (fog instanceof Fog) {
      fog.near = st.dist - st.radius * 0.3;
      fog.far = st.dist + st.radius * 4;
    }

    if (!animate) {
      const moving =
        Math.abs(controls.yaw - st.yaw) > 1e-4 ||
        Math.abs(controls.pitch - st.pitch) > 1e-4 ||
        Math.abs(st.fit.distance - st.dist) > 1e-3 ||
        Math.abs(goal[0] - st.tx) + Math.abs(goal[1] - st.ty) + Math.abs(goal[2] - st.tz) > 1e-3 ||
        Math.abs(st.parYaw) > 1e-4 ||
        Math.abs(st.parPitch) > 1e-4;
      if (moving) invalidate();
    }
  }, -1);

  return null;
}
