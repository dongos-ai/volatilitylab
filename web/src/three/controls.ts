/**
 * Mutable camera commands shared by the toolbar (SceneHero, main bundle) and the camera rig
 * (lazy three.js chunk). A plain object in a ref: writing to it never re-renders React; the rig
 * reads it every frame and `wake()` asks for a frame when the loop is on demand.
 */
export interface SceneControls {
  /** User yaw offset target (radians, positive = camera moves to the right of the scene). */
  yaw: number;
  /** User pitch offset target (radians, positive = camera moves up). */
  pitch: number;
  /** Incremented by "Reset view": the rig folds the current orbit angle in and eases home. */
  resetSeq: number;
  /** Pointer position over the stage, -1..1 (0 when the pointer is away): drives the parallax. */
  pointerX: number;
  pointerY: number;
  /** True while the user drags the stage (the automatic orbit holds still meanwhile). */
  dragging: boolean;
  /** Request a frame (set by the rig to r3f's invalidate; a no-op before the scene loads). */
  wake: () => void;
}

export const ROTATE_STEP = Math.PI / 6; // 30 degrees per "Rotate" press
export const PITCH_MIN = (6 * Math.PI) / 180;
export const PITCH_MAX = (75 * Math.PI) / 180;

export function createSceneControls(): SceneControls {
  return { yaw: 0, pitch: 0, resetSeq: 0, pointerX: 0, pointerY: 0, dragging: false, wake: () => undefined };
}

export function rotateBy(c: SceneControls, radians: number): void {
  c.yaw += radians;
  c.wake();
}

export function resetView(c: SceneControls): void {
  c.yaw = 0;
  c.pitch = 0;
  c.resetSeq += 1;
  c.wake();
}
