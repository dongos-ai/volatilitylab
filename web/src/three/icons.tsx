/**
 * Toolbar icons the shared Icon set does not have (rotate, recentre, pause, play). Same style as
 * components/Icon: 16 px, currentColor strokes, decorative (the button text names the action).
 */
import type { ReactElement } from "react";

export type SceneIconName = "rotate-left" | "rotate-right" | "recenter" | "pause" | "play";

const PATHS: Record<SceneIconName, ReactElement> = {
  "rotate-left": (
    <>
      <path d="M2.5 3v3.5H6" />
      <path d="M3.1 10a5.25 5.25 0 1 0 .6-4.9L2.5 6.5" />
    </>
  ),
  "rotate-right": (
    <>
      <path d="M13.5 3v3.5H10" />
      <path d="M12.9 10a5.25 5.25 0 1 1-.6-4.9l1.2 1.4" />
    </>
  ),
  recenter: (
    <>
      <circle cx="8" cy="8" r="5" />
      <circle cx="8" cy="8" r="1.5" />
      <path d="M8 1v2M8 13v2M1 8h2M13 8h2" />
    </>
  ),
  pause: <path d="M5.75 3.5v9M10.25 3.5v9" />,
  play: <path d="M5 3.25v9.5L12.5 8z" />,
};

export function SceneIcon({ name, size = 16 }: { name: SceneIconName; size?: number }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {PATHS[name]}
    </svg>
  );
}
