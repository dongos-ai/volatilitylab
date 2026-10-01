/**
 * Inline SVG icons (no icon font, no emoji). 16 px grid, 1.5 px strokes, `currentColor`.
 * Icons are decorative (aria-hidden) unless `title` is given; meaning must also be in text.
 */
import type { ReactNode, SVGProps } from "react";

export type IconName =
  | "info"
  | "warning"
  | "error"
  | "success"
  | "up"
  | "down"
  | "flat"
  | "check"
  | "cross"
  | "chevron-down"
  | "chevron-right"
  | "close"
  | "external"
  | "download"
  | "sliders"
  | "refresh"
  | "retrain"
  | "play"
  | "search"
  | "help"
  | "clock"
  | "database"
  | "sort"
  | "sort-asc"
  | "sort-desc"
  | "cube"
  | "table"
  | "tier-full"
  | "tier-short"
  | "tier-basic"
  | "unavailable";

/**
 * Tier glyphs: three bars of rising height, filled 3 / 2 / 1 (full / short-history / basic), so
 * the depth of the analysis reads from the shape, not only from colour. Always paired with text.
 */
function tierBars(filled: 1 | 2 | 3): ReactNode {
  const bars: [number, number][] = [
    [2.5, 9.5],
    [6.5, 6],
    [10.5, 2.5],
  ];
  return (
    <>
      {bars.map(([x, y], i) => (
        <rect
          key={i}
          x={x}
          y={y}
          width="3"
          height={13.5 - y}
          rx="0.75"
          fill={i < filled ? "currentColor" : "none"}
          strokeWidth={i < filled ? 0 : 1.25}
        />
      ))}
    </>
  );
}

const PATHS: Record<IconName, ReactNode> = {
  info: (
    <>
      <circle cx="8" cy="8" r="6.25" />
      <path d="M8 7.25v4" />
      <circle cx="8" cy="4.9" r="0.4" fill="currentColor" stroke="none" />
    </>
  ),
  warning: (
    <>
      <path d="M8 1.9 14.6 13.6H1.4Z" strokeLinejoin="round" />
      <path d="M8 6.2v3.6" />
      <circle cx="8" cy="11.6" r="0.4" fill="currentColor" stroke="none" />
    </>
  ),
  error: (
    <>
      <path d="M5.3 1.75h5.4l3.55 3.55v5.4l-3.55 3.55H5.3L1.75 10.7V5.3Z" strokeLinejoin="round" />
      <path d="m5.75 5.75 4.5 4.5m0-4.5-4.5 4.5" />
    </>
  ),
  success: (
    <>
      <circle cx="8" cy="8" r="6.25" />
      <path d="m5.2 8.2 1.9 1.9 3.8-4" />
    </>
  ),
  up: <path d="M8 3.2 13 11.8H3Z" fill="currentColor" stroke="none" />,
  down: <path d="M8 12.8 3 4.2h10Z" fill="currentColor" stroke="none" />,
  flat: <path d="M3.5 8h9" />,
  check: <path d="m3.5 8.4 2.9 2.9 6.1-6.6" />,
  cross: <path d="m4 4 8 8m0-8-8 8" />,
  "chevron-down": <path d="m4 6 4 4 4-4" />,
  "chevron-right": <path d="m6 4 4 4-4 4" />,
  close: <path d="m3.5 3.5 9 9m0-9-9 9" />,
  external: (
    <>
      <path d="M9.5 2.5h4v4" />
      <path d="M13.5 2.5 7.5 8.5" />
      <path d="M11.5 9.5v3.25a.75.75 0 0 1-.75.75h-7.5a.75.75 0 0 1-.75-.75v-7.5a.75.75 0 0 1 .75-.75H6.5" />
    </>
  ),
  download: (
    <>
      <path d="M8 2.5v8" />
      <path d="m4.75 7.5 3.25 3.25 3.25-3.25" />
      <path d="M2.75 13.25h10.5" />
    </>
  ),
  sliders: (
    <>
      <path d="M2.5 4.5h6m3 0h2M2.5 11.5h2m3 0h6" />
      <circle cx="10" cy="4.5" r="1.5" />
      <circle cx="6" cy="11.5" r="1.5" />
    </>
  ),
  refresh: (
    <>
      <path d="M13 8a5 5 0 1 1-1.46-3.54" />
      <path d="M13.25 2.5v3h-3" />
    </>
  ),
  retrain: (
    <>
      <rect x="3.5" y="3.5" width="9" height="9" rx="1.5" />
      <path d="M6 1.5v2m4-2v2M6 12.5v2m4-2v2M1.5 6h2m-2 4h2m9-4h2m-2 4h2" />
      <path d="M6.25 8h3.5" />
    </>
  ),
  play: <path d="M5 3.2v9.6L12.6 8Z" strokeLinejoin="round" />,
  search: (
    <>
      <circle cx="7" cy="7" r="4.25" />
      <path d="m10.2 10.2 3.3 3.3" />
    </>
  ),
  help: (
    <>
      <circle cx="8" cy="8" r="6.25" />
      <path d="M6.2 6.2a1.9 1.9 0 1 1 2.6 1.75c-.5.2-.8.6-.8 1.1v.45" />
      <circle cx="8" cy="11.4" r="0.4" fill="currentColor" stroke="none" />
    </>
  ),
  clock: (
    <>
      <circle cx="8" cy="8" r="6.25" />
      <path d="M8 4.5V8l2.25 1.5" />
    </>
  ),
  database: (
    <>
      <ellipse cx="8" cy="3.75" rx="5" ry="1.75" />
      <path d="M3 3.75v8.5c0 .97 2.24 1.75 5 1.75s5-.78 5-1.75v-8.5" />
      <path d="M3 8c0 .97 2.24 1.75 5 1.75S13 8.97 13 8" />
    </>
  ),
  sort: <path d="m5 6 3-3 3 3M5 10l3 3 3-3" />,
  "sort-asc": <path d="m4.5 9.5 3.5-4 3.5 4" />,
  "sort-desc": <path d="m4.5 6.5 3.5 4 3.5-4" />,
  cube: (
    <>
      <path d="M8 1.75 13.5 4.75v6.5L8 14.25 2.5 11.25v-6.5Z" strokeLinejoin="round" />
      <path d="M2.5 4.75 8 7.75l5.5-3M8 7.75v6.5" strokeLinejoin="round" />
    </>
  ),
  table: (
    <>
      <rect x="2" y="2.75" width="12" height="10.5" rx="1" />
      <path d="M2 6.25h12M2 9.75h12M6.5 6.25v7" />
    </>
  ),
  "tier-full": tierBars(3),
  "tier-short": tierBars(2),
  "tier-basic": tierBars(1),
  unavailable: (
    <>
      <circle cx="8" cy="8" r="5.75" />
      <path d="m4 12 8-8" />
    </>
  ),
};

export interface IconProps extends Omit<SVGProps<SVGSVGElement>, "name"> {
  name: IconName;
  size?: number;
  /** Accessible name; omit for decorative icons (the default). */
  title?: string;
}

export function Icon({ name, size = 16, title, className, ...rest }: IconProps) {
  return (
    <svg
      viewBox="0 0 16 16"
      width={size}
      height={size}
      fill="none"
      stroke="currentColor"
      strokeWidth={1.5}
      strokeLinecap="round"
      className={className ? `icon ${className}` : "icon"}
      aria-hidden={title ? undefined : true}
      role={title ? "img" : undefined}
      focusable="false"
      {...rest}
    >
      {title ? <title>{title}</title> : null}
      {PATHS[name]}
    </svg>
  );
}
