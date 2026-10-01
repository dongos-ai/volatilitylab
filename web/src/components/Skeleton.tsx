import type { CSSProperties } from "react";

export interface SkeletonProps {
  /** Reserved height (px or CSS length) so nothing shifts when the content arrives. */
  height?: number | string;
  width?: number | string;
  /** Render N text lines instead of one block. */
  lines?: number;
  radius?: "sm" | "md" | "lg";
  /** What is loading, announced to screen readers ("Loading the equity chart"). */
  label?: string;
  className?: string;
}

/** Placeholder while data loads: reserved space, a gentle opacity pulse (none under reduced motion). */
export function Skeleton({ height = 16, width = "100%", lines, radius = "sm", label = "Loading", className }: SkeletonProps) {
  const style: CSSProperties = { width };
  if (lines && lines > 1) {
    return (
      <div className={["skeleton-lines", className].filter(Boolean).join(" ")} role="status" style={style}>
        <span className="visually-hidden">{label}</span>
        {Array.from({ length: lines }, (_, i) => (
          <span key={i} className={`skeleton skeleton--${radius}`} style={{ height, width: i === lines - 1 ? "62%" : "100%" }} aria-hidden="true" />
        ))}
      </div>
    );
  }
  return (
    <div className={["skeleton", `skeleton--${radius}`, className].filter(Boolean).join(" ")} role="status" style={{ ...style, height }}>
      <span className="visually-hidden">{label}</span>
    </div>
  );
}
