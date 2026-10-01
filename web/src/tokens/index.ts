/**
 * Typed design tokens for TypeScript (canvas/WebGL colours, motion timings, chart sizes).
 *
 * Components style themselves with the CSS custom properties generated from the same JSON
 * (`var(--color-teal)`, `var(--space-4)`, ...). Use the hex values below only where CSS variables
 * cannot reach (three.js materials, <canvas>); never hard-code hex in components.
 */
import raw from "virtual:aqrt-tokens";
import type { Provenance } from "../api/types";

export const tokens = raw;

export type ColorName = keyof typeof raw.color;
export const color: Readonly<Record<ColorName, string>> = raw.color;

/** `cssColor("teal")` -> `"var(--color-teal)"`. */
export function cssColor(name: ColorName): string {
  return `var(--color-${name.replace(/_/g, "-")})`;
}

export type ProvenanceGlyph = "disc" | "ring" | "ring-dot" | "square" | "diamond" | "diamond-open" | "triangle";

export interface ProvenanceSpec {
  label: string;
  color: ColorName;
  glyph: ProvenanceGlyph;
  line: "solid" | "dash" | "dot";
  meaning: string;
}

export const provenance = raw.provenance as unknown as Readonly<Record<Provenance, ProvenanceSpec>>;

export const PROVENANCE_ORDER: readonly Provenance[] = [
  "observed",
  "forecast",
  "out_of_sample",
  "simulated",
  "model_probability",
  "retrospective",
  "warning",
];

/** Regime state colours / Plotly marker glyph names, indexed by `color_index`. */
export const regimeColors: readonly string[] = raw.regime;
export const regimeGlyphs: readonly string[] = raw.regime_glyph;
export function regimeCssColor(index: number): string {
  const n = raw.regime.length;
  return `var(--regime-${((index % n) + n) % n})`;
}

export const motionTokens = {
  ease: raw.motion.ease as unknown as [number, number, number, number],
  easeCss: raw.motion.ease_css,
  durationMs: raw.motion.duration_ms,
  tiltMaxDeg: raw.motion.tilt_max_deg,
  orbitPeriodS: raw.motion.orbit_period_s,
} as const;

export const chartTokens = raw.chart;
export const spacePx: readonly number[] = raw.space_px;
export const typeScalePx = raw.type_scale_px;
