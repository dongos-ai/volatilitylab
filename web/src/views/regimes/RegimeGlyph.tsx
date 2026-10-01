/**
 * The marker of a regime state: the same shape and colour as the Plotly charts and the 3D scene
 * (tokens.regime / tokens.regime_glyph, indexed by color_index), so a state is recognisable by
 * shape as well as colour. Always shown next to the state's id and label (never colour alone).
 */
import type { ReactNode } from "react";
import { regimeCssColor, regimeGlyphs } from "../../tokens";

const SHAPES: Record<string, ReactNode> = {
  circle: <circle cx="6" cy="6" r="4.6" />,
  square: <rect x="1.6" y="1.6" width="8.8" height="8.8" rx="0.6" />,
  diamond: <path d="M6 0.6 11.4 6 6 11.4 0.6 6Z" />,
  "triangle-up": <path d="M6 1 11.2 10.6H0.8Z" />,
  cross: <path d="M4.3 1h3.4v3.3H11v3.4H7.7V11H4.3V7.7H1V4.3h3.3Z" />,
  x: <path d="M2.9 0.5 6 3.6 9.1 0.5l2.4 2.4L8.4 6l3.1 3.1-2.4 2.4L6 8.4l-3.1 3.1-2.4-2.4L3.6 6 0.5 2.9Z" />,
  star: <path d="M6 0.5 7.6 4.3l4.1.3-3.1 2.7 1 4L6 9.1l-3.6 2.2 1-4L.3 4.6l4.1-.3Z" />,
  hexagon: <path d="M6 0.6 10.7 3.3v5.4L6 11.4 1.3 8.7V3.3Z" />,
};

export function glyphName(colorIndex: number, given?: string | null): string {
  if (given && SHAPES[given]) return given;
  const n = regimeGlyphs.length;
  return regimeGlyphs[((colorIndex % n) + n) % n] ?? "circle";
}

export interface RegimeGlyphProps {
  colorIndex: number;
  /** Plotly marker name from the payload (scene states carry it); defaults to the token glyph. */
  glyph?: string | null;
  size?: number;
  className?: string;
}

/** Decorative (aria-hidden): the state id and label next to it carry the meaning. */
export function RegimeGlyph({ colorIndex, glyph, size = 12, className }: RegimeGlyphProps) {
  const name = glyphName(colorIndex, glyph);
  return (
    <svg
      className={["rg-glyph", className].filter(Boolean).join(" ")}
      width={size}
      height={size}
      viewBox="0 0 12 12"
      aria-hidden="true"
      focusable="false"
      style={{ color: regimeCssColor(colorIndex) }}
      fill="currentColor"
    >
      {SHAPES[name] ?? SHAPES.circle}
    </svg>
  );
}
