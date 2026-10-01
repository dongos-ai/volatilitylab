/**
 * HTML marker for a regime state: the state's shape (tokens.regime_glyph name, the same symbol
 * as the flat Plotly scatter) filled with its regime colour. Decorative: always pair it with the
 * state's text label. Colour comes from the --regime-N custom property.
 */
import { regimeCssColor } from "../tokens";

function starPoints(cx: number, cy: number, outer: number, inner: number): string {
  const pts: string[] = [];
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const r = i % 2 === 0 ? outer : inner;
    pts.push(`${(cx + Math.cos(a) * r).toFixed(2)},${(cy + Math.sin(a) * r).toFixed(2)}`);
  }
  return pts.join(" ");
}

const STAR = starPoints(6, 6.4, 5.6, 2.4);
const CROSS = "M4.5 1h3v3.5H11v3H7.5V11h-3V7.5H1v-3h3.5z";

export function RegimeGlyph({ glyph, colorIndex, size = 12, className }: { glyph: string; colorIndex: number; size?: number; className?: string }) {
  const shape = (() => {
    switch (glyph) {
      case "square":
        return <rect x="1.6" y="1.6" width="8.8" height="8.8" rx="0.6" />;
      case "diamond":
        return <path d="M6 0.6 11.4 6 6 11.4 0.6 6z" />;
      case "triangle-up":
        return <path d="M6 0.9 11.4 10.8H0.6z" />;
      case "cross":
        return <path d={CROSS} />;
      case "x":
        return <path d={CROSS} transform="rotate(45 6 6)" />;
      case "star":
        return <polygon points={STAR} />;
      case "hexagon":
        return <polygon points="11.4,6 8.7,10.7 3.3,10.7 0.6,6 3.3,1.3 8.7,1.3" />;
      default:
        return <circle cx="6" cy="6" r="4.9" />;
    }
  })();
  return (
    <svg
      className={["regime-glyph", className].filter(Boolean).join(" ")}
      width={size}
      height={size}
      viewBox="0 0 12 12"
      aria-hidden="true"
      focusable="false"
      style={{ color: regimeCssColor(colorIndex) }}
      fill="currentColor"
    >
      {shape}
    </svg>
  );
}
