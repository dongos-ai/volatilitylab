/**
 * Build-time design tokens.
 *
 * design/tokens.json is the single source of colour, type, spacing, motion and chart tokens (the
 * Python Plotly template reads the same file). This Vite plugin exposes two virtual modules:
 *
 *   import "virtual:aqrt-tokens.css";          // :root { --color-bg: ...; --space-4: 16px; ... }
 *   import tokens from "virtual:aqrt-tokens";  // the JSON object, typed via src/vite-env.d.ts
 *
 * The CSS is generated when the module is loaded, so stylesheets get the custom properties
 * without any JavaScript at runtime. The JSON is imported by this file, which Vite bundles with
 * the config: editing tokens.json restarts the dev server and the next build picks it up.
 *
 * The JS module leaves out the "$"-prefixed documentation keys ("$description"): they are notes
 * for developers and would otherwise ship in the public bundle (see runtimeTokens).
 */
import type { Plugin } from "vite";
import tokens from "../../design/tokens.json" with { type: "json" };

export const TOKENS_CSS_ID = "virtual:aqrt-tokens.css";
export const TOKENS_JS_ID = "virtual:aqrt-tokens";
const RESOLVED_CSS_ID = "\0virtual:aqrt-tokens.css";
const RESOLVED_JS_ID = "\0virtual:aqrt-tokens";

type Tokens = typeof tokens;

const kebab = (name: string): string => name.replace(/_/g, "-");
/** px -> rem (16 px base) so user font-size preferences scale the type. */
const rem = (px: number): string => `${Number((px / 16).toFixed(4))}rem`;

/**
 * The tokens as the browser gets them: every "$"-prefixed key (documentation such as
 * "$description") is left out at any depth; all other keys and values are unchanged.
 */
export function runtimeTokens(value: unknown = tokens): unknown {
  if (Array.isArray(value)) return value.map((item) => runtimeTokens(item));
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .filter(([key]) => !key.startsWith("$"))
        .map(([key, item]) => [key, runtimeTokens(item)]),
    );
  }
  return value;
}

/** The CSS custom properties generated from the tokens (exported for tests and docs). */
export function tokensToCss(t: Tokens = tokens): string {
  const lines: string[] = [];
  const add = (name: string, value: string | number): void => {
    lines.push(`  --${name}: ${value};`);
  };

  for (const [name, value] of Object.entries(t.color)) add(`color-${kebab(name)}`, value);
  t.regime.forEach((value, i) => add(`regime-${i}`, value));
  for (const [name, spec] of Object.entries(t.provenance)) {
    add(`prov-${kebab(name)}`, `var(--color-${kebab(spec.color)})`);
  }

  add("font-sans", t.font.sans);
  add("font-mono", t.font.mono);
  for (const [name, px] of Object.entries(t.type_scale_px)) add(`fs-${name}`, rem(px));
  for (const [name, value] of Object.entries(t.line_height)) add(`lh-${name}`, value);
  for (const [name, value] of Object.entries(t.weight)) add(`fw-${name}`, value);
  t.space_px.forEach((px, i) => add(`space-${i}`, `${px}px`));
  for (const [name, px] of Object.entries(t.radius_px)) add(`radius-${name}`, `${px}px`);

  add("ease", t.motion.ease_css);
  for (const [name, ms] of Object.entries(t.motion.duration_ms)) add(`dur-${name}`, `${ms}ms`);
  add("tilt-max", `${t.motion.tilt_max_deg}deg`);
  add("orbit-period", `${t.motion.orbit_period_s}s`);

  add("chart-font-size", `${t.chart.font_size}px`);
  add("chart-title-size", `${t.chart.title_size}px`);
  add("chart-tick-size", `${t.chart.tick_size}px`);
  add("chart-height", `${t.chart.default_height}px`);
  add("chart-interval-alpha", t.chart.interval_alpha);

  return `/* Generated from design/tokens.json by web/build/tokensPlugin.ts. Do not edit. */\n:root {\n${lines.join("\n")}\n}\n`;
}

export default function aqrtTokens(): Plugin {
  return {
    name: "aqrt-tokens",
    resolveId(id) {
      if (id === TOKENS_CSS_ID) return RESOLVED_CSS_ID;
      if (id === TOKENS_JS_ID) return RESOLVED_JS_ID;
      return null;
    },
    load(id) {
      if (id === RESOLVED_CSS_ID) return tokensToCss();
      if (id === RESOLVED_JS_ID) return `export default ${JSON.stringify(runtimeTokens())};\n`;
      return null;
    },
    // index.html: %AQRT_COLOR_BG% etc. (e.g. <meta name="theme-color">) come from the tokens too.
    transformIndexHtml(html) {
      return html.replace(/%AQRT_COLOR_([A-Z_]+)%/g, (match, name: string) => {
        const value = (tokens.color as Record<string, string>)[name.toLowerCase()];
        return value ?? match;
      });
    },
  };
}
