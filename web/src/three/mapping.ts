/**
 * Pure data -> scene mapping for the 3D heroes: linear scales, nice ticks, the landscape surface
 * grid and its colour ramp, the regime point layout, the camera framing (views, fit, projected
 * coverage), label placement and the flat-twin tables.
 *
 * No three.js, no DOM, no design-token import (colours come in as arguments), so this file runs
 * under `node --test` (see mapping.test.ts). Relative runtime imports keep their `.ts` extension
 * for that reason.
 *
 * Honesty rules: every value is placed on a LINEAR scale and never altered, rounded or smoothed;
 * a missing value (null) leaves a hole in the surface instead of being drawn as zero.
 */
import type {
  Column,
  RegimeSpacePoint,
  RegimeSpaceScene,
  Table,
  VolatilityLandscapeScene,
} from "../api/types.ts";
import { fmtFractionPct, fmtInt, fmtNumber, fmtVol } from "../lib/format.ts";

export type Vec3 = [number, number, number];
export interface Bounds {
  min: Vec3;
  max: Vec3;
}

// ---------------------------------------------------------------------------------------
// Scales and ticks
// ---------------------------------------------------------------------------------------
export interface LinearScale {
  d0: number;
  d1: number;
  r0: number;
  r1: number;
}

/** Linear map of `v` from [d0, d1] to [r0, r1] (the midpoint of the range if the domain is empty). */
export function mapLinear(s: LinearScale, v: number): number {
  const span = s.d1 - s.d0;
  if (!(Math.abs(span) > 0)) return (s.r0 + s.r1) / 2;
  return s.r0 + ((v - s.d0) / span) * (s.r1 - s.r0);
}

/** 1, 2, 2.5 or 5 times a power of ten, at least `raw`. */
export function niceStep(raw: number): number {
  if (!(raw > 0) || !Number.isFinite(raw)) return 1;
  const base = 10 ** Math.floor(Math.log10(raw));
  const f = raw / base;
  const m = f <= 1 + 1e-9 ? 1 : f <= 2 + 1e-9 ? 2 : f <= 2.5 + 1e-9 ? 2.5 : f <= 5 + 1e-9 ? 5 : 10;
  return m * base;
}

/** Strip binary noise from a multiple of `step` (0.30000000000000004 -> 0.3). */
function clean(x: number): number {
  return Number.parseFloat(x.toPrecision(12));
}

export interface NiceRange {
  lo: number;
  hi: number;
  step: number;
  values: number[];
}

/**
 * A tick range covering [min, max] with about `targetTicks` ticks on a nice step. `lo`/`hi` are
 * multiples of the step, so the data always lie inside. `pin` forces an end into the range (e.g.
 * 0); a pinned 0 stays exactly 0 because it is a multiple of every step.
 */
export function niceRange(min: number, max: number, targetTicks = 5, pin: { lo?: number; hi?: number } = {}): NiceRange {
  let a = Number.isFinite(min) ? min : 0;
  let b = Number.isFinite(max) ? max : 1;
  if (pin.lo !== undefined) a = Math.min(a, pin.lo);
  if (pin.hi !== undefined) b = Math.max(b, pin.hi);
  if (!(b > a)) {
    const pad = Math.abs(a) > 0 ? Math.abs(a) * 0.1 : 0.01;
    if (pin.hi !== undefined && pin.lo === undefined) a = b - pad;
    else b = a + pad;
  }
  const step = niceStep((b - a) / Math.max(1, targetTicks - 1));
  const lo = clean(Math.floor(a / step + 1e-9) * step);
  const hi = clean(Math.ceil(b / step - 1e-9) * step);
  const values: number[] = [];
  const first = Math.round(lo / step);
  const last = Math.round(hi / step);
  for (let k = first; k <= last; k++) values.push(clean(k * step));
  return { lo, hi, step, values };
}

/** Decimals needed to label multiples of `step` as percentages (0.25 -> 0, 0.025 -> 1). */
export function percentDigits(step: number): number {
  const pct = clean(step * 100);
  if (Number.isInteger(pct)) return 0;
  return Number.isInteger(clean(pct * 10)) ? 1 : 2;
}

export interface Tick {
  value: number;
  /** World coordinate along the axis. */
  pos: number;
  label: string;
}

// ---------------------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------------------
/** sRGB components in 0..1. */
export type Rgb = readonly [number, number, number];

export function hexToRgb(hex: string): Rgb {
  const h = hex.trim().replace(/^#/, "");
  const full = h.length === 3 ? h.replace(/(.)/g, "$1$1") : h;
  const n = Number.parseInt(full.slice(0, 6), 16);
  if (!Number.isFinite(n)) return [0, 0, 0];
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

/** sRGB mix, the same arithmetic as CSS `color-mix(in srgb, a (1-t), b t)`. */
export function mixRgb(a: Rgb, b: Rgb, t: number): Rgb {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/** sRGB transfer function -> linear (what three.js expects in vertex colour attributes). */
export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

/** Piecewise-linear ramp over evenly spaced sRGB stops, t clamped to [0, 1]. */
export function rampRgb(stops: readonly Rgb[], t: number): Rgb {
  if (stops.length === 0) return [0, 0, 0];
  const first = stops[0] as Rgb;
  if (stops.length === 1 || !(t > 0)) return first;
  if (t >= 1) return stops[stops.length - 1] as Rgb;
  const x = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  return mixRgb(stops[i] as Rgb, stops[i + 1] as Rgb, x - i);
}

/**
 * The landscape ramp in sRGB from three token colours: a muted low end (the observed blue mixed
 * into the canvas), the observed blue, and a near-white high end. Low -> high volatility reads as
 * dark -> light, like the flat heatmap. CSS draws the legend with the same mixes.
 */
export const RAMP_MIX = { low: 0.5, high: 0.8 } as const;
export function landscapeRamp(bg: string, blue: string, text: string): Rgb[] {
  const b = hexToRgb(blue);
  return [mixRgb(hexToRgb(bg), b, RAMP_MIX.low), b, mixRgb(b, hexToRgb(text), RAMP_MIX.high)];
}

// ---------------------------------------------------------------------------------------
// Dates
// ---------------------------------------------------------------------------------------
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** Month number (year * 12 + month index) of an ISO date, or null. */
function monthNumber(iso: string): number | null {
  const m = /^(\d{4})-(\d{2})/.exec(iso);
  if (!m) return null;
  return Number(m[1]) * 12 + (Number(m[2]) - 1);
}

export interface DateTick {
  index: number;
  date: string;
  label: string;
}

/**
 * Ticks at the first shown session of a month (placed exactly at that session), every 1, 2, 3,
 * 6, 12 or 24 months so that at most `maxTicks` remain. Labels are "Jan 2025" (or "2025" for
 * yearly ticks). Falls back to the first and last dates when the span is under a month.
 */
export function monthTicks(dates: readonly string[], maxTicks: number): DateTick[] {
  const starts: { index: number; month: number; date: string }[] = [];
  let prev: number | null = null;
  dates.forEach((d, index) => {
    const m = monthNumber(d);
    if (m === null) return;
    if (prev !== null && m !== prev) starts.push({ index, month: m, date: d });
    prev = m;
  });
  const limit = Math.max(1, maxTicks);
  for (const every of [1, 2, 3, 6, 12, 24, 48]) {
    const picked = starts.filter((s) => s.month % every === 0);
    if (picked.length <= limit && picked.length > 0) {
      return picked.map((s) => ({
        index: s.index,
        date: s.date,
        label: every >= 12 ? String(Math.floor(s.month / 12)) : `${MONTHS[s.month % 12]} ${Math.floor(s.month / 12)}`,
      }));
    }
  }
  if (dates.length === 0) return [];
  const lastIndex = dates.length - 1;
  const ends = lastIndex > 0 ? [0, lastIndex] : [0];
  return ends.map((index) => ({ index, date: dates[index] ?? "", label: dates[index] ?? "" }));
}

// ---------------------------------------------------------------------------------------
// Volatility landscape
// ---------------------------------------------------------------------------------------
/** World size of the landscape: x = time, y = volatility, z = trailing window. */
export const LANDSCAPE_SIZE = { width: 6.4, height: 2.4, depth: 2.6 } as const;
const SLAB_GAP = 0.08;
const SLAB_WIDTH = 0.18;

export interface ForecastSlab {
  horizon: number;
  /** Index of the window row equal to the horizon, or null (then the slab spans every row). */
  row: number | null;
  x0: number;
  x1: number;
  z0: number;
  z1: number;
  yLower: number;
  yUpper: number;
  yPoint: number;
}

export interface LandscapeLayout {
  columns: number;
  rows: number;
  /** x of each column (date), left to right. */
  xs: number[];
  /** z of each row: windows[0] at the back (-depth/2) to the last window at the front. */
  zs: number[];
  yScale: LinearScale;
  yRange: NiceRange;
  /** Finite data range of z (null when every value is missing). */
  vMin: number | null;
  vMax: number | null;
  yTicks: Tick[];
  dateTicks: (DateTick & { x: number })[];
  rowLabels: { window: number; z: number; label: string }[];
  slab: ForecastSlab | null;
  bounds: Bounds;
}

const finite = (v: number | null | undefined): v is number => typeof v === "number" && Number.isFinite(v);

export function landscapeLayout(scene: VolatilityLandscapeScene, maxDateTicks = 5): LandscapeLayout {
  const { width: W, height: H, depth: D } = LANDSCAPE_SIZE;
  const columns = scene.dates.length;
  const rows = scene.windows.length;
  const xs = Array.from({ length: columns }, (_, j) => (columns > 1 ? -W / 2 + (W * j) / (columns - 1) : 0));
  const zs = Array.from({ length: rows }, (_, i) => (rows > 1 ? -D / 2 + (D * i) / (rows - 1) : 0));

  let vMin = Infinity;
  let vMax = -Infinity;
  for (const row of scene.z) {
    for (const v of row) {
      if (finite(v)) {
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
    }
  }
  const hasData = vMax >= vMin;
  const latest = scene.latest;
  const forecastOk = finite(latest.point) && finite(latest.lower) && finite(latest.upper);
  const top = Math.max(hasData ? vMax : 0, forecastOk ? latest.upper : 0, 0);
  const yRange = niceRange(0, top > 0 ? top : 0.1, 5, { lo: 0 });
  const yScale: LinearScale = { d0: 0, d1: yRange.hi, r0: 0, r1: H };
  const yTicks = yRange.values.map((value) => ({ value, pos: mapLinear(yScale, value), label: fmtVol(value, percentDigits(yRange.step)) }));

  const dateTicks = monthTicks(scene.dates, maxDateTicks).map((t) => ({ ...t, x: xs[t.index] ?? 0 }));
  const rowLabels = scene.windows.map((w, i) => ({ window: w, z: zs[i] ?? 0, label: `${w} sessions` }));

  let slab: ForecastSlab | null = null;
  if (forecastOk && columns > 0) {
    const gap = rows > 1 ? D / (rows - 1) : D;
    const found = scene.windows.indexOf(latest.horizon);
    const row = found >= 0 ? found : null;
    const zc = row === null ? 0 : (zs[row] ?? 0);
    const halfDepth = row === null ? D / 2 + gap * 0.3 : gap * 0.32;
    const x0 = W / 2 + SLAB_GAP;
    slab = {
      horizon: latest.horizon,
      row,
      x0,
      x1: x0 + SLAB_WIDTH,
      z0: zc - halfDepth,
      z1: zc + halfDepth,
      yLower: mapLinear(yScale, latest.lower),
      yUpper: mapLinear(yScale, latest.upper),
      yPoint: mapLinear(yScale, latest.point),
    };
  }
  const bounds: Bounds = {
    min: [-W / 2, 0, Math.min(-D / 2, slab ? slab.z0 : 0)],
    max: [slab ? slab.x1 : W / 2, H, Math.max(D / 2, slab ? slab.z1 : 0)],
  };
  return {
    columns,
    rows,
    xs,
    zs,
    yScale,
    yRange,
    vMin: hasData ? vMin : null,
    vMax: hasData ? vMax : null,
    yTicks,
    dateTicks,
    rowLabels,
    slab,
    bounds,
  };
}

/**
 * Height for the forecast note: near the top of the scale and above both the slab and the most
 * recent quarter of the surface
 * (so the note floats in empty space, joined to the slab by a leader line), at most a little
 * above the top of the scale.
 */
export function forecastNoteY(scene: VolatilityLandscapeScene, layout: LandscapeLayout): number {
  const slab = layout.slab;
  const top = layout.yScale.r1;
  if (!slab) return top;
  let recent = 0;
  const from = Math.floor(layout.columns * 0.72);
  for (const row of scene.z) {
    for (let j = from; j < row.length; j++) {
      const v = row[j];
      if (finite(v)) recent = Math.max(recent, mapLinear(layout.yScale, v));
    }
  }
  return Math.min(top + 0.1, Math.max(slab.yUpper + 0.35, recent + 0.35, top * 0.88));
}

/** Normalised colour position of a value within the data range (0.5 when the range is empty). */
export function colourPosition(v: number, vMin: number | null, vMax: number | null): number {
  if (vMin === null || vMax === null || !(vMax > vMin)) return 0.5;
  return Math.min(1, Math.max(0, (v - vMin) / (vMax - vMin)));
}

export interface MeshArrays {
  positions: Float32Array;
  /** Linear-light RGB per vertex (for a three.js `color` attribute). */
  colors: Float32Array;
  indices: Uint32Array;
}

function writeColour(out: Float32Array, k: number, rgb: Rgb, shade = 1): void {
  out[k * 3] = srgbToLinear(rgb[0]) * shade;
  out[k * 3 + 1] = srgbToLinear(rgb[1]) * shade;
  out[k * 3 + 2] = srgbToLinear(rgb[2]) * shade;
}

/**
 * The surface: one vertex per (row, column) at (x, y = vol on the linear scale, z); a quad is
 * drawn only where all four corner values exist. Winding gives +y normals.
 */
export function landscapeSurface(scene: VolatilityLandscapeScene, layout: LandscapeLayout, ramp: readonly Rgb[]): MeshArrays {
  const { rows, columns, xs, zs } = layout;
  const positions = new Float32Array(rows * columns * 3);
  const colors = new Float32Array(rows * columns * 3);
  const valid = new Uint8Array(rows * columns);
  for (let i = 0; i < rows; i++) {
    const row = scene.z[i] ?? [];
    for (let j = 0; j < columns; j++) {
      const k = i * columns + j;
      const v = row[j];
      const ok = finite(v);
      valid[k] = ok ? 1 : 0;
      positions[k * 3] = xs[j] ?? 0;
      positions[k * 3 + 1] = ok ? mapLinear(layout.yScale, v) : 0;
      positions[k * 3 + 2] = zs[i] ?? 0;
      writeColour(colors, k, rampRgb(ramp, ok ? colourPosition(v, layout.vMin, layout.vMax) : 0));
    }
  }
  const idx: number[] = [];
  for (let i = 0; i + 1 < rows; i++) {
    for (let j = 0; j + 1 < columns; j++) {
      const a = i * columns + j;
      const b = a + 1;
      const c = a + columns;
      const d = c + 1;
      if (valid[a] && valid[b] && valid[c] && valid[d]) idx.push(a, c, b, b, c, d);
    }
  }
  return { positions, colors, indices: Uint32Array.from(idx) };
}

/**
 * Curtains from the front row (nearest the camera) and the last column (latest session) down to
 * the 0 % floor, shaded darker, so the surface reads as a solid. They show the same values.
 */
export function landscapeCurtains(scene: VolatilityLandscapeScene, layout: LandscapeLayout, ramp: readonly Rgb[], shade = 0.55): MeshArrays {
  const { rows, columns, xs, zs } = layout;
  const pos: number[] = [];
  const col: number[] = [];
  const idx: number[] = [];
  const colour = new Float32Array(3);
  const push = (x: number, y: number, z: number, v: number): number => {
    pos.push(x, y, z);
    writeColour(colour, 0, rampRgb(ramp, colourPosition(v, layout.vMin, layout.vMax)), shade);
    col.push(colour[0] ?? 0, colour[1] ?? 0, colour[2] ?? 0);
    return pos.length / 3 - 1;
  };
  const front = rows - 1;
  const frontRow = scene.z[front] ?? [];
  const zf = zs[front] ?? 0;
  for (let j = 0; j + 1 < columns; j++) {
    const v0 = frontRow[j];
    const v1 = frontRow[j + 1];
    if (!finite(v0) || !finite(v1)) continue;
    const x0 = xs[j] ?? 0;
    const x1 = xs[j + 1] ?? 0;
    const a = push(x0, mapLinear(layout.yScale, v0), zf, v0);
    const b = push(x1, mapLinear(layout.yScale, v1), zf, v1);
    const c = push(x0, 0, zf, v0);
    const d = push(x1, 0, zf, v1);
    idx.push(a, c, b, b, c, d);
  }
  const last = columns - 1;
  const xl = xs[last] ?? 0;
  for (let i = 0; i + 1 < rows && last >= 0; i++) {
    const v0 = scene.z[i]?.[last];
    const v1 = scene.z[i + 1]?.[last];
    if (!finite(v0) || !finite(v1)) continue;
    const z0 = zs[i] ?? 0;
    const z1 = zs[i + 1] ?? 0;
    const a = push(xl, mapLinear(layout.yScale, v0), z0, v0);
    const b = push(xl, mapLinear(layout.yScale, v1), z1, v1);
    const c = push(xl, 0, z0, v0);
    const d = push(xl, 0, z1, v1);
    idx.push(a, b, c, b, d, c);
  }
  return { positions: Float32Array.from(pos), colors: Float32Array.from(col), indices: Uint32Array.from(idx) };
}

/**
 * Line segments drawn on the surface: every data row (the exact values, slightly lifted) and
 * "ribs" across the windows at the date ticks. Pairs of points for THREE.LineSegments.
 */
export function landscapeDataLines(scene: VolatilityLandscapeScene, layout: LandscapeLayout, lift = 0.006): Float32Array {
  const out: number[] = [];
  const { rows, columns, xs, zs } = layout;
  for (let i = 0; i < rows; i++) {
    const row = scene.z[i] ?? [];
    for (let j = 0; j + 1 < columns; j++) {
      const v0 = row[j];
      const v1 = row[j + 1];
      if (!finite(v0) || !finite(v1)) continue;
      out.push(xs[j] ?? 0, mapLinear(layout.yScale, v0) + lift, zs[i] ?? 0, xs[j + 1] ?? 0, mapLinear(layout.yScale, v1) + lift, zs[i] ?? 0);
    }
  }
  for (const t of layout.dateTicks) {
    for (let i = 0; i + 1 < rows; i++) {
      const v0 = scene.z[i]?.[t.index];
      const v1 = scene.z[i + 1]?.[t.index];
      if (!finite(v0) || !finite(v1)) continue;
      out.push(t.x, mapLinear(layout.yScale, v0) + lift, zs[i] ?? 0, t.x, mapLinear(layout.yScale, v1) + lift, zs[i + 1] ?? 0);
    }
  }
  return Float32Array.from(out);
}

/** Reference grid: floor lines at every window row and date tick, back and left walls at the vol ticks. */
export function landscapeGridLines(layout: LandscapeLayout): Float32Array {
  const { width: W, depth: D } = LANDSCAPE_SIZE;
  const out: number[] = [];
  const xL = -W / 2;
  const xR = W / 2;
  const zB = -D / 2;
  const zF = D / 2;
  const yTop = layout.yScale.r1;
  for (const z of layout.zs) out.push(xL, 0, z, xR, 0, z);
  out.push(xL, 0, zB, xL, 0, zF, xR, 0, zB, xR, 0, zF);
  for (const t of layout.dateTicks) {
    out.push(t.x, 0, zB, t.x, 0, zF);
    out.push(t.x, 0, zB, t.x, yTop, zB);
  }
  for (const t of layout.yTicks) {
    out.push(xL, t.pos, zB, xR, t.pos, zB);
    out.push(xL, t.pos, zB, xL, t.pos, zF);
  }
  out.push(xL, 0, zB, xL, yTop, zB, xR, 0, zB, xR, yTop, zB, xL, 0, zF, xL, yTop, zF);
  return Float32Array.from(out);
}

// ---------------------------------------------------------------------------------------
// Regime state space
// ---------------------------------------------------------------------------------------
/**
 * World size of the regime box: x = volatility, y = momentum, z = drawdown. Wider than tall so the
 * box fills wide stages (each axis keeps its own linear scale; the proportions are presentation).
 */
export const REGIME_SIZE = { x: 5, y: 2.5, z: 2.3 } as const;

export interface RegimeGroup {
  stateId: number;
  colorIndex: number;
  glyph: string;
  /** xyz triplets of the points assigned to this state. */
  positions: Float32Array;
  count: number;
}

export interface RegimeLayout {
  scales: { x: LinearScale; y: LinearScale; z: LinearScale };
  ranges: { x: NiceRange; y: NiceRange; z: NiceRange };
  ticks: { x: Tick[]; y: Tick[]; z: Tick[] };
  groups: RegimeGroup[];
  current: Vec3 | null;
  currentGroup: RegimeGroup | null;
  bounds: Bounds;
  total: number;
}

export function regimeLayout(scene: RegimeSpaceScene): RegimeLayout {
  const { x: X, y: Y, z: Z } = REGIME_SIZE;
  const pts: RegimeSpacePoint[] = scene.points.filter((p) => finite(p.x) && finite(p.y) && finite(p.z));
  const cur = scene.current;
  const curOk = finite(cur.x) && finite(cur.y) && finite(cur.z);
  const ext = (key: "x" | "y" | "z"): [number, number] => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const p of pts) {
      const v = p[key];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (curOk) {
      const v = cur[key] as number;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    return hi >= lo ? [lo, hi] : [0, 1];
  };
  const [x0, x1] = ext("x");
  const [y0, y1] = ext("y");
  const [z0, z1] = ext("z");
  const rx = niceRange(x0, x1, 6, x0 >= 0 && x0 < (x1 - x0) * 0.35 ? { lo: 0 } : {});
  const ry = niceRange(y0, y1, 6);
  const rz = niceRange(z0, z1, 5, z1 <= 0 ? { hi: 0 } : {});
  const scales = {
    x: { d0: rx.lo, d1: rx.hi, r0: -X / 2, r1: X / 2 },
    y: { d0: ry.lo, d1: ry.hi, r0: -Y / 2, r1: Y / 2 },
    // Drawdown 0 (at the 252-session high) at the front, deeper drawdowns towards the back.
    z: { d0: rz.lo, d1: rz.hi, r0: -Z / 2, r1: Z / 2 },
  };
  const ticks = {
    x: rx.values.map((value) => ({ value, pos: mapLinear(scales.x, value), label: fmtVol(value, percentDigits(rx.step)) })),
    y: ry.values.map((value) => ({ value, pos: mapLinear(scales.y, value), label: fmtFractionPct(value, percentDigits(ry.step), value !== 0) })),
    z: rz.values.map((value) => ({ value, pos: mapLinear(scales.z, value), label: fmtFractionPct(value, percentDigits(rz.step)) })),
  };

  const stateOf = new Map(scene.states.map((s) => [s.state_id, s]));
  const buckets = new Map<number, number[]>();
  for (const p of pts) {
    const list = buckets.get(p.state_id) ?? [];
    list.push(mapLinear(scales.x, p.x), mapLinear(scales.y, p.y), mapLinear(scales.z, p.z));
    buckets.set(p.state_id, list);
  }
  const groups: RegimeGroup[] = [...buckets.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([stateId, list]) => {
      const s = stateOf.get(stateId);
      return {
        stateId,
        colorIndex: s ? s.color_index : stateId - 1,
        glyph: s ? s.glyph : "circle",
        positions: Float32Array.from(list),
        count: list.length / 3,
      };
    });
  const current: Vec3 | null = curOk
    ? [mapLinear(scales.x, cur.x as number), mapLinear(scales.y, cur.y as number), mapLinear(scales.z, cur.z as number)]
    : null;
  const currentGroup = groups.find((g) => g.stateId === cur.state_id) ?? null;
  return {
    scales,
    ranges: { x: rx, y: ry, z: rz },
    ticks,
    groups,
    current,
    currentGroup,
    bounds: { min: [-X / 2, -Y / 2, -Z / 2], max: [X / 2, Y / 2, Z / 2] },
    total: pts.length,
  };
}

/** Open-box grid: back wall (vol x momentum), floor (vol x drawdown) and left wall (drawdown x momentum). */
export function regimeGridLines(layout: RegimeLayout): Float32Array {
  const { x: X, y: Y, z: Z } = REGIME_SIZE;
  const out: number[] = [];
  const [xL, xR, yB, yT, zB, zF] = [-X / 2, X / 2, -Y / 2, Y / 2, -Z / 2, Z / 2];
  for (const t of layout.ticks.x) out.push(t.pos, yB, zB, t.pos, yT, zB, t.pos, yB, zB, t.pos, yB, zF);
  for (const t of layout.ticks.y) out.push(xL, t.pos, zB, xR, t.pos, zB, xL, t.pos, zB, xL, t.pos, zF);
  for (const t of layout.ticks.z) out.push(xL, yB, t.pos, xR, yB, t.pos, xL, yB, t.pos, xL, yT, t.pos);
  return Float32Array.from(out);
}

/** The three axis edges that carry tick labels, plus the zero-momentum line on the back wall. */
export function regimeAxisLines(layout: RegimeLayout): Float32Array {
  const { x: X, y: Y, z: Z } = REGIME_SIZE;
  const [xL, xR, yB, yT, zB, zF] = [-X / 2, X / 2, -Y / 2, Y / 2, -Z / 2, Z / 2];
  const out = [xL, yB, zF, xR, yB, zF, xL, yB, zB, xL, yT, zB, xL, yB, zB, xL, yB, zF];
  const s = layout.scales.y;
  if (s.d0 < 0 && s.d1 > 0) {
    const y0 = mapLinear(s, 0);
    out.push(xL, y0, zB, xR, y0, zB);
  }
  return Float32Array.from(out);
}

// ---------------------------------------------------------------------------------------
// Camera: safe-area projection, label room and the framing fit
// ---------------------------------------------------------------------------------------
export interface Insets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export interface SafeProjection {
  /** Virtual full image (camera.setViewOffset(fullWidth, fullHeight, offsetX, offsetY, w, h)). */
  fullWidth: number;
  fullHeight: number;
  offsetX: number;
  offsetY: number;
  /** tan of the half-angles covered by the safe rectangle (for the distance fit). */
  tanX: number;
  tanY: number;
}

/**
 * An off-axis projection that centres the view in the canvas minus `insets` (px), so the labels
 * around the box never cover the data. `fovDeg` is the vertical field of view of the virtual
 * full image. Insets are scaled down if they would leave less than half of the canvas.
 */
export function safeProjection(w: number, h: number, insets: Insets, fovDeg: number): SafeProjection {
  let { left, right, top, bottom } = insets;
  const sx = left + right > w * 0.5 ? (w * 0.5) / (left + right) : 1;
  const sy = top + bottom > h * 0.5 ? (h * 0.5) / (top + bottom) : 1;
  left *= sx;
  right *= sx;
  top *= sy;
  bottom *= sy;
  const rw = Math.max(1, w - left - right);
  const rh = Math.max(1, h - top - bottom);
  const cx = left + rw / 2;
  const cy = top + rh / 2;
  const fullWidth = cx >= w / 2 ? 2 * cx : 2 * (w - cx);
  const offsetX = cx >= w / 2 ? 0 : fullWidth - w;
  const fullHeight = cy >= h / 2 ? 2 * cy : 2 * (h - cy);
  const offsetY = cy >= h / 2 ? 0 : fullHeight - h;
  const perPx = (2 * Math.tan((fovDeg * Math.PI) / 360)) / fullHeight;
  return { fullWidth, fullHeight, offsetX, offsetY, tanX: (perPx * rw) / 2, tanY: (perPx * rh) / 2 };
}

/**
 * Label insets for the current yaw: the pads are specified for the default (front) view, where
 * labels anchored at -x hang off the left side of the box; as the camera turns behind the scene
 * those labels move to the right, so left and right blend smoothly into each other
 * (s = (1 - cos yaw) / 2: 0 in front, 1 behind). Top and bottom stay.
 */
export function orientedInsets(pad: Insets, yaw: number): Insets {
  const s = (1 - Math.cos(yaw)) / 2;
  return { top: pad.top, bottom: pad.bottom, left: pad.left + (pad.right - pad.left) * s, right: pad.right + (pad.left - pad.right) * s };
}

/** Canvas width (px) below which the stages go compact (fewer labels, no units); see scene.css. */
export const COMPACT_WIDTH = 560;

/** Default camera and label room of a scene (shared by the stage and the framing tests). */
export interface SceneView {
  /** Default yaw (radians, 0 = camera in front on +z, positive = to the right). */
  yaw0: number;
  /** Default pitch (elevation, radians). */
  pitch0: number;
  /** Half-amplitude of the slow orbit (radians). */
  swayAmp: number;
  /** Vertical field of view of the virtual full image (degrees). */
  fov: number;
  /** World margins around the data box so that label anchors lie inside the framed box. */
  boundsPad: { x: [number, number]; y: [number, number]; z: [number, number] };
  /** Pixels kept free around the framed box for the label text (front view). */
  labelPad: Insets;
  /** The same below COMPACT_WIDTH (short titles, no units, every other tick). */
  labelPadCompact: Insets;
}

const DEG = Math.PI / 180;

/**
 * Volatility landscape: a three-quarter view from the front right (time runs left to right, the
 * forecast slab is nearest the camera), 20 deg above the floor; the orbit sways 14 deg either way.
 * Left room holds the window labels ("60 sessions"), top room the axis title, bottom the dates.
 */
export const LANDSCAPE_VIEW: SceneView = {
  yaw0: 22 * DEG,
  pitch0: 20 * DEG,
  swayAmp: 14 * DEG,
  fov: 30,
  boundsPad: { x: [0.15, 0.05], y: [0, 0.12], z: [0, 0.12] },
  labelPad: { top: 32, right: 12, bottom: 26, left: 76 },
  labelPadCompact: { top: 28, right: 8, bottom: 24, left: 28 },
};

/**
 * Regime state space: front right, 17 deg up; the orbit sways 24 deg either way. Right room holds
 * the drawdown ticks, bottom room the volatility ticks and the axis titles below them.
 */
export const REGIME_VIEW: SceneView = {
  yaw0: 22 * DEG,
  pitch0: 17 * DEG,
  swayAmp: 24 * DEG,
  fov: 30,
  boundsPad: { x: [0.1, 0.1], y: [0.1, 0.1], z: [0.1, 0.1] },
  labelPad: { top: 30, right: 44, bottom: 40, left: 26 },
  labelPadCompact: { top: 26, right: 36, bottom: 36, left: 22 },
};

/** Camera offset direction for yaw (around y, 0 = in front on +z) and pitch (elevation). */
export function orbitDirection(yaw: number, pitch: number): Vec3 {
  const cp = Math.cos(pitch);
  return [Math.sin(yaw) * cp, Math.sin(pitch), Math.cos(yaw) * cp];
}

/**
 * Orthonormal camera basis for a yaw and pitch, as `camera.lookAt` builds it with up = +y:
 * `f` points from the target to the camera, `u` is screen right and `v` screen up (u x v = f).
 */
export function cameraBasis(yaw: number, pitch: number): { f: Vec3; u: Vec3; v: Vec3 } {
  const sy = Math.sin(yaw);
  const cy = Math.cos(yaw);
  const sp = Math.sin(pitch);
  const cp = Math.cos(pitch);
  return { f: [sy * cp, sp, cy * cp], u: [cy, 0, -sy], v: [-sp * sy, cp, -sp * cy] };
}

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function corners(b: Bounds): Vec3[] {
  const out: Vec3[] = [];
  for (let c = 0; c < 8; c++) out.push([c & 1 ? b.max[0] : b.min[0], c & 2 ? b.max[1] : b.min[1], c & 4 ? b.max[2] : b.min[2]]);
  return out;
}

/**
 * Share of the safe half-angles the framed box may use on its binding axis: 6 % breathing room,
 * which also covers the pointer parallax (at most 2.5 deg yaw, 1.5 deg pitch) around the target.
 */
export const FRAME_FILL = 0.94;

export interface CameraFit {
  /** Look-at point: on the plane through the bounds centre, perpendicular to the view axis. */
  target: Vec3;
  /** Camera distance from `target` along orbitDirection(yaw, pitch). */
  distance: number;
  /** Depth of the nearest and of the farthest corner (for the clip planes). */
  near: number;
  far: number;
}

/** Corner coordinates in the camera basis (u, v, f per corner); reused, fitCamera is not re-entrant. */
const fitScratch = new Float64Array(24);

/** The c (camera u or v coordinate) for which max + min of (p - c) / (cf - p_f) is 0: centred on screen. */
function centreAxis(axis: 0 | 1, cf: number): number {
  let lo = Infinity;
  let hi = -Infinity;
  for (let k = 0; k < 8; k++) {
    const p = fitScratch[k * 3 + axis] as number;
    if (p < lo) lo = p;
    if (p > hi) hi = p;
  }
  for (let i = 0; i < 60 && hi - lo > 1e-12; i++) {
    const c = (lo + hi) / 2;
    let sMax = -Infinity;
    let sMin = Infinity;
    for (let k = 0; k < 8; k++) {
      const s = ((fitScratch[k * 3 + axis] as number) - c) / (cf - (fitScratch[k * 3 + 2] as number));
      if (s > sMax) sMax = s;
      if (s < sMin) sMin = s;
    }
    // Both terms decrease as c grows: a positive sum means the box still sits right of (above) centre.
    if (sMax + sMin > 0) lo = c;
    else hi = c;
  }
  return (lo + hi) / 2;
}

/**
 * Tightest camera placement for a fixed view direction (yaw, pitch): every corner of `bounds`
 * projects within `fill` times the safe half-angles `tanX`, `tanY`; the binding axis touches both
 * edges and the other axis is centred on screen. The box therefore fills the safe rectangle and
 * sits in its middle, instead of being centred on its 3D centre (which perspective pushes
 * off-centre, leaving a band of the stage unused).
 *
 * With the orientation fixed, |(p_u - c_u) / (c_f - p_f)| <= tan is linear in the camera
 * coordinates (c_u, c_v, c_f) of the camera basis: the smallest c_f is closed-form per axis
 * (a = max(p_f + p_u / tan), b = max(p_f - p_u / tan), c_f = (a + b) / 2), and the free axis is
 * centred by bisection. No allocations (it runs every frame while the camera orbits): pass `out`.
 */
export function fitCamera(
  bounds: Bounds,
  yaw: number,
  pitch: number,
  tanX: number,
  tanY: number,
  fill = FRAME_FILL,
  out: CameraFit = { target: [0, 0, 0], distance: 0, near: 0, far: 0 },
): CameraFit {
  const sy = Math.sin(yaw);
  const cy = Math.cos(yaw);
  const sp = Math.sin(pitch);
  const cp = Math.cos(pitch);
  const fx = sy * cp;
  const fy = sp;
  const fz = cy * cp;
  const vx = -sp * sy;
  const vy = cp;
  const vz = -sp * cy;
  const tx = Math.max(tanX * fill, 1e-6);
  const ty = Math.max(tanY * fill, 1e-6);
  let ax = -Infinity;
  let bx = -Infinity;
  let ay = -Infinity;
  let by = -Infinity;
  let maxF = -Infinity;
  let minF = Infinity;
  for (let c = 0; c < 8; c++) {
    const px = c & 1 ? bounds.max[0] : bounds.min[0];
    const py = c & 2 ? bounds.max[1] : bounds.min[1];
    const pz = c & 4 ? bounds.max[2] : bounds.min[2];
    const pu = px * cy - pz * sy;
    const pv = px * vx + py * vy + pz * vz;
    const pf = px * fx + py * fy + pz * fz;
    fitScratch[c * 3] = pu;
    fitScratch[c * 3 + 1] = pv;
    fitScratch[c * 3 + 2] = pf;
    if (pf + pu / tx > ax) ax = pf + pu / tx;
    if (pf - pu / tx > bx) bx = pf - pu / tx;
    if (pf + pv / ty > ay) ay = pf + pv / ty;
    if (pf - pv / ty > by) by = pf - pv / ty;
    if (pf > maxF) maxF = pf;
    if (pf < minF) minF = pf;
  }
  // Keep the camera clear of the box even for a degenerate (flat) one.
  const cf = Math.max((ax + bx) / 2, (ay + by) / 2, maxF + Math.max(boundsRadius(bounds) * 0.05, 1e-3));
  const cu = centreAxis(0, cf);
  const cv = centreAxis(1, cf);
  const cx = (bounds.min[0] + bounds.max[0]) / 2;
  const cyW = (bounds.min[1] + bounds.max[1]) / 2;
  const cz = (bounds.min[2] + bounds.max[2]) / 2;
  const cDepth = cx * fx + cyW * fy + cz * fz;
  // u = (cy, 0, -sy)
  out.target[0] = cu * cy + cv * vx + cDepth * fx;
  out.target[1] = cv * vy + cDepth * fy;
  out.target[2] = -cu * sy + cv * vz + cDepth * fz;
  out.distance = cf - cDepth;
  out.near = cf - maxF;
  out.far = cf - minF;
  return out;
}

export interface PixelRect {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

/**
 * Canvas pixels covered by the projected corners of `bounds` for a camera at
 * target + distance * orbitDirection(yaw, pitch) looking at target, with the off-axis projection
 * `proj` (as CameraRig sets it up). Used by the framing tests.
 */
export function projectedRect(bounds: Bounds, target: Vec3, distance: number, yaw: number, pitch: number, proj: SafeProjection, fovDeg: number): PixelRect {
  const { f, u, v } = cameraBasis(yaw, pitch);
  const cam: Vec3 = [target[0] + distance * f[0], target[1] + distance * f[1], target[2] + distance * f[2]];
  const perPx = (2 * Math.tan((fovDeg * Math.PI) / 360)) / proj.fullHeight;
  const out: PixelRect = { left: Infinity, right: -Infinity, top: Infinity, bottom: -Infinity };
  for (const p of corners(bounds)) {
    const rel: Vec3 = [p[0] - cam[0], p[1] - cam[1], p[2] - cam[2]];
    const depth = -dot(rel, f);
    const x = proj.fullWidth / 2 + dot(rel, u) / depth / perPx - proj.offsetX;
    const y = proj.fullHeight / 2 - dot(rel, v) / depth / perPx - proj.offsetY;
    out.left = Math.min(out.left, x);
    out.right = Math.max(out.right, x);
    out.top = Math.min(out.top, y);
    out.bottom = Math.max(out.bottom, y);
  }
  return out;
}

export function boundsRadius(b: Bounds): number {
  return Math.hypot(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]) / 2;
}

/** Grow bounds by fixed world margins (room for anchored labels). */
export function padBounds(b: Bounds, pad: { x?: [number, number]; y?: [number, number]; z?: [number, number] }): Bounds {
  const [xl, xr] = pad.x ?? [0, 0];
  const [yl, yr] = pad.y ?? [0, 0];
  const [zl, zr] = pad.z ?? [0, 0];
  return { min: [b.min[0] - xl, b.min[1] - yl, b.min[2] - zl], max: [b.max[0] + xr, b.max[1] + yr, b.max[2] + zr] };
}

// ---------------------------------------------------------------------------------------
// Label placement (titles and notes kept inside the stage)
// ---------------------------------------------------------------------------------------
export type LabelAlign = "left" | "center" | "right";
export type LabelValign = "top" | "middle" | "bottom";

/** Margin (px) kept between a label kept inside and the stage edge. */
export const LABEL_EDGE = 4;

/** Top-left of a box of size (w, h) whose `align`/`valign` edge sits at (x, y). */
function alignBox(x: number, y: number, w: number, h: number, align: LabelAlign, valign: LabelValign): [number, number] {
  const left = align === "left" ? x : align === "right" ? x - w : x - w / 2;
  const top = valign === "top" ? y : valign === "bottom" ? y - h : y - h / 2;
  return [left, top];
}

/**
 * Top-left (px) of a label kept inside a `stage` of (width, height): the anchor plus `offset`,
 * aligned; mirrored to the other side of the anchor (offset x mirrored too) when that loses less
 * of the box off the stage; then clamped inside with LABEL_EDGE to spare. A box larger than the
 * stage keeps its left/top edge at the margin.
 */
export function placeInside(
  anchor: readonly [number, number],
  box: readonly [number, number],
  stage: readonly [number, number],
  align: LabelAlign,
  valign: LabelValign,
  offset: readonly [number, number] = [0, 0],
): [number, number] {
  const [w, h] = box;
  const [width, height] = stage;
  let [left, top] = alignBox(anchor[0] + offset[0], anchor[1] + offset[1], w, h, align, valign);
  if (align !== "center") {
    const lost = (l: number): number => Math.max(0, LABEL_EDGE - l) + Math.max(0, l + w - (width - LABEL_EDGE));
    const mirrored = alignBox(anchor[0] - offset[0], anchor[1] + offset[1], w, h, align === "left" ? "right" : "left", valign)[0];
    if (lost(mirrored) < lost(left)) left = mirrored;
  }
  left = Math.min(Math.max(left, LABEL_EDGE), Math.max(LABEL_EDGE, width - LABEL_EDGE - w));
  top = Math.min(Math.max(top, LABEL_EDGE), Math.max(LABEL_EDGE, height - LABEL_EDGE - h));
  return [left, top];
}

// ---------------------------------------------------------------------------------------
// Text for the stage and the flat twin
// ---------------------------------------------------------------------------------------
/** "80 % interval 6.0–12.7 %" style range (en dash, unit once). */
export function volRange(lower: number, upper: number, digits = 1): string {
  return `${fmtNumber(lower * 100, digits)}–${fmtVol(upper, digits)}`;
}

export function forecastLabel(latest: VolatilityLandscapeScene["latest"]): string {
  return `Forecast, next ${latest.horizon} sessions: ${fmtVol(latest.point, 1)} (${fmtFractionPct(latest.coverage, 0)} interval ${volRange(latest.lower, latest.upper)})`;
}

/** How the landscape maps data to space (caption of the 3D view). */
export function landscapeCaption(scene: VolatilityLandscapeScene, layout: LandscapeLayout): string {
  const first = scene.dates[0];
  const last = scene.dates[scene.dates.length - 1];
  const w0 = scene.windows[0];
  const wN = scene.windows[scene.windows.length - 1];
  const parts = [
    first && last ? `Time runs left to right by trading session, ${first} to ${last}.` : "",
    w0 !== undefined && wN !== undefined ? `Depth shows the trailing window, ${w0} sessions at the back to ${wN} at the front.` : "",
    `Height and colour both show annualised realised volatility on one linear scale from ${fmtVol(0, 0)} at the floor to ${fmtVol(layout.yRange.hi, percentDigits(layout.yRange.step))}.`,
  ];
  if (layout.slab) {
    const lat = scene.latest;
    parts.push(
      `The teal slab after the last session is the ${fmtFractionPct(lat.coverage, 0)} interval of the forecast for the next ${lat.horizon} sessions, made at the close of ${lat.date}` +
        (layout.slab.row !== null ? `, placed on the ${lat.horizon}-session row` : "") +
        "; the bright bar marks the point forecast.",
    );
  } else {
    parts.push(
      landscapeHasForecast(scene)
        ? "No forecast interval is available for this run."
        : `${LANDSCAPE_NO_MODEL_LEGEND}, so nothing is drawn after the last session.`,
    );
  }
  return parts.filter(Boolean).join(" ");
}

/** How the regime space maps data to space (caption of the 3D view). */
export function regimeCaption(scene: RegimeSpaceScene, layout: RegimeLayout): string {
  const label = (key: string, fallback: string): string => {
    const text = scene.axes.find((a) => a.key === key)?.label ?? fallback;
    return text.charAt(0).toLowerCase() + text.slice(1);
  };
  const r = layout.ranges;
  const dx = percentDigits(r.x.step);
  const dy = percentDigits(r.y.step);
  const dz = percentDigits(r.z.step);
  const sentences = [
    "Each axis is linear.",
    `Left to right: ${label("x", "volatility")}, ${fmtVol(r.x.lo, dx)} to ${fmtVol(r.x.hi, dx)}.`,
    `Bottom to top: ${label("y", "momentum")}, ${fmtFractionPct(r.y.lo, dy, r.y.lo !== 0)} to ${fmtFractionPct(r.y.hi, dy, r.y.hi !== 0)}.`,
    `Back to front: ${label("z", "drawdown")}, ${fmtFractionPct(r.z.lo, dz)} to ${fmtFractionPct(r.z.hi, dz)}.`,
    "Each point is one session placed by the causal (out-of-sample) state assignment; shape and colour show the state.",
    layout.current ? "The ringed point is the last session." : "There is no last-session assignment to highlight.",
  ];
  return sentences.join(" ");
}

// ---------------------------------------------------------------------------------------
// Flat-twin tables (exact values, formatted by Column.kind in MetricTable)
// ---------------------------------------------------------------------------------------
const col = (key: string, label: string, kind: Column["kind"], extra: Partial<Column> = {}): Column => ({ key, label, kind, ...extra });

/** Latest trailing value and the lowest / highest value shown, per window. */
export function landscapeWindowTable(scene: VolatilityLandscapeScene): Table {
  const lastDate = scene.dates[scene.dates.length - 1] ?? null;
  const rows = scene.windows.map((w, i) => {
    const row = scene.z[i] ?? [];
    let lo: number | null = null;
    let hi: number | null = null;
    let loDate: string | null = null;
    let hiDate: string | null = null;
    row.forEach((v, j) => {
      if (!finite(v)) return;
      if (lo === null || v < lo) {
        lo = v;
        loDate = scene.dates[j] ?? null;
      }
      if (hi === null || v > hi) {
        hi = v;
        hiDate = scene.dates[j] ?? null;
      }
    });
    const latest = scene.latest.trailing[String(w)];
    return {
      window: `${w} sessions`,
      latest: finite(latest) ? latest : null,
      low: lo,
      low_date: loDate,
      high: hi,
      high_date: hiDate,
    };
  });
  return {
    id: "landscape_windows",
    title: "Latest value and range per window",
    caption: `Annualised trailing realised volatility on the last session${lastDate ? ` (${lastDate})` : ""}, and the lowest and highest values among the ${fmtInt(scene.dates.length)} sessions shown.`,
    columns: [
      col("window", "Trailing window", "text"),
      col("latest", "Last session", "vol", { digits: 2 }),
      col("low", "Lowest shown", "vol", { digits: 2 }),
      col("low_date", "Date of lowest", "date"),
      col("high", "Highest shown", "vol", { digits: 2 }),
      col("high_date", "Date of highest", "date"),
    ],
    rows,
    provenance: scene.provenance,
  };
}

/**
 * True when the scene carries a model forecast (a finite point forecast). A basic analysis has no
 * model: its `latest.point`, `lower`, `upper` and `coverage` are null and only observed volatility
 * is drawn (the same check as views/overview/landscape.ts hasLandscapeForecast).
 */
export function landscapeHasForecast(scene: Pick<VolatilityLandscapeScene, "latest">): boolean {
  const p: unknown = scene.latest?.point;
  return typeof p === "number" && Number.isFinite(p);
}

/** Legend line of a landscape without a model forecast (a basic analysis). */
export const LANDSCAPE_NO_MODEL_LEGEND = "No model forecast in this analysis: observed volatility only";

/** What the flat twin says instead of the forecast table when there is no model forecast. */
export const LANDSCAPE_NO_MODEL_NOTE =
  "No model forecast: this analysis shows observed volatility only (a basic analysis has no tested model).";

/**
 * The forecast drawn as the teal slab; null when the scene has no model forecast (a basic
 * analysis), so no table of "n/a" cells is ever shown as a forecast.
 */
export function landscapeForecastTable(scene: VolatilityLandscapeScene): Table | null {
  if (!landscapeHasForecast(scene)) return null;
  const lat = scene.latest;
  return {
    id: "landscape_forecast",
    title: "Latest forecast",
    caption: `Forecast of annualised realised volatility over the next ${lat.horizon} sessions, made at the close of ${lat.date}; the interval is the ${fmtFractionPct(lat.coverage, 0)} prediction interval (nominal coverage).`,
    columns: [
      col("horizon", "Horizon", "text"),
      col("date", "Made at the close of", "date"),
      col("point", "Point forecast", "vol", { digits: 2 }),
      col("lower", "Interval lower", "vol", { digits: 2 }),
      col("upper", "Interval upper", "vol", { digits: 2 }),
      col("coverage", "Nominal coverage", "fraction_pct", { digits: 0 }),
    ],
    rows: [
      {
        horizon: `Next ${lat.horizon} sessions`,
        date: lat.date,
        point: finite(lat.point) ? lat.point : null,
        lower: finite(lat.lower) ? lat.lower : null,
        upper: finite(lat.upper) ? lat.upper : null,
        coverage: finite(lat.coverage) ? lat.coverage : null,
      },
    ],
    provenance: "forecast",
  };
}

/** Every value drawn in the landscape, newest session first. */
export function landscapeValuesTable(scene: VolatilityLandscapeScene): Table {
  const rows: Table["rows"] = [];
  for (let j = scene.dates.length - 1; j >= 0; j--) {
    const row: Record<string, string | number | null> = { date: scene.dates[j] ?? null };
    scene.windows.forEach((w, i) => {
      const v = scene.z[i]?.[j];
      row[`w${w}`] = finite(v) ? v : null;
    });
    rows.push(row);
  }
  return {
    id: "landscape_values",
    title: "All values shown in the landscape",
    caption: scene.sampling_note,
    columns: [col("date", "Session", "date"), ...scene.windows.map((w) => col(`w${w}`, `${w} sessions`, "vol", { digits: 2 }))],
    rows,
    provenance: scene.provenance,
  };
}

export const GLYPH_NAMES: Readonly<Record<string, string>> = {
  circle: "Circle (sphere in 3D)",
  square: "Square (cube in 3D)",
  diamond: "Diamond (octahedron in 3D)",
  "triangle-up": "Triangle (pyramid in 3D)",
  cross: "Cross",
  x: "X (diagonal cross)",
  star: "Star",
  hexagon: "Hexagon (prism in 3D)",
};

/** The last session: date, state, membership probability and its coordinates. */
export function regimeCurrentTable(scene: RegimeSpaceScene): Table {
  const cur = scene.current;
  const state = scene.states.find((s) => s.state_id === cur.state_id);
  const label = (key: string, fallback: string): string => scene.axes.find((a) => a.key === key)?.label ?? fallback;
  return {
    id: "regime_current",
    title: "Last session",
    caption:
      "The ringed point in the 3D view. The membership probability is the posterior probability of the state within the fitted mixture model, not a probability of profit or direction.",
    columns: [
      col("date", "Session", "date"),
      col("state", "State", "text"),
      col("probability", "Membership probability", "fraction_pct", { digits: 1 }),
      col("x", label("x", "Volatility"), "vol", { digits: 2 }),
      col("y", label("y", "Momentum"), "fraction_pct", { digits: 2, signed: true }),
      col("z", label("z", "Drawdown"), "fraction_pct", { digits: 2 }),
    ],
    rows: [
      {
        date: cur.date || null,
        state: state ? state.display : cur.state_id ? `S${cur.state_id}` : null,
        probability: finite(cur.probability) ? cur.probability : null,
        x: finite(cur.x) ? cur.x : null,
        y: finite(cur.y) ? cur.y : null,
        z: finite(cur.z) ? cur.z : null,
      },
    ],
    provenance: scene.provenance,
  };
}

/** Every state with its marker, session count, share and the number of points drawn. */
export function regimeStatesTable(scene: RegimeSpaceScene): Table {
  const total = scene.states.reduce((acc, s) => acc + (finite(s.n) ? s.n : 0), 0);
  const plotted = new Map<number, number>();
  for (const p of scene.points) plotted.set(p.state_id, (plotted.get(p.state_id) ?? 0) + 1);
  return {
    id: "regime_states",
    title: "States",
    caption: `${scene.sampling_note} Shares are of all causal sessions.`,
    columns: [
      col("state", "State", "text"),
      col("marker", "Marker", "text"),
      col("n", "Causal sessions", "int"),
      col("share", "Share of sessions", "fraction_pct", { digits: 1 }),
      col("plotted", "Points drawn", "int"),
    ],
    rows: scene.states.map((s) => ({
      state: s.display,
      marker: GLYPH_NAMES[s.glyph] ?? s.glyph,
      n: s.n,
      share: total > 0 ? s.n / total : null,
      plotted: plotted.get(s.state_id) ?? 0,
    })),
    provenance: scene.provenance,
  };
}
