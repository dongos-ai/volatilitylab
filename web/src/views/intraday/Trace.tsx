import { useId, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { format } from "./study";

interface Point {
  label: string;
  value: number | null;
  detail: string;
}

function scale(points: Point[]) {
  const ys = points.map(p => p.value ?? 0);
  const bottom = Math.min(0, ...ys);
  const top = Math.max(0, ...ys);
  const guess = (top - bottom || 1) / 4;
  const decade = 10 ** Math.floor(Math.log10(guess));
  const step = ([1, 2, 2.5, 5, 10].find(v => v * decade >= guess) ?? 10) * decade;
  const low = Math.floor(bottom / step);
  const high = Math.max(low + 1, Math.ceil(top / step));
  const ticks = Array.from({ length: high - low + 1 }, (_, i) => (low + i) * step);
  return { ticks, min: low * step, max: high * step, precision: step < 1 ? (step < 0.1 ? 3 : 2) : step < 10 ? 1 : 0 };
}

/** Keyboard, mouse and touch inspection. A gap ends a path even though its running total is retained. */
export function Trace({ points, title, unit, axis, initialIndex, reference }: {
  points: Point[]; title: string; unit: string; axis: (i: number) => string;
  initialIndex?: number; reference?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, resize] = useState(720);
  const [index, select] = useState<number | null>(null);
  const id = useId().replace(/[^A-Za-z0-9]/g, "");
  useLayoutEffect(() => {
    const el = ref.current!;
    resize(el.clientWidth);
    const observer = new ResizeObserver(() => resize(el.clientWidth));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  const n = points.length;
  const last = points.map(p => p.value !== null).lastIndexOf(true);
  if (last < 0 || n < 2) return <p>No complete observations. Choose a different sample.</p>;
  const active = Math.min(n - 1, index ?? initialIndex ?? last);
  const p = points[active]!;
  const w = Math.max(180, width);
  const height = w < 450 ? 207 : 246;
  const left = w < 450 ? 46 : 58;
  const right = w - 10;
  const lower = height - 35;
  const s = scale(points);
  const x = (i: number) => left + i * (right - left) / (n - 1);
  const y = (v: number) => lower - (v - s.min) * (lower - 15) / (s.max - s.min);
  const segments: { a: number; b: number; d: string }[] = [];
  const gaps: { a: number; b: number }[] = [];
  for (const [i, point] of points.entries()) {
    if (point.value === null) {
      const prev = gaps.at(-1);
      if (prev && prev.b + 1 === i) prev.b = i;
      else gaps.push({ a: i, b: i });
      continue;
    }
    const current = segments.at(-1);
    const pos = x(i).toFixed(2) + " " + y(point.value).toFixed(2);
    if (current && current.b + 1 === i) { current.d += "L" + pos; current.b = i; }
    else segments.push({ a: i, b: i, d: "M" + pos });
  }
  const steps = reference !== undefined ? (w < 390 ? 2 : 4)
    : w < 300 ? 1 : w < 390 ? 2 : w < 650 ? 3 : 5;
  const tickIndices = Array.from({ length: steps + 1 }, (_, i) => Math.round(i * (n - 1) / steps));
  const locate = (clientX: number) => {
    const px = clientX - ref.current!.getBoundingClientRect().left;
    select(Math.min(n - 1, Math.max(0, Math.round((px - left) * (n - 1) / (right - left)))));
  };
  function move(e: KeyboardEvent) {
    const page = Math.ceil(n / 12);
    const next: Record<string, number> = { ArrowLeft: active - 1, ArrowRight: active + 1,
      ArrowUp: active + 1, ArrowDown: active - 1, Home: 0, End: n - 1, PageUp: active + page, PageDown: active - page };
    if (!Object.hasOwn(next, e.key)) return;
    e.preventDefault();
    select(Math.max(0, Math.min(n - 1, next[e.key]!)));
  }
  const cy = p.value === null ? null : y(p.value);
  return <div className="vl-trace">
    <div className="vl-plot" ref={ref} role="slider" aria-label={title} tabIndex={0}
         aria-valuemin={0} aria-valuemax={n - 1} aria-valuenow={active} aria-valuetext={p.label + ", " + p.detail}
         aria-describedby={id + "keys"} onKeyDown={move}
         onPointerDown={e => { locate(e.clientX); e.currentTarget.focus({ preventScroll: true }); }}
         onPointerMove={e => { if (e.pointerType === "mouse" || e.buttons) locate(e.clientX); }}>
      <svg width="100%" height={height} viewBox={`0 0 ${w} ${height}`} aria-hidden="true">
        <defs>
          <linearGradient id={id + "wash"} x2="0" y2="1">
            <stop offset="0" stopColor="var(--color-teal)" stopOpacity=".32" />
            <stop offset="1" stopColor="var(--color-teal)" stopOpacity=".035" />
          </linearGradient>
        </defs>
        {s.ticks.map(v => <g key={v}>
          <line x1={left} x2={right} y1={y(v)} y2={y(v)} className={v === 0 ? "vl-zero" : "vl-gridline"} />
          <text x={left - 9} y={y(v) + 4} textAnchor="end">{format(v, s.precision)}</text>
        </g>)}
        {tickIndices.map((i, j) => <text key={j} x={x(i)} y={height - 8} textAnchor={!j ? "start" : j === steps ? "end" : "middle"}>{axis(i)}</text>)}
        {gaps.map(({ a, b }) => <rect key={a} x={x(a) - 1} y={12} width={Math.max(2, x(b) - x(a) + 2)} height={lower - 12} fill="var(--color-amber)" opacity=".35" />)}
        {segments.map(({ a, b, d }) => <g key={a}>
          <path d={d + "L" + x(b) + " " + y(0) + "L" + x(a) + " " + y(0) + "Z"} fill={"url(#" + id + "wash)"} />
          <path d={d} fill="none" stroke="var(--color-teal)" strokeWidth={n > 100 ? 1.8 : 2.4} strokeLinejoin="round" />
        </g>)}
        {reference !== undefined && <line x1={left} x2={right} y1={y(reference)} y2={y(reference)}
          stroke="var(--color-amber)" strokeWidth="1.5" strokeDasharray="6 4" />}
        <line x1={x(active)} x2={x(active)} y1={10} y2={lower} stroke="var(--color-text-muted)" strokeDasharray="3 3" />
        {cy !== null && <circle cx={x(active)} cy={cy} r={5} fill="var(--color-surface)" stroke="var(--color-focus)" strokeWidth="2.5" />}
      </svg>
    </div>
    <div className="vl-inspect"><span>{p.label}</span><b>{p.detail}</b></div>
    <p className="vl-note" id={id + "keys"}>{unit} Drag or use arrow keys to inspect.</p>
  </div>;
}
