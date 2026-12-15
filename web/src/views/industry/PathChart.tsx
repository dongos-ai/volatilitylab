import { useId, useState } from "react";
import { labels, series, signed, type Comparator, type Panel } from "./study";

const month = new Intl.DateTimeFormat("en-US", { month: "short", year: "numeric", timeZone: "UTC" });
const dateText = (date: string): string => month.format(new Date(date + "T00:00:00Z"));

function rangeFor(values: number[]) {
  const low = Math.min(0, ...values);
  const high = Math.max(0, ...values);
  const raw = (high - low || 1) / 5;
  const scale = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 2.5, 5, 10].find((n) => n * scale >= raw) ?? 10) * scale;
  const lower = Math.floor(low / step) * step;
  const upper = Math.max(lower + step, Math.ceil(high / step) * step);
  return { lower, upper, ticks: Array.from({ length: 1 + Math.round((upper - lower) / step) }, (_, i) => lower + i * step) };
}

/** A native slider overlays the plot so every month can also be explored by keyboard or touch. */
export function PathChart({ panel, vs }: { panel: Panel; vs: Comparator }) {
  const id = useId();
  const data = series(panel, vs);
  const last = data.length - 1;
  const [selected, setSelected] = useState(last);
  const active = data[selected]!;
  const { lower, upper, ticks } = rangeFor(data.map((d) => d.y));
  const x = (i: number) => (i / last) * 100;
  const y = (v: number) => ((upper - v) / (upper - lower)) * 100;
  const zero = y(0);
  const line = data.map((d, i) => (i ? "L" : "M") + x(i) + " " + y(d.y)).join("");
  const area = line + "L100 " + zero + "L0 " + zero + "Z";
  const alt = `${dateText(active.date)}, cumulative QLIKE difference ${signed(active.y, 2)}`;
  const up = "var(--color-teal)";
  const down = "var(--color-amber)";
  const crisis = data.findIndex((point) => point.date.startsWith("2020-03"));
  return (
    <figure className="is-path" aria-labelledby={id + "-title"}>
      <div className="is-chart-title">
        <div>
          <h2 id={id + "-title"}>Cumulative loss difference</h2>
          <p>Monthly snapshots of daily QLIKE differences</p>
        </div>
        <div className="is-readout" aria-hidden="true">
          <span>{dateText(active.date)}</span>
          <strong className={active.y > 0 ? "is-positive" : "is-negative"}>{signed(active.y, 2)}</strong>
        </div>
      </div>
      <div className="is-plot">
        {ticks.map((tick) => (
          <div key={tick} className={`is-guide${tick === 0 ? " is-zero" : ""}`} style={{ top: y(tick) + "%" }} aria-hidden="true">
            <span>{tick > 0 ? "+" : ""}{tick}</span>
          </div>
        ))}
        {data.map(({ date }, i) => {
          const year = Number(date.slice(0, 4));
          if (!(i === 0 || i === last || (date.slice(5, 7) === "01" && year % 5 === 0))) return null;
          return <span aria-hidden="true" className="is-tick" key={date} style={{ left: x(i) + "%" }}>{year}</span>;
        })}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            {([["up", up, "0%", "100%"], ["down", down, "100%", "0%"]] as const).map(([key, color, y1, y2]) => (
              <linearGradient key={key} id={id + key} x1="0%" x2="0%" y1={y1} y2={y2}>
                <stop offset="0%" stopColor={color} stopOpacity=".33" />
                <stop offset="100%" stopColor={color} stopOpacity=".02" />
              </linearGradient>
            ))}
            <clipPath id={id + "above"}><rect x="-1" y="-1" width="102" height={zero + 1} /></clipPath>
            <clipPath id={id + "below"}><rect x="-1" y={zero} width="102" height={101 - zero} /></clipPath>
          </defs>
          {([["above", up, "up"], ["below", down, "down"]] as const).map(([key, color, gradient]) => (
            <g key={key} clipPath={`url(#${id}${key})`}>
              <path d={area} fill={`url(#${id}${gradient})`} />
              <path d={line} fill="none" stroke={color} strokeWidth="2.25" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
            </g>
          ))}
        </svg>
        {crisis >= 0 && <div className="is-event" style={{ left: x(crisis) + "%" }} aria-hidden="true"><span>Mar 2020</span></div>}
        <div className="is-cursor" style={{ left: x(selected) + "%" }} aria-hidden="true">
          <i style={{ top: y(active.y) + "%", background: active.y > 0 ? up : down }} />
        </div>
        <input
          className="is-scrub" type="range" min={0} max={last} value={selected}
          aria-label="Month on the cumulative loss chart" aria-valuetext={alt}
          aria-describedby={id + "-desc"}
          onChange={(e) => setSelected(Number(e.currentTarget.value))}
          onPointerMove={(e) => {
            if (e.pointerType !== "mouse") return;
            const box = e.currentTarget.getBoundingClientRect();
            setSelected(Math.max(0, Math.min(last, Math.round((e.clientX - box.left) / box.width * last))));
          }}
          onPointerLeave={(e) => {
            if (e.pointerType === "mouse" && !e.currentTarget.matches(":focus-visible")) setSelected(last);
          }}
        />
      </div>
      <figcaption id={id + "-desc"}>
        <span><i className="is-swatch is-positive" />Above zero favours peers</span>
        <span><i className="is-swatch is-negative" />Below zero favours {vs === "own" ? "own history" : labels[vs]}</span>
      </figcaption>
    </figure>
  );
}
