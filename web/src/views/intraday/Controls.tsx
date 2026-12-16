import { keys, horizons, periods, models, labels, type Change, type Choice } from "./study";

export type Selection = { c: Choice; set: Change };

export function Toggle<T extends string>({ label, values, selected, change, title }: {
  label: string; values: readonly T[]; selected: T; change: (value: T) => void;
  title: (value: T) => string;
}) {
  return <div className="vl-field" role="group" aria-label={label}>
    <span className="vl-cap">{label}</span>
    <div className="vl-toggle">{values.map(value => (
      <button type="button" key={value} aria-pressed={selected === value} onClick={() => change(value)}>{title(value)}</button>
    ))}</div>
  </div>;
}

export function Choose<T extends string>({ label, values, selected, change, title }: {
  label: string; values: readonly T[]; selected: T; change: (value: T) => void;
  title: (value: T) => string;
}) {
  return <label className="vl-field"><span className="vl-cap">{label}</span>
    <span className="vl-select">
      <select value={selected} onChange={e => change(e.target.value as T)}>
        {values.map(v => <option value={v} key={v}>{title(v)}</option>)}
      </select>
      <svg viewBox="0 0 14 10" width="14" height="10" aria-hidden="true"><path d="m2 2 5 5 5-5" stroke="currentColor" strokeWidth="1.7" fill="none"/></svg>
    </span>
  </label>;
}

export function PeriodChoice({ c, set }: Selection) {
  return <Toggle label="Sample" values={keys(periods)} selected={c.period} change={period => set({ period })} title={v => periods[v]} />;
}
export function HorizonChoice({ c, set }: Selection) {
  return <Toggle label="Horizon" values={horizons} selected={c.h} change={h => set({ h })} title={v => v === "1" ? "1 hour" : "6 hours"} />;
}
export function ModelChoice({ c, set }: Selection) {
  return <Choose label="Model" values={models} selected={c.model} change={model => set({ model })} title={v => labels[v]} />;
}

export function Figures({ entries }: { entries: [string, string, string?][] }) {
  return <dl className="vl-figures">{entries.map(([caption, number, note]) => (
    <div key={caption}><dt className="vl-cap">{caption}</dt><dd>{number}</dd>{note && <dd>{note}</dd>}</div>
  ))}</dl>;
}

export function Download({ label = "Export CSV", action }: { label?: string; action: () => void }) {
  return <button type="button" className="vl-quiet" onClick={action}>
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
      <path d="M8 1v9m-4-4 4 4 4-4M2 10v4h12v-4"/>
    </svg>{label}
  </button>;
}
