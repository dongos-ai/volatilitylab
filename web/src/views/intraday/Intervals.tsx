import { IntervalAudit } from "./IntervalAudit";
import { Table } from "./Table";
import { Choose, Figures, HorizonChoice, ModelChoice, PeriodChoice, Toggle, type Selection } from "./Controls";
import { count, format, keys, labels, pct, probabilities, regimes, results, signed, sources } from "./study";

export function Intervals({ c, set }: Selection) {
  const p = results.periods[c.period].panels[c.h];
  const sample = c.state === "all" ? p.distributions : p.by_state[c.state];
  const n = c.state === "all" ? p.n : p.states[c.state].n;
  const prediction = sample[c.model];
  const baseline = sample.unconditional;
  const rate = prediction.coverage[c.level];
  const ref = baseline.coverage[c.level];
  return <>
    <div className="vl-tools">
      <PeriodChoice c={c} set={set} /><HorizonChoice c={c} set={set} /><ModelChoice c={c} set={set} />
      <Choose label="State at cutoff" values={keys(regimes)} selected={c.state} change={state => set({ state })} title={v => regimes[v]} />
      <Toggle label="Nominal interval" values={["50","80","90"] as const} selected={c.level} change={level => set({ level })} title={v => v + "%"} />
    </div>
    <Figures entries={[
      ["Inside interval", pct(rate.rate), signed(100 * rate.rate - +c.level, 2) + " pp vs nominal"],
      ["Mean width", format(rate.width_pp) + " pp", "Volatility points"],
      ["Mean pinball loss", format(prediction.pinball_pp, 3), "Lower is better"],
      ["Market-hours", count(n), regimes[c.state]],
    ]} />
    <div className="vl-pair">
      <section className="vl-slab">
        <h2>Do the quantiles line up?</h2>
        <p>Each dot shows how often volatility fell at or below the forecast quantile. The line marks perfect calibration. At the median, about half the observations should fall below.</p>
        <div className="vl-cal" role="img" aria-label="Observed quantile frequencies against nominal levels. Exact values follow.">
          <svg viewBox="0 0 345 260" aria-hidden="true">
            {[0, .25, .5, .75, 1].map(v => <g key={v}>
              <line x1={47} x2={321} y1={223 - 210*v} y2={223 - 210*v} className="vl-gridline" />
              <text x={39} y={227 - 210*v} textAnchor="end">{pct(v,0)}</text>
              <text y={244} x={47 + 274*v} textAnchor="middle">{pct(v,0)}</text>
            </g>)}
            <line x1={47} y1={223} x2={321} y2={13} stroke="var(--color-text-muted)" strokeDasharray="3 3"/>
            {probabilities.map(k => {
              const x = 47 + 274 * (+k.slice(1) / 100);
              const y = 223 - 210*baseline.hit[k];
              return <g key={k}><rect x={x-4.5} y={y-4.5} width={9} height={9} strokeWidth={1.7} fill="none" stroke="var(--color-amber)"/>
                <circle cx={x} cy={223 - 210*prediction.hit[k]} r={3.6} fill="var(--color-teal)" /></g>;
            })}
          </svg>
        </div>
        <div className="vl-legend"><span>● {labels[c.model]}</span><span>□ Unconditional</span></div>
        <p className="vl-note">Horizontal axis shows nominal quantiles. Vertical axis shows observed frequency.</p>
      </section>
      <section className="vl-slab">
        <h2>Seven probability levels</h2>
        <p>A 60-day window of matured variance ratios scales each forecast. The unconditional comparison uses the same clock and the distribution of past outcomes alone.</p>
        <Table title="Observed frequencies">
          <thead><tr><th>Level</th><th>{labels[c.model]}</th><th>Uncond.</th><th>Pinball</th></tr></thead>
          <tbody>{probabilities.map(k => {
            const q = +k.slice(1);
            const boundary = Math.abs(q - 50) === +c.level / 2;
            return <tr key={k} className={boundary ? "vl-chosen" : ""}><th>{q}%</th><td>{pct(prediction.hit[k],2)}</td>
              <td>{pct(baseline.hit[k],2)}</td><td>{format(prediction.pinball[k], 3)}</td></tr>;
          })}</tbody>
        </Table>
        <p className="vl-note">Highlighted endpoints define the central {c.level}% interval. Pinball weights overestimates and underestimates by the selected probability.</p>
      </section>
    </div>
    <section className="vl-slab">
      <div className="vl-between"><h2>What gets lost in the average?</h2><a href={sources + "diagnostics.md"}>State definition ↗</a></div>
      <p>For {regimes[c.state].toLowerCase()}, the unconditional interval covers {pct(ref.rate)} with a width of {format(ref.width_pp)} percentage points. Better coverage can come from wider bands. Compare both measures.</p>
      <Table title="Interval coverage by regime">
        <thead><tr><th>At cutoff</th><th>Cases</th><th>{labels[c.model]}</th><th>Width</th><th>Uncond.</th><th>Width</th></tr></thead>
        <tbody>{keys(regimes).map(s => {
          const rows = s === "all" ? p.distributions : p.by_state[s];
          const a = rows[c.model].coverage[c.level];
          const b = rows.unconditional.coverage[c.level];
          return <tr key={s} className={s === c.state ? "vl-chosen" : ""}>
            <th><button type="button" onClick={() => set({ state: s })} aria-pressed={s === c.state}>{regimes[s]}</button></th>
            <td>{count(s === "all" ? p.n : p.states[s].n)}</td><td>{pct(a.rate)}</td>
            <td>{format(a.width_pp,1)} pp</td><td>{pct(b.rate)}</td><td>{format(b.width_pp,1)} pp</td>
          </tr>;
        })}</tbody>
      </Table>
      <p>High volatility means the last day’s variance exceeded its recent 75th percentile at the forecast cutoff. Overlapping horizons and changing market conditions limit what these empirical rates can guarantee.</p>
    </section>
    <IntervalAudit c={c} />
  </>;
}
