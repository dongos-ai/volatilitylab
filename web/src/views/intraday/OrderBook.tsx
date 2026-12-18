import { Table } from "./Table";
import depth from "../../../../research/intraday/depth/summary.json" with { type: "json" };
import { Figures, Toggle, type Selection } from "./Controls";
import { count, keys, pct, samples, signed, sources, tape } from "./study";

const venues = { binance: "Binance", kraken: "Kraken" };
const variants = { primary: "Prior only", post: "Also require later quotes", disjoint: "Spaced events" };
const metricLabels = { now: "Just before", lag: "5 min earlier", contrast: "Difference" };

export function OrderBook({ c, set }: Selection) {
  const variant = c.book;
  const d = depth.totals;
  return <>
    <div className="vl-tools">
      <Toggle label="Held-out event selection" values={keys(variants)} selected={variant} change={book => set({ book })} title={k => variants[k]} />
      <a href={sources + "depth-plan.md"}>Fixed timing test ↗</a>
    </div>
    <Figures entries={[
      ["Observed messages", count(d.trades + d.quotes), "Held-out trades and quotes"],
      ["Shocks", count(d.shocks), "Trailing one-hour baseline"],
      ["Paired quotes", count(d[variant]), variants[variant]],
      ["In correlations", count(depth.venues.binance[variant].included_pairs + depth.venues.kraken[variant].included_pairs), "After direction checks"],
    ]} />
    <div className="vl-pair">
      {keys(venues).map(k => {
        const g = depth.venues[k][variant];
        const negative = Object.values(g.by_date).filter(v => v.contrast < 0).length;
        return <section className="vl-slab" key={k}>
          <div className="vl-between"><h2>{venues[k]}</h2><span className="vl-tag">{count(g.included_pairs)} observations</span></div>
          <p>Rank correlation between pressure and relative depth on the side prices move toward. Negative values indicate a thinner side.</p>
          <div className="vl-bars vl-depth">
            {keys(metricLabels).map(metric => {
              const value = g.mean[metric];
              return <div key={metric} className="vl-bar"><b>{metricLabels[metric]}</b>
                <div aria-hidden="true"><span className={value >= 0 ? "vl-pos" : "vl-neg"} style={{ width: 50 * Math.min(1, Math.abs(value) / .2) + "%" }} /></div>
                <strong>{signed(value, 4)}</strong>
              </div>;
            })}
          </div>
          <p>Difference is negative on <b>{negative} of {g.dates} dates</b>. Omitting one date at a time gives {signed(g.omit_range.contrast[0]!)} to {signed(g.omit_range.contrast[1]!)}.</p>
          <Table title="Timing by market"><thead><tr><th>Asset</th><th>Days</th><th>Before</th><th>Earlier</th><th>Gap</th></tr></thead>
            <tbody>{keys(g.by_asset).map(a => {
              const entry = g.by_asset[a];
              return <tr key={a}><th>{a}</th><td>{entry.dates}</td><td>{signed(entry.mean.now)}</td><td>{signed(entry.mean.lag)}</td><td>{signed(entry.mean.contrast)}</td></tr>;
            })}</tbody>
          </Table>
        </section>;
      })}
    </div>
    <section className="vl-slab">
      <h2>Two observations of the same book</h2>
      <p>For an upward shock, divide the displayed value at the best ask by the value at the best bid. Reverse the ratio for a downward shock. Use the log of this ratio immediately before the shock minute, then five minutes earlier with the same direction. Both quotes must have arrived strictly before their boundaries and be at most two seconds old.</p>
      <p>Rank within instrument, date and direction. A direction needs at least eight pairs and variation in both measures. Give both directions equal weight, then instruments, then dates. The main test uses 16 new dates on each venue. Market conditions and instruments overlap.</p>
      <p className="vl-callout">A negative timing difference supports a short-lived association. It cannot identify the cause or guarantee a fill. Restricting the sample to spaced events leaves only six ETH dates on Kraken, where the immediate sign flips.</p>
    </section>
    <section className="vl-slab">
      <div className="vl-between"><h2>The original absolute-depth check</h2><a href={sources + "tape.md"}>First study ↗</a></div>
      <p>The first sample uses different dates and a full hour of trades to identify a shock. It measures the value displayed on one side in isolation. Three snapshots are required, including one after the five-minute response. Change the quote-age limit to see how selection shifts.</p>
      <Toggle label="Original sample · maximum quote age" values={keys(samples)} selected={c.age} change={age => set({ age })} title={v => samples[v]} />
      <Table title="Absolute depth results">
        <thead><tr><th>Venue</th><th>Matches</th><th>Fraction</th><th>Depth</th><th>Spread</th><th>Undo</th><th>Midpoint</th></tr></thead>
        <tbody>{keys(venues).map(k => {
          const r = tape.venues[k][c.age];
          return <tr key={k}><th>{venues[k]}</th><td>{count(r.n)}</td><td>{pct(r.n / tape.venues[k].totals.shocks)}</td>
            <td>{signed(r.rho_depth, 4)}</td><td>{signed(r.rho_spread, 4)}</td><td>{signed(r.rho_reversal, 4)}</td><td>{signed(r.rho_midpoint, 4)}</td></tr>;
        })}</tbody>
      </Table>
      <p className="vl-note">Fractions use all qualifying shocks as denominator. Cells from Depth onward are mean rank correlations with pressure. Missing correlations, including fixed spreads, are excluded. The disjoint check retains a two-second limit and separates shocks by at least six minutes.</p>
    </section>
  </>;
}
