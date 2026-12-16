import comparison from "../../../../research/intraday/pairing/summary.json" with { type: "json" };
import { Table } from "./Table";
import { Toggle, type Selection } from "./Controls";
import { assets, count, format, pairingExample, periods, signed, sources } from "./study";

function Example({ c, set }: Selection) {
  const { high, low, product, joint } = pairingExample(c.ordering);
  const swapped = c.ordering === "swapped";
  return <div>
    <h3>Two shocks with equal weights</h3>
    <p>Each shock accounts for 30% of an hour’s variance. Swap their five-minute unwinds while keeping both averages fixed.</p>
    <Toggle label="Illustrative example" values={["matched", "swapped"] as const} selected={c.ordering}
      change={ordering => set({ ordering })} title={v => v === "matched" ? "Original" : "Swap unwinds"} />
    <div className="vl-match" role="img" aria-label={`Pressure 0.9 pairs with ${high}% unwind. Pressure 0.1 pairs with ${low}% unwind.`}>
      <div><span className="vl-cap">Pressure</span><b>0.9</b><b>0.1</b></div>
      <svg viewBox="0 0 100 80" preserveAspectRatio="none" aria-hidden="true">
        <path d={swapped ? "M0 20 C46 20 54 60 100 60" : "M0 20 H100"} />
        <path d={swapped ? "M0 60 C46 60 54 20 100 20" : "M0 60 H100"} strokeDasharray="5 4" />
      </svg>
      <div><span className="vl-cap">Unwind</span><b>80%</b><b>20%</b></div>
    </div>
    <div aria-live="polite" aria-atomic="true">
      <div className="vl-stat"><span>Joint reversal</span><b>{format(joint, 3)}</b></div>
      <div className="vl-stat"><span>Product of averages × weight</span><b>{format(product, 3)}</b></div>
      <div className="vl-stat"><span>Within-shock contribution</span><b>{signed(joint - product, 3)}</b></div>
    </div>
    <p className="vl-note">Joint reversal = 0.3 × (0.9 × {format(high / 100, 1)} + 0.1 × {format(low / 100, 1)}). This example only changes the illustration.</p>
  </div>;
}

export function Pairing({ c, set }: Selection) {
  const m = comparison.periods[c.period][c.h];
  const records = [["All four", m], ...assets.map(a => [a.slice(0, -4), m.markets[a]] as const)] as const;
  const wins = assets.filter(a => m.markets[a].split_vs_product > 0).length;
  return <section className="vl-slab">
    <div className="vl-between">
      <h2>Does it have to be the same shock?</h2>
      <a href={sources + "pairing.md"}>Exploratory follow-up ↗</a>
    </div>
    <p>A high-pressure hour with large reversals can look predictive even when the two occur on different moves. What do we learn by matching them?</p>
    <div className="vl-robust">
      <Example c={c} set={set} />
      <div className="vl-refits">
        <h3>Refits · {periods[c.period]} · {c.h}h</h3>
        <p><b>Product</b> uses the hourly averages and total shock weight. <b>Split</b> adds a separate coefficient for the part that depends on matching each shock to its own reversal.</p>
        <Table title="Loss reduction after separating the two terms">
          <thead><tr><th>Market</th><th>Product vs Reversal</th><th>Split vs Product</th></tr></thead>
          <tbody>{records.map(([name, r]) =>
            <tr key={name} className={name === "All four" ? "vl-chosen" : ""}>
              <th>{name}</th><td>{signed(r.product_vs_reversal, 4)}%</td><td>{signed(r.split_vs_product, 4)}%</td>
            </tr>)}</tbody>
        </Table>
        <p className="vl-note">Positive favours the first model. Split beat Product in {wins} of 4 markets. {count(m.many)} of {count(m.n)} hours had multiple shocks. All hours count.</p>
        <p className="vl-callout">We expected a negative coefficient in the original Reversal fit. The {count(m.negative.n)} forecasts with that sign contributed {signed(m.negative.contribution_pp, 4)} percentage points to its gain over Controls. The other {count(m.nonnegative.n)} contributed {signed(m.nonnegative.contribution_pp, 4)} points.</p>
      </div>
    </div>
    <p className="vl-note">The additional fits reuse the same data and penalty. Changing the variables also changes the effective shrinkage. The original four test decisions stand.</p>
  </section>;
}
