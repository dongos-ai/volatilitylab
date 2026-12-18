import packet from "../../../../research/intraday/quotes/summary.json" with { type: "json" };
import { Choose, Toggle, type Selection } from "./Controls";
import { Table } from "./Table";
import { assets, count, keys, pct, periods, signed, sources } from "./study";

const capital = { "10000": "10,000", "100000": "100,000", "1000000": "1,000,000" };
const dates = { all: "All 15 dates", ...periods };

export function Sizes({ c, set }: Selection) {
  const sample = packet.periods[c.dates];
  const p = sample.total;
  const estimate = p.capital[c.capital];
  const price = p.prices_bp.delayed;
  return <section className="vl-slab">
    <div className="vl-between"><h2>How often was enough size on display?</h2><a href={sources + "quotes.md"}>Quote check ↗</a></div>
    <p>This separate check uses hourly Reversal adjustments on Binance. It takes a new quote sample and fixes the trading rule. The controls below apply to this section alone.</p>
    <div className="vl-tools">
      <Toggle label="Account equity · USDT" values={keys(capital)} selected={c.capital} change={capital => set({ capital })} title={v => capital[v]} />
      <Choose label="Quote dates" values={keys(dates)} selected={c.dates} change={dates => set({ dates })} title={k => dates[k]} />
    </div>
    <div className="vl-pair">
      <div>
        <h3>At the decision time</h3>
        <p aria-live="polite">At {capital[c.capital]} USDT, <b>{pct(estimate.rate,2)}</b> of requests fit on the displayed side of the best quote. Each request only changes the existing position by the amount needed to reach the target.</p>
        <Table title="Requested adjustments and quoted sizes">
          <thead><tr><th>Market</th><th>Requests</th><th>Fit</th><th>Share</th></tr></thead>
          <tbody>{[...assets, "all" as const].map(k => {
            const r = k === "all" ? p : sample.markets[k];
            const x = r.capital[c.capital];
            return <tr key={k} className={k === "all" ? "vl-chosen" : ""}>
              <th>{k === "all" ? "All" : k.replace("USDT","")}</th><td>{count(r.requests)}</td><td>{count(x.fit)}</td><td>{pct(x.rate)}</td>
            </tr>;
          })}</tbody>
        </Table>
        <p className="vl-note">Among {count(p.hours)} hourly decisions, {p.hours - p.decision.fresh} lack a valid quote at most two seconds old. Another {p.no_change} require no adjustment. The opening price never enters current sizing.</p>
      </div>
      <div>
        <h3>One minute later</h3>
        <p>Keep the same direction and quantity. Restrict both counts to the {count(p.paired)} requests with two usable quotes. Sufficient size can disappear or become available.</p>
        <Table title="Changes in displayed size">
          <thead><tr><th>At decision</th><th>Enough later</th><th>Too little later</th></tr></thead>
          <tbody><tr><th>Enough</th><td>{count(estimate.both)}</td><td>{count(estimate.lost)}</td></tr>
            <tr><th>Too little</th><td>{count(estimate.gained)}</td><td>{count(estimate.neither)}</td></tr></tbody>
        </Table>
        <p className="vl-callout">The matched share goes from {pct(estimate.paired_rate,2)} to {pct(estimate.delayed_rate,2)}. The delayed side price relative to the original midpoint ranges from {signed(price.p05,2)} to {signed(price.p95,2)} bp between the 5th and 95th percentiles. Positive means adverse.</p>
        <p className="vl-note">These are marginal quotes. The study cannot establish execution, queue priority, market impact or a price for the remaining quantity.</p>
      </div>
    </div>
  </section>;
}
