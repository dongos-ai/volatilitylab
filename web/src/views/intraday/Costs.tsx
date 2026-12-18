import { Sizes } from "./Sizes";
import { Table } from "./Table";
import { saveScores } from "../industry/export";
import { Download, ModelChoice, PeriodChoice, Toggle, type Selection } from "./Controls";
import { Trace } from "./Trace";
import { account, assets, fees, format, labels, signed, sources } from "./study";

export function Costs({ c, set }: Selection) {
  const { scope, baseline, paid, band, selected, table } = account(c);
  const m = selected.mean;
  const change = (cost: typeof fees[number]) => set({ cost, band: "off" });
  const series = selected.wealth.map((v, i) => ({
    label: scope.months[i]!, value: 100 * (v - 1),
    detail: signed(100 * (v - 1), 2) + "% cumulative",
  }));
  function exportRows() {
    const csv = ["sample,model,fee_bps,band_pp,market,net_return_pct,annual_risk_pct,annual_turnover,max_drawdown_pct"];
    for (const row of [...table, band]) {
      for (const symbol of assets) {
        const r = row.markets[symbol];
        csv.push([c.period, row.model, row.bps, row === band ? 5 : 0, symbol, r.return_pct, r.risk_pct, r.annual_turnover, r.max_drawdown_pct].join(","));
      }
    }
    saveScores(csv.join("\n") + "\n", "volatilitylab-costs-" + c.period + "-" + c.model + ".csv");
  }
  return <>
    <div className="vl-tools">
      <PeriodChoice c={c} set={set} /><ModelChoice c={c} set={set} />
      <Toggle label="One-way cost (bp)" values={fees} selected={c.cost} change={change} title={v => v} />
      <Download action={exportRows} />
    </div>
    <div className="vl-feature">
      <section className="vl-drawing">
        <div className="vl-between"><h2>Return after costs</h2><span className="vl-tag">Simulation</span></div>
        <p>{labels[c.model]} · {c.cost} bp each way · {c.band === "on" ? "5 pp rebalancing threshold" : "hourly rebalancing"} · 30% target risk</p>
        <Trace key={[c.period, c.cost, c.band, c.model].join()} title="Inspect mean cumulative returns by month" points={series}
          unit="Mean cumulative return (%) by month across four separate accounts." axis={i => scope.months[i]!} />
      </section>
      <section className="vl-readout" aria-live="polite">
        <div className="vl-kicker">{c.cost === "0" ? "Gross result" : "Net result"} · {labels[c.model]}</div>
        <div className={"vl-big" + (m.return_pct < 0 ? " vl-loss" : "")}>{signed(m.return_pct, 2)}<span>%</span></div>
        <p>Mean cumulative return</p>
        <div className="vl-stat"><span>Realised risk</span><b>{format(m.risk_pct)}%</b></div>
        <div className="vl-stat"><span>Turnover / year</span><b>{format(m.annual_turnover, 1)}×</b></div>
        <div className="vl-stat"><span>Mean max drawdown</span><b>{format(m.max_drawdown_pct)}%</b></div>
        <div className="vl-stat"><span>Monthly target miss</span><b>{format(m.monthly_gap_pp)} pp</b></div>
        <div className="vl-verdict">With hourly adjustments, the gross return of {signed(baseline.mean.return_pct, 2)}% becomes {signed(paid.mean.return_pct, 2)}% at {c.cost} bp.</div>
      </section>
    </div>
    <p className="vl-caption vl-note">A basis point (bp) is 0.01%. Costs are assumptions applied to traded value. All figures average separately funded accounts. The combined drawdown of a portfolio would differ.</p>
    <div className="vl-pair">
      <section className="vl-slab">
        <h2>Cost sensitivity</h2>
        <p>Hourly rebalancing to the forecast weight. All scenarios use identical marks and signals.</p>
        <Table title="Expense per turnover"><thead><tr><th>Cost</th><th>Return</th><th>Risk</th><th>Fee drag</th></tr></thead>
          <tbody>{table.map(row => <tr key={row.bps} className={row === selected ? "vl-chosen" : ""}>
            <th>{row.bps} bp</th><td>{signed(row.mean.return_pct, 2)}%</td><td>{format(row.mean.risk_pct)}%</td>
            <td>{format(row.mean.fee_drag_pp, 1)} pp</td>
          </tr>)}</tbody></Table>
        <p className="vl-note">Fee drag compares terminal returns with and without costs. The difference includes compounding.</p>
      </section>
      <section className="vl-slab">
        <h2>Skip small adjustments</h2>
        <p>At 5 bp, skip changes of up to five percentage points between nonzero weights. Moves to and from cash always execute. Check the turnover and risk trade-off.</p>
        <Table title="Two rules at five basis points">
          <thead><tr><th>Rule</th><th>Return</th><th>Turnover / yr</th><th>Risk</th></tr></thead>
          <tbody>{[table.find(x => x.bps === 5)!, band].map((row, i) => <tr key={i} className={row === selected ? "vl-chosen" : ""}>
            <th>{i ? "5 pp band" : "Hourly"}</th><td>{signed(row.mean.return_pct, 2)}%</td>
            <td>{format(row.mean.annual_turnover, 1)}×</td><td>{format(row.mean.risk_pct)}%</td>
          </tr>)}</tbody></Table>
        <button className="vl-action" type="button" onClick={() => set({ cost: "5", band: c.band === "on" ? "off" : "on" })}>
          {c.band === "on" ? "Show hourly path" : "Show 5 pp band path"} at 5 bp
        </button>
      </section>
    </div>
    <section className="vl-slab">
      <div className="vl-between"><h2>Four individual accounts</h2><a href={sources + "economics.md"}>Execution rules ↗</a></div>
      <p>The one-hour forecast sets an allocation of 30% divided by predicted volatility, capped at 100%. The account trades at the next observed hourly open after the information gap. A missing signal requests cash. A missing open delays execution. No interest, leverage or short positions.</p>
      <Table title="Individual returns and risk"><thead><tr><th>Market</th><th>Return</th><th>Risk</th><th>Turnover / yr</th><th>Drawdown</th></tr></thead>
        <tbody>{assets.map(a => {
          const r = selected.markets[a];
          return <tr key={a}><th>{a.replace("USDT", "")}</th>
            <td>{signed(r.return_pct, 2)}%</td><td>{format(r.risk_pct)}%</td>
            <td>{format(r.annual_turnover, 1)}×</td><td>{format(r.max_drawdown_pct)}%</td>
          </tr>;
        })}</tbody></Table>
      <p>Open prints may be unavailable at size. The simulation includes drift, fees, entry and liquidation. It does not estimate queue position, impact or actual execution prices.</p>
    </section>
    <Sizes c={c} set={set} />
  </>;
}
