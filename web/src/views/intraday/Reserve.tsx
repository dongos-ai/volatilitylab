import study from "../../../../research/intraday/reserve/summary.json" with { type: "json" };
import { Toggle, type Selection } from "./Controls";
import { Table } from "./Table";
import { count, format, keys, outcomes, reserveExample, reserveSamples, signed, sources } from "./study";

const policies = {
  har: "HAR", switch: "Switch on every Gap", up: "Raise only",
  reserve: "Limited · 7 hours", late: "Limited · 8 hours",
};

export function Reserve({ c, set }: Selection) {
  const demo = reserveExample(c.outcome);
  const sample = study.pooled[c.reserveSample];
  return <section className="vl-slab vl-reserve">
    <div className="vl-between">
      <h2>How much can a false alarm cost?</h2>
      <a href={sources + "reserve.md"}>Proof and counterexample ↗</a>
    </div>
    <p>Suppose Controls predicts variance of 1 and Trailing suggests 2. Raising the forecast can help in a shock and hurt on a quiet day. We can limit the cumulative extra QLIKE loss to <b>log 2 ≈ 0.693</b> per market from the start of the test.</p>
    <div className="vl-robust">
      <div>
        <h3>Try two warnings seven hours apart</h3>
        <p>Split the allowance equally across seven balances. With one balance the first warning raises 1 to <b>{format(demo.issued, 4)}</b> and spends {format(demo.debit, 4)}. The one-hour gap and six-hour target delay the outcome by seven hours.</p>
        <Toggle label="First outcome" values={keys(outcomes)} selected={c.outcome}
          change={outcome => set({ outcome })} title={k => outcomes[k]} />
        <div aria-live="polite" aria-atomic="true">
          <p className="vl-callout">{demo.extra === null
            ? "The first outcome is missing. The charge stands and there is no loss to score."
            : <>Realised variance is {demo.ratio}. The first change {demo.extra > 0 ? "costs" : "saves"} <b>{format(Math.abs(demo.extra), 4)}</b> QLIKE compared with Controls.</>}</p>
          <p>{demo.ratio === null
            ? <>The empty balance leaves the next forecast unchanged at <strong>1.0000</strong>.</>
            : <>The balance receives {format(demo.credit, 4)}. If the same two forecasts recur, the next warning can raise 1 to <strong>{format(demo.next, 4)}</strong>.</>}</p>
        </div>
        <p className="vl-note">A missing outcome can exhaust a balance. Earlier savings can also fund a later loss above 0.693. The bound covers the running total across all scored issues. It gives no limit on trading losses.</p>
      </div>
      <div>
        <h3>Does limiting the change help?</h3>
        <p>The original 2022 test <b>remains unresolved</b>. Three bars in the 2021 archives ran past their minute. The exploratory replay drops four minutes and still loses to Controls.</p>
        <Toggle label="Gap warning replay" values={keys(reserveSamples)} selected={c.reserveSample}
          change={reserveSample => set({ reserveSample })} title={k => reserveSamples[k]} />
        <p aria-live="polite" className="vl-note">{count(sample.scored)} six-hour scores. Controls mean QLIKE {format(sample.means.controls, 6)}.
          {" "}{c.reserveSample === "outside" ? "Excludes 12–18 October 2025 after settlement. No separate bound applies." :
            c.reserveSample === "earlier" ? "Exploratory exclusion only." : "Includes the AVAX shock week."}</p>
        <Table title="All observed outcomes under the Gap rule">
          <thead><tr><th>Forecast</th><th>Mean QLIKE</th><th>Gain</th></tr></thead>
          <tbody>{keys(policies).map(k => <tr key={k} className={k === "reserve" ? "vl-chosen" : ""}>
            <th>{policies[k]}</th><td>{format(sample.means[k], 6)}</td><td>{signed(sample.gain_pct[k], 4)}%</td>
          </tr>)}</tbody>
        </Table>
        <p className="vl-note">A positive gain means lower loss than Controls. This separate test uses Gap alone and every observed target, including incomplete days. The eight-hour rule also splits the allowance eight ways. <a href={sources + "quality.md"}>Check the archives ↗</a></p>
      </div>
    </div>
  </section>;
}
