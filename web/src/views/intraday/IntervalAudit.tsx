import study from "../../../../research/intraday/intervals/summary.json" with { type: "json" };
import { count, format, keys, pct, periods, regimes, signed, sources, type Choice } from "./study";
import { Table } from "./Table";

const names = { reversal: "Reversal", har: "HAR", unconditional: "Unconditional", matched: "Matched history" };

export function IntervalAudit({ c }: { c: Choice }) {
  const evidence = study.periods[c.period][c.h][c.state];
  const { models, score_gaps: gaps } = evidence;
  return <section className="vl-slab">
    <div className="vl-between">
      <h2>Does widening the range explain the result?</h2>
      <a href={sources + "intervals.md"}>Interval audit ↗</a>
    </div>
    <p><strong>Separate 80% check</strong> · {periods[c.period]} · {c.h}h · {regimes[c.state]} · {count(evidence.n)} cases.</p>
    <p>This follow-up keeps the bands and methods fixed. Only the sample, horizon and state selectors apply. Each score adds the width to ten times the distance an outcome lands outside the band. Lower scores are better.</p>
    <Table title="Fixed 80% interval scores"><thead>
      <tr><th>Method</th><th>Coverage</th><th>95% interval</th><th>Width</th><th>Low miss¹</th><th>High miss¹</th><th>Score</th></tr>
    </thead><tbody>{keys(names).map(k => {
      const r = models[k];
      return <tr key={k} className={k === "reversal" ? "vl-chosen" : ""}>
        <th>{names[k]}</th><td>{pct(r.coverage,2)}</td><td>{pct(r.coverage_ci[0]!)} – {pct(r.coverage_ci[1]!)}</td>
        <td>{format(r.width_pp)}</td><td>{format(r.below_pp)}</td><td>{format(r.above_pp)}</td><td>{format(r.score_pp,3)}</td>
      </tr>;
    })}</tbody></Table>
    <p className="vl-note">¹ Average penalties for observations below and above the interval. Width, penalties and scores use annualised volatility percentage points.</p>
    <div className="vl-robust">
      <div>
        <h3>The same history for both methods</h3>
        <p>When a past forecast is missing, its outcome can still inform the unconditional distribution. The matched version keeps only the hours used to calibrate Reversal.</p>
        <p>{evidence.extra_cases > 0 ?
          "In " + count(evidence.extra_cases) + " cases the unconditional history had more data, up to " + count(evidence.max_extra) + " extra observations." :
          "The two historical samples are identical for this selection."}</p>
      </div>
      <div>
        <h3>Paired scores against Reversal</h3>
        <Table title="Score differences"><thead><tr><th>Comparator</th><th>Mean gap</th><th>95% interval</th></tr></thead>
          <tbody>{keys(gaps).map(k => {
            const r = gaps[k];
            return <tr key={k}><th>{names[k]}</th><td>{signed(r.mean_pp)}</td>
              <td>[{signed(r.ci_pp[0]!)}, {signed(r.ci_pp[1]!)}]</td></tr>;
          })}</tbody>
        </Table>
        <p className="vl-note">Positive favours Reversal. Pointwise 95% ranges use 9,999 samples of 14-day blocks. This analysis followed inspection of the results. It is descriptive.</p>
      </div>
    </div>
  </section>;
}
