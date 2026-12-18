import evidence from "../../../../research/intraday/influence/summary.json" with { type: "json" };
import { Toggle, type Selection } from "./Controls";
import { count, format, keys, signed, sources } from "./study";
import { Table } from "./Table";

const choices = { baseline: "All labels", event_removed: "Omit shock", placebo: "Omit placebo" };
const methods = { controls: "Controls", reversal: "Reversal" };

export function Influence({ c, set }: Selection) {
  const fit = c.experiment;
  const model = c.caseModel;
  const models = evidence.models[model];
  const chosen = models[fit];
  const { tape, fit: training, cohort } = evidence;
  const maximum = Math.max(...cohort.daily.map(row => row[model]));
  return <section className="vl-slab">
    <div className="vl-between"><h2>Six labels behind a failed forecast</h2><a href={sources + "influence.md"}>AVAX case study ↗</a></div>
    <p>On 10 October 2025, one extreme hour fed six overlapping training outcomes. Together they accounted for {format(training.event_label_share_pct, 1)}% of the sum of six-hour training variances at the 12 October refit. The model then forecast too little risk.</p>
    <div className="vl-robust">
      <div>
        <Toggle label="AVAX · six-hour forecast" values={keys(methods)} selected={model} title={k => methods[k]} change={caseModel => set({ caseModel })}/>
        <h3>Daily QLIKE in the original run</h3>
        <div className="vl-bars">
          {cohort.daily.map(row => <div className="vl-bar vl-daily" key={row.date}>
            <b>{row.date.slice(-2)} Oct</b>
            <div aria-hidden="true"><span style={{ width: (100 * row[model] / maximum) + "%" }} /></div>
            <strong>{format(row[model], 3)}</strong>
          </div>)}
        </div>
        <p className="vl-note">UTC target dates. The extreme hour remained in the one-week predictor for {training.exposed_n} cutoffs after refitting. When it rolled out, the {methods[model]} variance forecast rose {format(models.baseline.expiry_multiplier,1)}× without a new fit.</p>
      </div>
      <div>
        <Toggle label="Training sensitivity · after the fact" values={keys(choices)} selected={fit} title={k => choices[k]} change={experiment => set({ experiment })}/>
        <h3>Same forecast week, different training labels</h3>
        <Table title="Weekly refit sensitivity"><thead><tr><th>Training</th><th>Rows</th><th>7-day slope</th><th>QLIKE</th></tr></thead>
          <tbody>{keys(choices).map(k => <tr key={k} className={fit === k ? "vl-chosen" : ""}>
            <th>{choices[k]}</th><td>{count(models[k].n)}</td><td>{signed(models[k].slope_168)}</td><td>{format(models[k].loss, 3)}</td>
          </tr>)}</tbody>
        </Table>
        <p aria-live="polite" className="vl-callout">For {methods[model]}, {choices[fit].toLowerCase()} gives mean loss {format(chosen.exposed_loss, 3)} while the shock remains in the seven-day feature and {format(chosen.recovered_loss, 3)} after it rolls out.</p>
        <p className="vl-note">Omit shock removes the six outcomes containing that hour. The placebo removes six observations exactly one week earlier. All three runs use the same 168 starts from 12 October at 01:00 UTC, one hour later than the calendar chart.</p>
      </div>
    </div>
    <p><b>Was the price an archive error?</b> All {count(tape.synced_minutes)} minute candles reconcile with {count(tape.trades)} individual trades. A cluster of {count(tape.timestamp_trades)} trades at one timestamp spanned {count(tape.levels)} price levels. The next trade was {format(Math.abs(tape.boundary_return_pct), 2)}% lower, just {format(tape.gap_ms,1)} ms later. Trade records alone cannot establish a single initiating order.</p>
  </section>;
}
