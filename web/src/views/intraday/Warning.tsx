import evidence from "../../../../research/intraday/warning/summary.json" with { type: "json" };
import { Toggle, type Selection } from "./Controls";
import { Table } from "./Table";
import { count, dateLabel, format, keys, signed, sources, warningRules } from "./study";

const samples = {
  all: "Full sample", without_week: "Omit 12–18 Oct 2025", without_avax: "Omit AVAX",
  before: "Jan 2023–Sep 2025", later: "Jan–Nov 2026",
};

function firstAlert(utc: string | null) {
  return utc ? "The warning was already active. It began at " + utc.slice(11, 16) + " UTC on " + dateLabel(utc) + "." : "No warning that week.";
}

export function Warning({ c, set }: Selection) {
  const rule = c.warning;
  const avax = evidence.avax[rule];
  const { all, without_week } = evidence.periods;
  const full = all[rule];
  const ahead = (sample: typeof evidence.markets) =>
    Object.values(sample).filter(m => m[rule].gain_pct > 0).length;
  return <section className="vl-slab">
    <div className="vl-between">
      <h2>Could a warning have helped?</h2>
      <a href={sources + "warning.md"}>Warning analysis ↗</a>
    </div>
    <p>This replay starts with six-hour forecasts for all eight markets, regardless of the filters above. We chose the rules and the fallback after seeing the AVAX failure.</p>
    <div className="vl-robust">
      <div>
        <Toggle label="Warning rule" values={keys(warningRules)} selected={rule}
          change={warning => set({ warning })} title={k => warningRules[k]} />
        <p>{rule === "gap"
          ? "Warn when log weekly variance minus log daily variance exceeds its training maximum."
          : "Warn when weekly variance exceeds its training maximum or daily variance falls below its training minimum."}
          {" "}Each market keeps its limits until the next weekly refit.</p>
        <p><b>AVAX after the 12 October 2025 refit.</b> {firstAlert(avax.run_start)} The rule flagged {avax.exposed} of the first 142 cutoffs and {avax.recovered} of the final 26.</p>
        <p className="vl-note">Across all markets, {count(full.alerts)} of {count(all.available)} available forecasts triggered warnings in {count(full.runs)} runs of consecutive hours. The loss comparison uses only matched dates.</p>
      </div>
      <div>
        <h3>What if Trailing replaced Controls on warnings?</h3>
        <p className="vl-callout" aria-live="polite" aria-atomic="true">Mean QLIKE changes from {format(all.controls, 5)} to {format(full.switched, 5)}. Loss falls <b>{format(full.gain_pct, 3)}%</b> overall. Omit 12–18 October 2025 across all markets and loss rises <b>{format(-without_week[rule].gain_pct, 3)}%</b>.</p>
        <Table title="Six-hour forecast loss after warnings">
          <thead><tr><th>Sample</th><th>Loss reduction</th><th>Wins / alerts</th></tr></thead>
          <tbody>{keys(samples).map(k => {
            const row = evidence.periods[k][rule];
            return <tr key={k}><th>{samples[k]}</th><td>{signed(row.gain_pct)}%</td>
              <td>{count(row.wins)} / {count(row.scored)}</td></tr>;
          })}</tbody>
        </Table>
        <p className="vl-note">Positive means lower mean QLIKE than Controls. Wins count scored warnings where Trailing had lower loss.</p>
        <p>The switch lowered loss in <b>{ahead(evidence.markets)} of 8</b> markets. After omitting the same week in every market, <b>{ahead(evidence.markets_without_week)} of 8</b> improved.</p>
      </div>
    </div>
  </section>;
}
