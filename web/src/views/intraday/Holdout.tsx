import { Sampling } from "./Sampling";
import { Influence } from "./Influence";
import { Reserve } from "./Reserve";
import { Warning } from "./Warning";
import { Table } from "./Table";
import followup from "../../../../research/intraday/replication/summary.json" with { type: "json" };
import { Choose, Figures, HorizonChoice, type Selection } from "./Controls";
import { count, format, keys, labels, models, signed, sources } from "./study";

export function Holdout({ c, set }: Selection) {
  const cohort = followup.cohorts.assets;
  const p = cohort.panels[c.h];
  const { omit } = c;
  const reduced = p.exclude_market_pct[omit];
  const exploratory = followup.clock_sensitivity;
  const earlier = exploratory.panels[c.h];
  const rank = [...models].sort((a, b) => p.means[a] - p.means[b]);
  return <>
    <div className="vl-tools">
      <HorizonChoice c={c} set={set} />
      <Choose label="Leave one market out" values={keys(p.exclude_market_pct)} selected={omit} change={omit => set({ omit })} title={k => k.replace("USDT", " / USDT")} />
      <a href={sources + "replication-plan.md"}>Decision rules ↗</a>
    </div>
    <Figures entries={[
      ["Eight markets", signed(p.pct) + "%", "Gain against Controls"],
      ["Without " + omit.replace("USDT", ""), signed(reduced) + "%", "Same calendar"],
      ["Rotated placebo", signed(p.rotated_pct) + "%", "Gain against Controls"],
      ["Scored cases", count(p.n), count(cohort.days) + " days · all eight"],
    ]} />
    <div className="vl-pair">
      <section className="vl-slab" aria-live="polite">
        <h2>What changes without {omit.replace("USDT", "")}?</h2>
        <p>Reversal’s loss reduction {Math.sign(p.pct) !== Math.sign(reduced) ? "changes sign" : "keeps its sign"} when this market is removed. Models remain fixed, and all markets share the same dates.</p>
        <div className="vl-bars">
          {keys(p.exclude_market_pct).map(k => {
            const gain = p.exclude_market_pct[k];
            const max = Math.max(...Object.values(p.exclude_market_pct).map(Math.abs));
            return <div key={k} className={"vl-bar" + (k === omit ? " vl-activebar" : "")}>
              <button type="button" aria-pressed={omit === k} onClick={() => set({ omit: k })}>{k.replace("USDT","")}</button>
              <div aria-hidden="true"><span className={gain >= 0 ? "vl-pos" : "vl-neg"} style={{ width: Math.abs(gain) / max * 50 + "%" }} /></div>
              <strong>{signed(gain)}%</strong>
            </div>;
          })}
        </div>
        <p className="vl-note">Each row omits the named market once. These are descriptive sensitivity checks.</p>
      </section>
      <section className="vl-slab">
        <h2>Concentrated in a single week</h2>
        <p>On 12–18 October 2025, AVAX accounts for 98.79% of the eight-market, six-hour signed gain. Over those dates its mean loss was 117.050 for Controls and 107.954 for Reversal. The simple trailing forecast scored 0.214.</p>
        <p className="vl-callout">A smaller error can look impressive when both forecasts fail. This week was identified after examining the results and remains in every planned test.</p>
        <Table title="Forecast loss per model"><thead><tr><th>All eight markets</th><th>{c.h}h QLIKE</th></tr></thead>
          <tbody>{rank.map(m => <tr key={m} className={m === "reversal" ? "vl-chosen" : ""}><th>{labels[m]}</th><td>{format(p.means[m],6)}</td></tr>)}</tbody>
        </Table>
      </section>
    </div>
    <Influence c={c} set={set} />
    <Warning c={c} set={set} />
    <Reserve c={c} set={set} />
    <Sampling c={c} set={set} />
    <button className="vl-action" type="button" onClick={() => { set({ section: "venue" }); window.scrollTo(0,0); }}>Compare the same week on Bybit →</button>{" "}
    <button className="vl-action" type="button" onClick={() => { set({ section: "constraint" }); window.scrollTo(0,0); }}>See the weekly slope test on six new markets →</button>
    <section className="vl-slab">
      <div className="vl-between"><h2>Could the gain reach 1%?</h2><a href={sources + "replication.md"}>Full extension ↗</a></div>
      <p>We fixed two thresholds before seeing the new markets. Zero tests the direction. A 1% reduction requires 0.99 times Controls loss to exceed Reversal loss. The table reports QLIKE differences, in loss units.</p>
      <Table title="Tests under two thresholds"><thead><tr><th>Hurdle</th><th>Mean gap</th><th>99.375% interval</th><th>Decision</th></tr></thead>
        <tbody>{[p.tests.zero, p.tests.material].map(t => <tr key={t.threshold}><th>{t.threshold * 100}%</th><td>{signed(t.delta,6)}</td>
          <td>[{signed(t.lo,6)}, {signed(t.hi,6)}]</td><td>{t.decision === "below" ? "Below hurdle" : "Unresolved"}</td></tr>)}</tbody>
      </Table>
      <p>99,999 resamples of 14-day blocks. The nominal 5% family error budget covers eight comparisons, including the four that failed data validation. Rare influential dates can make block intervals unreliable.</p>
    </section>
    <section className="vl-slab">
      <div className="vl-between"><h2>2020–21 remains unresolved</h2><a href={sources + "clock-sensitivity.md"}>Clock audit ↗</a></div>
      <p>On 21 December 2020 four archived bars end before they start. All four planned decisions for the older sample remain open. A separate exploratory run drops those bars, keeps the gaps and scores {count(earlier.n)} cases at {c.h}h. Its relative gain is {signed(earlier.pct)}%.</p>
      <p className="vl-note">Both extensions are retrospective. The eight-market study shares dates and a venue with the first study. All cohorts consist of selected surviving markets.</p>
    </section>
  </>;
}
