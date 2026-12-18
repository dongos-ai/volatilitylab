import { Table } from "./Table";
import data from "virtual:intraday-data";
import { saveScores } from "../industry/export";
import { Choose, Download, Figures, HorizonChoice, ModelChoice, type Selection } from "./Controls";
import { assets, count, format, labels, pct, pilot, pilotCSV, publicationWindows, repo, sources } from "./study";

const time = (utc: string) => utc.substring(11,19);
const stamp = (utc: string) => utc.substring(8,10) + " Dec " + time(utc);

function Windows({ c }: Pick<Selection, "c">) {
  const windows = publicationWindows(data, c);
  // The timeline spans 05:00 on the 16th through 01:00 the next day.
  const x = (h: number) => (h - 5) * 5 + "%";
  return <section className="vl-slab">
    <div className="vl-between">
      <h2>When were the forecasts public?</h2>
      <Download label="Export all forecasts" action={() => saveScores(pilotCSV(data, c, true), "volatilitylab-pilot.csv")} />
    </div>
    <p>A dot marks publication on GitHub. The bar spans the target. {c.h === "6" ?
      "Adjacent starts one hour apart share five of the six hours." :
      "The one-hour targets are disjoint. Switch to six hours to see the overlap."}</p>
    <div className="vl-windows">
      <div className="vl-window vl-cap" aria-hidden="true">
        <span>Start</span><span className="vl-hour-axis"><i>05</i><i>10</i><i>15</i><i>20</i><i>01</i></span><span>Lead ≥</span>
      </div>
      {windows.map(({ start, end, row, published }) => {
        const lead = row?.lead;
        const value = lead == null ? (row ? "Unverified" : "Planned") :
          Math.floor(lead / 60) + "m " + String(lead % 60).padStart(2, "0") + "s";
        const hour = String(start).padStart(2, "0") + ":00";
        const until = String(end % 24).padStart(2, "0") + ":00" + (end >= 24 ? " next day" : "");
        return <div className="vl-window" key={hour} role="img"
          aria-label={hour + " to " + until + " UTC. " + (published === null ? value : "Published at least " + value + " before the start.")}>
          <span>{hour}</span>
          <div className="vl-track">
            {published !== null && <i style={{ left: x(published) }} />}
            <b data-scheduled={!row} style={{ left: x(start), width: (end - start) * 5 + "%" }} />
          </div>
          <span>{value}</span>
        </div>;
      })}
    </div>
    <p className="vl-note">16 December 2026, 05:00 UTC through 01:00 the next day. Lead times allow a full second for timestamp precision. Each bar covers all markets and models. {windows.some(w => !w.row) && "Dashed bars mark scheduled starts without a forecast."}</p>
    <p className="vl-note">Exports include all seven volatility quantiles in annualised decimal units, variance, losses, public times, commits and input hashes. The full export contains 288 model scores across 48 cases.</p>
  </section>;
}

export function RecordView({ c, set }: Selection) {
  const rows = pilot(data, c);
  const batch = rows.length;
  const scores = data.ledger.filter(e => e.type === "score");
  const n = scores.length * assets.length;
  const total = batch * assets.length * 2;
  const completed = rows.filter(r => r.actual !== undefined);
  const tip = data.ledger.at(-1);
  const date = tip ? stamp(tip.recorded) : "";
  function exportRows() {
    saveScores(pilotCSV(data, c), "volatilitylab-record-" + c.asset + "-" + c.h + "h-" + c.model + ".csv");
  }
  function showSchedule() {
    document.getElementById("vl-content")?.focus({ preventScroll: true });
    set({ section: "methods", shift: "0" });
  }
  return <>
    <div className="vl-tools">
      <Choose label="Market" values={assets} selected={c.asset} change={asset => set({ asset })} title={k => k.replace("USDT", " / USDT")} />
      <HorizonChoice c={c} set={set} /><ModelChoice c={c} set={set} />
      <Download action={exportRows} />
    </div>
    <Figures entries={[
      ["Published batches", batch + " / 6", "16 Dec 2026 · all markets"],
      ["Issued cases", count(total), "Each includes six models"],
      ["Scored cases", count(n), count(total - n) + " pending"],
      ["This selection", completed.length + " / " + batch, "Observed outcomes"],
    ]} />
    <section className="vl-slab">
      <div className="vl-between"><h2>Forecasts before the outcome</h2><a href={sources + "pilot.md"}>Timing protocol ↗</a></div>
      <p>Snapshot through {date} UTC. Forecasts use data ending one hour before the target. The timestamp links to the public workflow for the commit. Outcomes are appended after the window closes.</p>
      <Table title="Publications and outcomes">
        <thead><tr><th>Target UTC</th><th>Data cutoff</th><th>Issued</th><th>Published</th><th>Forecast</th><th>80% interval</th><th>Observed</th><th>QLIKE</th></tr></thead>
        <tbody>{rows.map(r => {
          const b = r.issue.body;
          const file = r.receipt && repo + "/blob/" + r.receipt.commit + "/research/intraday/forward/" + String(r.issue.seq).padStart(6, "0") + ".json";
          return <tr key={r.issue.hash}>
            <th>{time(b.start).slice(0,5)}</th>
            <td>{time(b.cutoff).slice(0,5)}</td><td>{file ? <a href={file}>{time(r.issue.recorded)}</a> : time(r.issue.recorded)}</td>
            <td>{r.receipt ? <a aria-label={"Check " + time(r.receipt.created) + " UTC on GitHub"} href={repo + "/actions/runs/" + r.receipt.run}>{time(r.receipt.created)}</a> : "Unverified"}</td>
            <td>{pct(r.point)}</td><td>{pct(r.quantiles[1]!)} – {pct(r.quantiles[5]!)}</td>
            <td>{r.actual ? <a href={(r.scoreReceipt ? repo + "/blob/" + r.scoreReceipt.commit + "/research/intraday/" : sources) + "forward/" + String(r.score!.seq).padStart(6, "0") + ".json"}>{pct(Math.sqrt(r.actual.variance))}</a> : "Pending"}</td>
            <td>{r.actual ? format(r.actual.qlike[c.model], 5) : "—"}</td>
          </tr>;
        })}</tbody>
      </Table>
      <p className="vl-note">All times are UTC. Forecasts show the square root of {labels[c.model]}’s variance estimate as annualised volatility. The interval is empirical. Select an observed value to inspect the separate outcome record.</p>
      {!completed.length && <p className="vl-callout">No outcomes yet at this horizon. Inspect a published forecast or switch horizons.</p>}
    </section>
    <Windows c={c} />
    <div className="vl-pair">
      <section className="vl-slab">
        <h2>Six start times, shared outcomes</h2>
        <p>Each batch covers four assets and two horizons. The six-hour windows starting at 06:00, 12:00 and 18:00 UTC form one sequence. Shifting each start by an hour forms a second, overlapping sequence. Together they cover <b>19 distinct hours</b>. Seventeen appear twice.</p>
        <p>GitHub recorded the <a href={repo + "/actions/runs/49726017678"}>schedule at 05:23:19 UTC</a>, after the first forecast and before the first target started.</p>
        <p>The trial tests publication order, data availability and scoring. There are too few independent observations to infer forecast skill. The two sequences rank Controls and Reversal differently at both horizons. <a href={sources + "pilot-results.md"}>Compare the two sequences and the settlement times ↗</a></p>
        <button type="button" className="vl-action vl-schedule-link" onClick={showSchedule}>Try all 24 shifts on historical dates →</button>
      </section>
      <section className="vl-slab">
        <h2>Check the chain</h2>
        <p>Each entry includes the digest of the previous one. Compare this final SHA-256 value with a separately saved copy to detect edits or a missing tail.</p>
        <code className="vl-hash">{tip?.hash}</code>
        <p>Only the external timestamps can corroborate when the files became public. <a href={repo + "/blob/main/scripts/check_pilot.py"}>Inspect the verifier ↗</a></p>
        <p><a href={sources + "forward-replay.md#verify-the-signed-forecast-times-offline"}>Verify GitHub’s signatures offline ↗</a></p>
        <p><a href={sources + "forward-replay.md"}>Rebuild the forecasts from raw observations ↗</a></p>
      </section>
    </div>
  </>;
}
