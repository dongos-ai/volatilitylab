import { Table } from "./Table";
import data from "virtual:intraday-data";
import { saveScores } from "../industry/export";
import { Choose, Download, Figures, HorizonChoice, ModelChoice, type Selection } from "./Controls";
import { assets, count, format, labels, pct, pilot, repo, sources } from "./study";

const time = (utc: string) => utc.substring(11,19);
const stamp = (utc: string) => utc.substring(8,10) + " Dec " + time(utc);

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
    const header = "issued_at,target_start,horizon_hours,symbol,model,variance,vol_q10,vol_q90,outcome_variance,qlike,scored_at,record_hash";
    const all = rows.map(r => [r.issue.recorded, r.issue.body.start, c.h, c.asset, c.model, r.f.models[c.model].variance,
      r.quantiles[1], r.quantiles[5], r.actual?.variance, r.actual?.qlike[c.model], r.score?.recorded, r.issue.hash].join(","));
    saveScores([header, ...all, ""].join("\n"), "volatilitylab-record-" + c.asset + "-" + c.h + "h-" + c.model + ".csv");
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
            <td>{r.actual ? <a href={sources + "forward/" + String(r.score!.seq).padStart(6, "0") + ".json"}>{pct(Math.sqrt(r.actual.variance))}</a> : "Pending"}</td>
            <td>{r.actual ? format(r.actual.qlike[c.model], 5) : "—"}</td>
          </tr>;
        })}</tbody>
      </Table>
      <p className="vl-note">All times are UTC. Forecasts show the square root of {labels[c.model]}’s variance estimate as annualised volatility. The interval is empirical. A pending score has no numeric value.</p>
      {!completed.length && <p className="vl-callout">No outcomes yet at this horizon. Inspect a published forecast or switch horizons.</p>}
    </section>
    <div className="vl-pair">
      <section className="vl-slab">
        <h2>Six start times, shared outcomes</h2>
        <p>Each batch covers four assets and two horizons. The six-hour windows starting at 06:00, 12:00 and 18:00 UTC form one sequence. Shifting each start by an hour forms a second, overlapping sequence.</p>
        <p>GitHub recorded the <a href={repo + "/actions/runs/49726017678"}>schedule at 05:23:19 UTC</a>, after the first forecast and before the first target started.</p>
        <p>The trial tests publication order, data availability and scoring. There are too few independent observations to infer forecast skill. This is a fixed research snapshot.</p>
      </section>
      <section className="vl-slab">
        <h2>Check the chain</h2>
        <p>Each entry includes the digest of the previous one. Compare this final SHA-256 value with a separately saved copy to detect edits or a missing tail.</p>
        <code className="vl-hash">{tip?.hash}</code>
        <p>Only the external timestamps can corroborate when the files became public. <a href={repo + "/blob/main/scripts/check_pilot.py"}>Inspect the verifier ↗</a></p>
      </section>
    </div>
  </>;
}
