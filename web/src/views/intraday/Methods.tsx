import { Table } from "./Table";
import { Schedule } from "./Schedule";
import { Toggle, type Selection } from "./Controls";
import { assets, controls, count, format, horizons, native, repo, results, sources, tape } from "./study";
import timer from "../../../../research/intraday/study-timing.json" with { type: "json" };
import depth from "../../../../research/intraday/depth/summary.json" with { type: "json" };

const checks = [
  ["Research design", "protocol.md"], ["Exact bootstrap moments", "bootstrap.md"], ["Same-shock pairing", "pairing.md"], ["Supplementary tests", "diagnostics.md"],
  ["Exposure and fees", "economics.md"], ["Quote size and delay", "quotes.md"], ["Two-venue replay", "tape.md"],
  ["Side and timing test", "depth.md"], ["Eight new markets", "replication.md"],
  ["AVAX failure analysis", "influence.md"], ["Early warnings", "warning.md"], ["Limiting extra loss", "reserve.md"], ["Clock and trade audit", "quality.md"], ["Sampling clock", "sampling.md"],
  ["Second exchange", "venue.md"], ["Weekly slope", "constraint.md"], ["Market selection", "universe.md"],
  ["Interval audit", "intervals.md"], ["Volatility forecast errors", "point-loss.md"], ["Scoring six starts", "schedule.md"],
  ["Independent solver", "independent-audit.md"], ["C++ measurements", "native.md"], ["Trial schedule", "pilot.md"], ["Publication times", "pilot-results.md"], ["Replaying a forecast", "forward-replay.md"],
] as const;

export function Methods({ c, set }: Selection) {
  const { workers } = c;
  const full = timer.summary;
  const minutes = assets.reduce((s,a) => s + results.data[a].minutes, 0);
  const data = [tape.totals, depth.totals].reduce((s,t) => s + t.trades + t.quotes, 0);
  return <>
    <Schedule c={c} set={set} />
    <div className="vl-pair">
      <section className="vl-slab">
        <div className="vl-between"><h2>Reproduce the findings</h2><a href={repo}>Repository ↗</a></div>
        <p>From a checkout with Python 3.14, run the evidence checks with NumPy and pandas. The default uses only the files in the repository.</p>
        <pre><code>{"python -m pip install -c requirements-lock.txt numpy pandas\npython -I scripts/verify_intraday.py"}</code></pre>
        <p>For an independent check of the publication times, add <code>--online</code>. It requests GitHub metadata and compares the published files byte for byte.</p>
        <details><summary>Individual offline checks</summary>
        <pre><code>{[
          "python scripts/run_intraday.py verify",
          "python -I scripts/audit_intraday.py",
          "python -IS scripts/bootstrap_moments.py",
          "python -I scripts/pairing.py verify",
          "python scripts/replication.py verify",
          "python scripts/depth.py verify",
          "python scripts/quotes.py verify",
          "python -I scripts/influence.py verify",
          "python -I scripts/early_warning.py",
          "python -I scripts/reserve.py",
          "python -I scripts/quality.py",
          "python -I scripts/sampling.py verify",
          "python -I scripts/venue.py verify",
          "python scripts/constraint.py verify",
          "python -I scripts/interval_audit.py",
          "python -I scripts/point_loss.py",
          "python -I scripts/observation_schedule.py",
          "python -I scripts/universe.py verify",
          "python scripts/check_pilot.py --final",
        ].join("\n")}</code></pre>
        </details>
        <p>To refit the main study from 236 provider archives, use a fresh full environment. The download is explicit. Keep the inputs and per-forecast tables private.</p>
        <pre><code>{[
          "python -m pip install -r requirements-lock.txt",
          "python -I scripts/reproduce_intraday.py --download",
        ].join("\n")}</code></pre>
        <p>See the <a href={sources + "README.md#refit-the-historical-studies"}>replication guide</a> for the full sequence, including the trade and quote studies. Add <code>--extensions --plan</code> to inspect it without fetching data.</p>
        <p className="vl-note">The separate solver refit 8,560 regressions and matched every primary decision. This is an internal implementation check. No external review is implied.</p>
      </section>
      <section className="vl-slab">
        <h2>Evidence map</h2>
        <p>Use the fixed definitions, public daily scores and source hashes to follow each result back to its inputs.</p>
        <div className="vl-links">
          {checks.map(([title, link],i) => <a key={link} href={sources + link}>
            <span>{String(i + 1).padStart(2, "0")}</span>{title}<b aria-hidden="true">↗</b></a>)}
        </div>
      </section>
    </div>
    <section className="vl-slab">
      <div className="vl-between"><h2>What the data cover</h2><a href={sources + "minutes.json"}>Input fingerprints ↗</a></div>
      <p>The main panel contains {count(minutes)} valid minute bars. A year of history precedes the 2023–25 test and January–November 2026 check. The separate event studies combine {count(data)} trade and quote messages over 32 selected dates. These messages are highly dependent.</p>
      <Table title="Minute quality">
        <thead><tr><th>Market</th><th>Valid minutes</th><th>Gaps</th><th>Short bars¹</th><th>Zero trades</th><th>Valid hours</th></tr></thead>
        <tbody>{assets.map(k => {
          const d = results.data[k];
          return <tr key={k}><th>{k.replace("USDT", "")}</th><td>{count(d.minutes)}</td><td>{count(d.missing_minutes)}</td>
            <td>{d.short_minutes}</td><td>{count(d.zero_trades)}</td><td>{count(d.valid_hours)}</td></tr>;
        })}</tbody>
      </Table>
      <p className="vl-note">¹ Short bars count as gaps. Returns cannot cross them. All complete minute bars with explicitly zero trades remain in the sample. Archive revisions could differ from observations available in real time.</p>
      <p>We compared complete hours with the hourly archive. In <b>23 of 172,311</b>, counts and volumes differed. Omitting those hours changed ETH point forecasts through 8 January 2023. Errors used for calibration affected some ranges into March. All four adjusted p-values stayed at 1. <a href={sources + "quality.md"}>Compare the clocks and rerun the test ↗</a></p>
    </section>
    <div className="vl-pair">
      <section className="vl-slab">
        <h2>Can the estimator recover a planted effect?</h2>
        <p>Pair the synthetic predictors and future noise. Change only the effect of joint pressure and reversal. After fitting on 4,320 hours, leave out the first five six-hour test outcomes that share noise with training. Score 1,435 six-hour cases or 1,440 one-hour cases.</p>
        <Table title="Simulation results"><thead><tr><th>Horizon</th><th>Null wins¹</th><th>Signal wins¹</th></tr></thead>
          <tbody>{horizons.map(h => {
            const f = controls.trials.filter(r => r.h === +h);
            return <tr key={h}><th>{h}h</th><td>{f.filter(r => r.null_purged_gain > 0).length} / {f.length}</td>
              <td>{f.filter(r => r.signal_purged_gain > 0).length} / {f.length}</td></tr>;
          })}</tbody>
        </Table>
        <p className="vl-note">¹ Reversal wins against Controls by mean QLIKE. Keeping the overlapping observations gives 15 null wins at six hours. This simulation cannot measure power on actual markets.</p>
      </section>
      <section className="vl-slab">
        <div className="vl-between"><h2>Two C++ kernels</h2>
          <Toggle label="Workers" values={["1","2","4"] as const} selected={workers} change={workers => set({ workers })} title={v => v} /></div>
        <Table title="Computing time"><thead><tr><th>Kernel</th><th>Python¹</th><th>C++</th><th>Ratio</th></tr></thead>
          <tbody>{(["features","quantiles"] as const).map(k => {
            const row = native[k].timings.find(r => r.workers === +workers)!;
            return <tr key={k}><th>{k === "features" ? "Features" : "Quantiles"}</th>
              <td>{format(row.reference_ms, 1)} ms</td><td>{format(row.native_ms,1)} ms</td><td>{format(row.speedup)}×</td></tr>;
          })}</tbody>
        </Table>
        <p className="vl-note">¹ NumPy and pandas reference. Medians of {native.repeats} samples at matching parallelism on {native.host.cpu}. Excludes data access and model fitting. Results depend on hardware and workload.</p>
        <h3>How much time did C++ save overall?</h3>
        <p>With one worker and the archives on disk, the median time fell from {format(full.reference_seconds, 2)} to {format(full.native_seconds, 2)} seconds. That’s <strong>{format(full.percent_less_time, 2)}% less time</strong> across {timer.paired_ns.length} paired runs. Both versions read data, fit models and check the results.</p>
        <p><a href={sources + "native.md#the-whole-study"}>Inspect individual runs ↗</a></p>
        <p>Do the two paths agree before averaging? <a href={sources + "native.md#do-the-forecasts-themselves-agree"}>Compare every forecast and quantile ↗</a></p>
      </section>
    </div>
  </>;
}
