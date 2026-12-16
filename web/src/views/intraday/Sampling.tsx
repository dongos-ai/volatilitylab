import result from "../../../../research/intraday/sampling/summary.json" with { type: "json" };
import { saveScores } from "../industry/export";
import { Choose, Download, Toggle, type Selection } from "./Controls";
import { Table } from "./Table";
import { Trace } from "./Trace";
import { count, format, keys, pct, signed, sources } from "./study";

const spacing = { "60": "1 minute", "300": "5 minutes" };
const fitNames = { controls: "Controls", reversal: "Reversal", har: "HAR", restricted: "Restricted Controls" };
const arms = {
  ordinary: "None", labels: "Outcomes", predictors: "Predictors", both: "Both",
  p5: "Both · 5th", p50: "Both · median", p95: "Both · 95th",
};

export function Sampling({ c, set }: Selection) {
  const d = result.hours[21]!.steps[c.spacing];
  const points = d.percentiles!.map((value, i) => ({
    label: "Percentile " + i, value, detail: format(value, 5) + " realised variance",
  }));
  const before = result.refits.ordinary[c.refit];
  const after = result.refits.both[c.refit];
  const csv = () => {
    const rows = points.map((p, i) => [c.spacing, i, p.value, d.ordinary, d.mean].join(","));
    saveScores(["step_seconds,percentile,realised_variance,utc,mean", ...rows, ""].join("\n"),
      "volatilitylab-avax-" + c.spacing + "s.csv");
  };
  return <section className="vl-slab">
    <div className="vl-between">
      <h2>How much did the minute boundary matter?</h2>
      <a href={sources + "sampling.md"}>Sampling calculation ↗</a>
    </div>
    <p>Keep the same {count(result.hours[21]!.trades)} AVAX trades from 21:00 to 22:00 UTC. Slide the internal cuts across one sampling interval, keeping the start and end fixed. Each offset gets weight in proportion to its duration.</p>
    <div className="vl-robust">
      <div>
        <h3>One hour, many readings</h3>
        <Toggle label="Sampling interval" values={keys(spacing)} selected={c.spacing} change={spacing => set({ spacing })} title={k => spacing[k]} />
        <p aria-live="polite">Only <b>{pct(d.above_us / (+c.spacing * 1e6), c.spacing === "60" ? 2 : 5)}</b> of offsets give a larger reading than the standard UTC grid. The mean is {format(d.mean, 5)}.</p>
        <Trace points={points} title="Realised variance by offset percentile" axis={i => "P" + i}
          initialIndex={50} reference={d.ordinary}
          unit={"Unannualised sum of squared log returns. Dashed line at " + format(d.ordinary, 5) + " shows the UTC reading. Points show whole percentiles."} />
        <Download label="Export percentiles" action={csv} />
      </div>
      <div>
        <h3>What reaches the weekly fit?</h3>
        <Choose label="Six-hour model" values={keys(fitNames)} selected={c.refit} change={refit => set({ refit })} title={k => fitNames[k]} />
        <p>Use the <b>one-minute</b> offset mean in training outcomes, rolling variance predictors or both. Keep all 168 evaluation outcomes fixed.</p>
        <Table title="Effect of replacing the AVAX hour at refit">
          <thead><tr><th>Changed</th><th>7-day slope</th><th>Mean QLIKE</th></tr></thead>
          <tbody>{keys(arms).map(k => {
            const fit = result.refits[k][c.refit];
            return <tr key={k} className={k === "both" ? "vl-chosen" : ""}><th>{arms[k]}</th>
              <td>{signed(fit.slope_168)}</td><td>{format(fit.loss, 3)}</td></tr>;
          })}</tbody>
        </Table>
        <p aria-live="polite" className="vl-callout">{fitNames[c.refit]} loss changes from {format(before.loss, 3)} to {format(after.loss, 3)} with both replacements. The last three rows use one-minute percentiles in place of the mean.</p>
      </div>
    </div>
    <p className="vl-note">This follow-up isolates two ways the same hour enters the fit. It leaves jump and trading-pressure measures on their original clock. The percentiles describe different measurements of a single path. They provide no confidence bounds on future volatility.</p>
  </section>;
}
