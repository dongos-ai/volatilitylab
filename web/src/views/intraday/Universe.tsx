import packet from "virtual:intraday-data";
import { saveScores } from "../industry/export";
import { Choose, Download, Toggle, type Selection } from "./Controls";
import { Table } from "./Table";
import { Trace } from "./Trace";
import { cohorts, contrasts, count, dateLabel, format, keys, monthLabel, signed, sources, universePath } from "./study";

const u = packet.universe;
const captions = {
  all: "Use every complete market-day, even if the series ends early. Missing prices have no score.",
  endpoint: "Keep only pairs with a full bar at 23:59 UTC on 30 November 2026. This uses hindsight.",
  other: "BUSD and MATIC stop early. We keep their earlier scores. The reason each series stopped is unknown.",
};

export function Universe({ c, set }: Selection) {
  const { cohort, contrast } = c;
  const [candidate, benchmark] = contrasts[contrast];
  const path = universePath(u, c);
  const group = u[cohort];
  const result = group.contrasts[contrast];
  const d = u.decomposition;
  const gain = (sample: typeof u.all) => signed(sample.contrasts[contrast].pct, 4) + "%";
  const points = path.map(p => ({
    label: dateLabel(p.date), value: p.value,
    detail: p.value === null ? "No complete market-days" :
      signed(p.value, 4) + " total  /  " + signed(p.daily!, 4) + " on date  /  " + p.n + (p.n === 1 ? " market" : " markets"),
  }));
  function download() {
    const header = "date_utc,horizon_hours,cohort,comparison,markets,benchmark_qlike_sum,candidate_qlike_sum,difference_sum,cumulative_difference";
    const values = path.map(p => [p.date, 6, cohort, contrast, p.n, p.benchmark, p.candidate, p.daily, p.value].join(","));
    saveScores([header,...values,""].join("\n"), "volatilitylab-selection-" + cohort + "-" + contrast + ".csv");
  }
  return <>
    <div className="vl-tools">
      <Toggle label="Markets" values={keys(cohorts)} selected={cohort} change={cohort => set({ cohort })} title={k => cohorts[k]} />
      <Choose label="Six-hour comparison" values={keys(contrasts)} selected={contrast} change={contrast => set({ contrast })}
        title={k => contrasts[k][0] + " vs " + contrasts[k][1]} />
      <Download action={download} />
    </div>
    <div className="vl-feature">
      <section className="vl-drawing">
        <div className="vl-between"><h2>Cumulative loss difference</h2><span className="vl-tag">{count(group.dates)} dates</span></div>
        <p>{benchmark} minus {candidate}. Each complete market-day has equal weight.</p>
        <Trace title="Inspect the market selection results by date" points={points} key={cohort + contrast}
          axis={i => monthLabel(points[i]!.label)} unit="Sum of market-day QLIKE gaps. Amber marks dates with no scores." />
      </section>
      <section className="vl-readout" aria-live="polite" aria-atomic="true">
        <div className="vl-kicker">{candidate} vs {benchmark}</div>
        <div className={"vl-big" + (result.pct < 0 ? " vl-loss" : "")}>{signed(result.pct, 4)}<span>%</span></div>
        <p>Relative loss reduction</p>
        <div className="vl-stat"><span>Mean QLIKE gap</span><b>{signed(result.delta, 7)}</b></div>
        <div className="vl-stat"><span>Market-days</span><b>{count(group.rows)}</b></div>
        <div className="vl-stat"><span>Hourly starts</span><b>{count(group.cases)}</b></div>
        <p className="vl-callout">{captions[cohort]}</p>
      </section>
    </div>
    <p className="vl-note vl-caption">An upward move favours {candidate}. A market-day needs observations for all 24 starts. A six-hour outcome can overlap the next five. The final date lacks follow-through by design.</p>
    <div className="vl-pair">
      <section className="vl-slab">
        <h2>Keep the fits, change the sample</h2>
        <p>Compare {candidate} with {benchmark} using the same forecasts. Select any row to inspect its history above.</p>
        <Table title="Effect of filtering the sample">
          <thead><tr><th>Sample</th><th>Pairs</th><th>Mean gap</th><th>Gain</th></tr></thead>
          <tbody>{keys(cohorts).map(k => <tr key={k} className={cohort === k ? "vl-chosen" : ""}>
            <th><button type="button" aria-label={"Show " + cohorts[k]} aria-pressed={cohort === k}
              onClick={() => set({ cohort:k })}>{cohorts[k]}</button></th>
            <td>{u[k].markets}</td><td>{signed(u[k].contrasts[contrast].delta, 7)}</td><td>{gain(u[k])}</td>
          </tr>)}</tbody>
        </Table>
        <p className="vl-note">The percentage divides the mean gap by {benchmark}’s mean loss in each sample. The denominator can change too.</p>
        <p className="vl-callout">Across all twelve, removing 10–18 October 2025 changes the result from {gain(u.all)} to {gain(u.omit_event)}. We knew about this shock before selecting these markets.</p>
      </section>
      <section className="vl-slab">
        <div className="vl-between"><h2>Why the gap shifts</h2><a href={sources + "universe.md"}>Calculation ↗</a></div>
        <p>For Reversal vs Controls, move from all twelve to the ten present at the end. The same {count(d.shared_dates)} dates still have scores.</p>
        <Table title="Shift in Controls minus Reversal loss under the endpoint filter">
          <thead><tr><th>Source of change</th><th>QLIKE gap shift</th></tr></thead>
          <tbody>{([
            ["Lost dates", d.lost_calendar], ["Different pairs on each date", d.composition],
            ["New weights across dates", d.date_weights], ["Total change", d.total],
          ] as const).map(([label,value]) => <tr key={label}><th>{label}</th><td>{signed(value, 8)}</td></tr>)}</tbody>
        </Table>
        <p>Dropping the two pairs makes Reversal look worse if dates keep their original weight. Giving later dates more weight reverses that change. Reversal still loses overall.</p>
      </section>
    </div>
    <section className="vl-slab">
      <div className="vl-between"><h2>Which markets matter?</h2><a href={sources + "universe-plan.md"}>Selection rule ↗</a></div>
      <p>November 2022 quote volume ranked 314 eligible markets after excluding 18 used earlier. Teal marks scored days from January 2023 to November 2026. Compare {candidate} against {benchmark} on each market alone and on the remaining eleven.</p>
      <Table title="Ranking and coverage by market">
        <thead><tr><th>Market</th><th>Volume¹</th><th>Scored days</th><th>Count</th><th>Last bar</th><th>Alone</th><th>Omitted</th></tr></thead>
        <tbody>{u.assets.map((a, i) => <tr key={a.key}>
          <th>{String(i + 1).padStart(2,"0")} · {a.key.replace(/USDT$/, "")}</th><td>{format(Number(a.volume) / 1e9, 2)}</td>
          <td><svg className="vl-coverage" aria-hidden="true" viewBox={"0 0 " + path.length + " 10"} preserveAspectRatio="none">
            {a.spans.map(([start,end]) => <rect key={start} x={start} width={end-start} height={10} fill="var(--color-teal)" />)}
          </svg></td>
          <td>{count(a.alone.rows)}</td><td>{a.last}</td><td>{gain(a.alone)}</td><td>{gain(a.without)}</td>
        </tr>)}</tbody>
      </Table>
      <p className="vl-note">¹ Billions of USDT. The archive available today can omit earlier listings or include revised files. A missing minute cannot tell us how a position would have been closed. This is a descriptive sensitivity check.</p>
    </section>
  </>;
}
