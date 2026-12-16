import data from "virtual:intraday-data";
import { saveScores } from "../industry/export";
import { Download, Toggle, type Selection } from "./Controls";
import { Table } from "./Table";
import { Trace } from "./Trace";
import { count, dateLabel, format, keys, labels, monthLabel, restrictedPath, signed, sources } from "./study";

const periods = { primary: "Before shock", stress: "Stress & aftermath" };
const baselines = ["controls", "har"] as const;
const { periods: samples, avax, kkt } = data.constraint;

export function Constraint({ c, set }: Selection) {
  const { stage, against } = c;
  const p = samples[stage];
  const net = p.pct[against];
  const ref = labels[against];
  const path = restrictedPath(data, c);
  const points = path.map(r => ({
    label: dateLabel(r.date), value: r.value,
    detail: r.value === null ? "Excluded · incomplete day" :
      signed(r.value, 4) + " total  /  " + signed(r.daily!, 5) + " daily",
  }));
  function download() {
    const head = "date_utc,horizon_hours,benchmark,included,benchmark_qlike,restricted_qlike,delta,cumulative_delta";
    const values = path.map(r => [r.date, 6, against, Number(r.daily !== null), r.base, r.candidate, r.daily, r.value].join(","));
    saveScores([head, ...values, ""].join("\n"), "volatilitylab-slope-" + stage + "-" + against + ".csv");
  }
  const primary = stage === "primary";
  const week = path.filter(r => r.date >= "2025-10-12" && r.date < "2025-10-19");
  const share = week.reduce((sum, r) => sum + (r.daily ?? 0), 0) / (p.days * p.delta[against]);
  return <>
    <div className="vl-tools">
      <Toggle label="Six-hour test" values={keys(periods)} selected={stage} change={stage => set({stage})} title={v => periods[v]} />
      <Toggle label="Compare restricted model with" values={baselines} selected={against} change={against => set({against})} title={v => labels[v]} />
      <Download action={download} />
    </div>
    <div className="vl-feature">
      <section className="vl-drawing">
        <div className="vl-between">
          <h2>Cumulative loss difference</h2>
          <span className="vl-tag">{count(p.days)} days</span>
        </div>
        <p>{ref} minus restricted Controls. An upward move favours the restriction.</p>
        <Trace key={stage + against} title="Inspect the weekly slope test by date" points={points}
          unit="Sum of daily QLIKE gaps. Amber marks excluded dates." axis={i => monthLabel(points[i]!.label)} />
      </section>
      <section className="vl-readout" aria-live="polite" aria-atomic="true">
        <div className="vl-kicker">{primary ? "Jan 2023 – Sep 2025" : "Oct 2025 – Nov 2026"}</div>
        <div className={"vl-big" + (net < 0 ? " vl-loss" : "")}>{signed(net)}<span>%</span></div>
        <p>Relative loss reduction vs {ref}</p>
        <div className="vl-stat"><span>Restricted QLIKE</span><b>{format(p.means.restricted, 6)}</b></div>
        <div className="vl-stat"><span>{ref} QLIKE</span><b>{format(p.means[against], 6)}</b></div>
        <div className="vl-stat"><span>Cases</span><b>{count(p.n)}</b></div>
        <div className="vl-stat"><span>Binding refits</span><b>{p.kkt.boundary} of {p.kkt.windows}</b></div>
        <p className="vl-callout">{primary ? "The restriction had to beat both models to count as a success. It beat only Controls." :
          "12–18 October 2025 accounts for " + format(share * 100, 1) + "% of the signed gain. We had already seen this period on AVAX."}</p>
      </section>
    </div>
    <p className="vl-note vl-caption">Positive values favour the restricted model. The six markets share a venue and dates with the original study. Each date averages 144 cases. Inference covers only the period before October 2025.</p>
    <div className="vl-pair">
      <section className="vl-slab">
        <h2>Would one market change the sign?</h2>
        <p>Read across for the gain on a single market, then the gain on the other five. Both use the same dates and {ref} as the comparison.</p>
        <Table title="Weekly slope sensitivity">
          <thead><tr><th>Market</th><th>Alone</th><th>Omitted</th><th>Binding</th></tr></thead>
          <tbody>{keys(p.by_market).map(k => {
            const row = p.by_market[k];
            return <tr key={k}><th>{k.replace("USDT", "")}</th><td>{signed(row.pct[against])}%</td>
              <td>{signed(p.omit_market[k].pct[against])}%</td><td>{row.kkt.boundary} / {row.kkt.windows}</td></tr>;
          })}</tbody>
        </Table>
        <p className="vl-note">Binding counts distinct weekly fits that required a boundary solution and served at least one scored start in the selected period.</p>
      </section>
      <section className="vl-slab">
        <div className="vl-between"><h2>How the constraint works</h2><a href={sources + "constraint-plan.md"}>Test plan ↗</a></div>
        <p>When the weekly coefficient is negative, a rise in the past week’s variance lowers the forecast if the other inputs stay fixed. A very large observation can produce an extreme underestimate.</p>
        <p>Fit Controls as usual. If the coefficient is negative, set it to zero and refit all the remaining terms. Convexity makes this the unique solution. A simple edit to the old coefficient would leave the other terms out of balance.</p>
        <p>Of {count(kkt.windows)} refits, {kkt.boundary} reached the boundary. The largest error in the optimality conditions was {kkt.max_kkt.toExponential(2)}. All predictions can still be wrong because multiple inputs move together.</p>
        <p className="vl-callout">On the earlier AVAX failure, the 168-start mean QLIKE fell from {format(avax.means.controls,3)} to {format(avax.means.restricted,3)}. That week motivated the test. AVAX contributes no cases here.</p>
      </section>
    </div>
    <section className="vl-slab">
      <div className="vl-between"><h2>Both planned tests before the shock</h2><a href={sources + "constraint.md"}>Study and checks ↗</a></div>
      <p>January 2023 to September 2025 only. The two-sided tests use 99,999 samples of 14-day blocks. The decision requires a positive mean and a Holm-adjusted p-value below 0.05.</p>
      <Table title="Planned weekly slope comparisons">
        <thead><tr><th>Benchmark</th><th>Mean gap</th><th>97.5% interval</th><th>Holm p</th><th>Improved?</th></tr></thead>
        <tbody>{baselines.map(k => {
          const t = samples.primary.tests[k];
          return <tr key={k} className={k === against ? "vl-chosen" : ""}><th>{labels[k]}</th><td>{signed(t.delta,6)}</td>
            <td>[{signed(t.lo,6)}, {signed(t.hi,6)}]</td><td>{format(t.holm,5)}</td><td>{t.improved ? "Yes" : "No"}</td></tr>;
        })}</tbody>
      </Table>
      <p className="vl-note">The fixed 97.5% intervals and step-down Holm tests use different thresholds. The comparison with HAR has a negative mean. It fails the improvement rule even though its adjusted p-value is below 0.05.</p>
    </section>
  </>;
}
