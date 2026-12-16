import { Table } from "./Table";
import { useMemo } from "react";
import data from "virtual:intraday-data";
import bootstrap from "../../../../research/intraday/bootstrap.json" with { type: "json" };
import { saveScores } from "../industry/export";
import { Choose, Download, HorizonChoice, PeriodChoice, Toggle, type Selection } from "./Controls";
import { Pairing } from "./Pairing";
import { Trace } from "./Trace";
import {
  assets, count, dailyCSV, dateLabel, format, help, history, labels, models, monthLabel, references, results,
  signed, sources,
} from "./study";

function Interval({ value, low, high }: { value: number; low: number; high: number }) {
  const span = Math.max(Math.abs(low), Math.abs(high), Math.abs(value)) * 1.1;
  const x = (v: number) => 50 + 50 * v / (span || 1);
  return <div className="vl-estimate">
    <div className="vl-interval" aria-hidden="true">
      <i className="vl-baseline" />
      <span style={{ left: x(low) + "%", width: (x(high) - x(low)) + "%" }} />
      <b style={{ left: x(value) + "%" }} />
    </div>
    <div className="vl-sides"><span>Worse</span><span>0</span><span>Better</span></div>
    <div className="vl-stat"><span>95% interval</span><b>[{signed(low, 5)}, {signed(high, 5)}]</b></div>
  </div>;
}

function Markets({ c, set }: Selection) {
  const mode = c.breakdown;
  const p = results.periods[c.period].panels[c.h];
  const rows = assets.map(a => {
    const m = (mode === "each" ? p.markets : p.exclude_market)[a];
    return { asset: a.replace("USDT", ""), gain: 100 * m.deltas[c.vs] / m.means[c.vs] };
  });
  const max = Math.max(...rows.map(d => Math.abs(d.gain)), 1e-8);
  return <section className="vl-slab">
    <div className="vl-between"><h2>Which market matters?</h2>
      <Toggle label="Breakdown" values={["each", "omit"] as const} selected={mode} change={breakdown => set({ breakdown })}
        title={k => k === "each" ? "Each" : "Omit one"} />
    </div>
    <p>Relative loss reduction against {labels[c.vs]} on the same dates. Positive favours Reversal.</p>
    <div className="vl-bars">
      {rows.map(r => <div key={r.asset} className="vl-bar">
        <b>{mode === "omit" ? "Excl. " : ""}{r.asset}</b>
        <div aria-hidden="true"><span className={r.gain >= 0 ? "vl-pos" : "vl-neg"} style={{ width: 50 * Math.abs(r.gain) / max + "%" }} /></div>
        <strong>{signed(r.gain)}%</strong>
      </div>)}
    </div>
    {c.period === "primary" && c.vs === "controls" && c.h === "1" ?
      <p className="vl-callout">XRP is the only market with a positive gain. Without it, the average falls to {signed(100 * p.exclude_market.XRPUSDT.deltas.controls / p.exclude_market.XRPUSDT.means.controls)}%.</p> :
      <p className="vl-note">Omitting one market leaves three. Dates and fitted models stay fixed.</p>}
  </section>;
}

export function Forecasts({ c, set }: Selection) {
  const cohort = results.periods[c.period];
  const p = cohort.panels[c.h];
  const v = p.contrasts[c.vs];
  const paired = bootstrap[c.period][c.h][c.vs];
  const rows = useMemo(() => history(data.csv, c), [c]);
  const labelsDate = rows.map(r => dateLabel(r.date));
  const points = rows.map((r, i) => ({
    label: labelsDate[i]!, value: r.value,
    detail: r.value === null ? "Excluded · incomplete day" :
      signed(r.value, 4) + " total  /  " + signed(r.daily!, 5) + " daily",
  }));
  const benchmark = labels[c.vs];
  const adj = v.adjusted_p;
  const planned = adj !== null;
  const rank = [...models].sort((a, b) => p.means[a] - p.means[b]);
  const primary = c.vs === "controls" || c.vs === "jump" ? c.vs : null;
  const influence = primary ? p.weekly[primary] : null;
  return <>
    <div className="vl-tools">
      <PeriodChoice c={c} set={set} /><HorizonChoice c={c} set={set} />
      <Choose label="Compare Reversal with" values={references} selected={c.vs} change={vs => set({ vs })} title={k => labels[k]} />
      <Download action={() => saveScores(dailyCSV(rows, c), "volatilitylab-" + c.period + "-" + c.h + "h-" + c.vs + ".csv")} />
    </div>
    <div className="vl-feature">
      <section className="vl-drawing">
        <div className="vl-between">
          <h2>Cumulative loss difference</h2>
          <span className="vl-tag">{count(cohort.days)} days</span>
        </div>
        <p>{benchmark} minus Reversal. An upward move favours Reversal.</p>
        <Trace key={[c.period, c.h, c.vs].join()} title="Inspect cumulative QLIKE by date" points={points}
          axis={i => monthLabel(labelsDate[i]!)}
          unit="Sum of daily QLIKE gaps. Amber marks excluded dates." />
      </section>
      <section className="vl-readout" aria-live="polite" aria-atomic="true">
        <div className="vl-kicker">{planned ? "Planned comparison" : "Descriptive comparison"}</div>
        <div className={"vl-big" + (v.pct < 0 ? " vl-loss" : "")}>{signed(v.pct)}<span>%</span></div>
        <p>Relative loss reduction vs {benchmark}</p>
        <div className="vl-stat"><span>Mean QLIKE gap</span><b>{signed(v.delta, 6)}</b></div>
        <Interval value={v.delta} low={v.lo} high={v.hi} />
        <div className="vl-stat"><span>{planned ? "Holm-adjusted p" : "Unadjusted p"}</span><b>{format(adj ?? v.p, 4)}</b></div>
        <div className="vl-verdict">{v.lo <= 0 && v.hi >= 0 ? "The interval includes zero." :
          v.lo > 0 ? "Reversal has lower loss here." : "The comparison model has lower loss here."}
          {" "}{planned ? "No clear improvement." : "Outside the four planned tests."}</div>
      </section>
    </div>
    <p className="vl-note vl-caption">QLIKE penalises errors in forecast variance. Smaller losses are better. Each date averages 24 hourly starts across four markets. The 95% interval is pointwise, with 14-day blocks. The percentage uses the comparison model’s mean loss.</p>
    <div className="vl-pair">
      <Markets c={c} set={set} />
      <section className="vl-slab">
        <h2>Six forecasts, same targets</h2>
        <p>{count(p.n)} market-hours per model, ranked by QLIKE. Select a model to compare with Reversal.</p>
        <Table title="Loss ranking">
          <thead><tr><th>Model</th><th>QLIKE</th>
            <th style={{ whiteSpace: "normal" }}>Direct MAE</th>
            <th style={{ whiteSpace: "normal" }}>Median MAE</th>
          </tr></thead>
          <tbody>{rank.map(m => <tr key={m} className={m === c.vs ? "vl-chosen" : ""}>
            <th>{m === "reversal" ? <b>Reversal</b> :
              <button type="button" onClick={() => set({ vs: m })} aria-pressed={c.vs === m}>{labels[m]}</button>}</th>
            <td>{format(p.means[m], 5)}</td><td>{format(p.mae_pp[m], 3)}</td>
            {/* At the median, pinball loss is half the absolute error, already in percentage points. */}
            <td>{format(2 * p.distributions[m].pinball.q50, 3)}</td>
          </tr>)}</tbody>
        </Table>
        <p className="vl-note">MAE is mean absolute error in annualised volatility, measured in percentage points.
          {" "}<b>Direct</b> takes the square root of forecast variance. <b>Median</b> predicts the 50th percentile of volatility.
          Rare jumps can raise average variance while barely shifting the median.
          {" "}<a href={sources + "point-loss.md"} style={{ whiteSpace: "nowrap" }}>Descriptive comparison ↗</a></p>
      </section>
    </div>
    <Pairing c={c} set={set} />
    <section className="vl-slab">
      <div className="vl-between"><h2>What changes the answer?</h2><a href={sources + "diagnostics.md"}>Test definitions ↗</a></div>
      <p><strong>{benchmark}.</strong> {help[c.vs]} <strong>Reversal.</strong> {help.reversal}</p>
      {influence && <p>Reversal has lower loss in {influence.wins} of {influence.n} weeks. Its worst week starts {dateLabel(influence.worst_start)}.</p>}
      <div className="vl-robust">
        <div><h3>Alternate measurement</h3>
          <p>Measuring the target with five-minute returns gives a mean loss difference of <b>{signed(p.five_minute.deltas[c.vs], 6)}</b>.</p>
          {primary && <p>Using the fit from one week earlier gives <b>{signed(p.stale.gains[primary], 6)}</b>.</p>}
          {primary && <p>On the standard run, the score alignment of <b>{signed(p.decomposition[primary].linear, 6)}</b> incurs a convex penalty of <b>{format(p.decomposition[primary].penalty, 6)}</b>. Their difference is the net QLIKE gain.</p>}
        </div>
        <div>
          <h3>Moving the block length</h3>
          <Table title="Block sensitivity"><thead><tr><th>Days</th><th>Low</th><th>High</th><th>Raw p</th></tr></thead>
            <tbody>{[...v.blocks].sort((a, b) => a.days - b.days).map(r => <tr key={r.days} className={r.days === 14 ? "vl-chosen" : ""}>
              <th>{r.days}</th><td>{signed(r.lo, 5)}</td><td>{signed(r.hi, 5)}</td><td>{format(r.p, 4)}</td>
            </tr>)}</tbody></Table>
          <p className="vl-note">Each circular block draw keeps all assets and both horizons together.</p>
          <p className="vl-note"><b>Why pair the dates?</b> A shock can raise both losses. For {benchmark} minus Reversal, the standard
            deviation of the mean QLIKE gap over all possible 14-day block draws is <strong>{format(paired.sd, 9)}</strong>.
            Our 9,999 draws give <strong>{format(v.se, 9)}</strong>. If each model drew its own dates, the spread would
            be <strong>{format(paired.independent_sd, 9)}</strong>, or <strong>{format(paired.independent_sd / paired.sd, 2)}×</strong> as large.
            {" "}<a href={sources + "bootstrap.md"} style={{ whiteSpace: "nowrap" }}>Exact calculation ↗</a></p>
        </div>
      </div>
    </section>
  </>;
}
