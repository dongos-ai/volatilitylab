import { useLayoutEffect } from "react";
import observations from "../../../../research/intraday/schedule.json" with { type: "json" };
import { Choose, HorizonChoice, PeriodChoice, type Selection } from "./Controls";
import { Table } from "./Table";
import { count, format, scheduleComparison, shifts, signed, sources } from "./study";

const hour = (t: number) => String(t).padStart(2, "0");

export function Schedule({ c, set }: Selection) {
  useLayoutEffect(() => {
    // The Forward record focuses the results wrapper. Scroll after the new introduction is laid out.
    const target = document.activeElement;
    if (target?.id === "vl-content") target.scrollIntoView({ block: "start" });
  }, []);
  const sample = observations.periods[c.period][c.h];
  const result = scheduleComparison(sample, observations.hours, c.shift);
  const lower = result.selected > 0 ? "Reversal" : "Controls";
  const comparison = result.selected * sample.mean;
  const verdict = result.selected === 0 ? "The two models tie at the selected hours."
    : lower + " has lower loss " + (comparison > 0 ? "on both schedules." : "at the six selected hours.");
  const times = result.hours.map(h => hour(h) + ":00").join(", ");
  const step = (by: number) => set({ shift: String((Number(c.shift) + by + 24) % 24) });

  return <section className="vl-slab vl-schedule" aria-labelledby="vl-schedule-title">
    <div className="vl-between">
      <h2 id="vl-schedule-title">Can six starts represent a full day?</h2>
      <a href={sources + "schedule.md"}>Schedule analysis ↗</a>
    </div>
    <p><b>Historical replay.</b> Compare BTC, ETH, SOL and XRP forecasts on {count(sample.days)} dates.
      Only the six start times come from the trial.</p>
    <div className="vl-tools">
      <PeriodChoice c={c} set={set} /><HorizonChoice c={c} set={set} />
      <div className="vl-hour-shift">
        <Choose label="Shift UTC starts by" values={shifts} selected={c.shift} change={shift => set({ shift })}
          title={v => v === "0" ? "0 h · original" : "+" + v + (v === "1" ? " hour" : " hours")} />
        <button type="button" className="vl-action" aria-label="−1 h, shift one hour earlier" onClick={() => step(-1)}>−1 h</button>
        <button type="button" className="vl-action" aria-label="+1 h, shift one hour later" onClick={() => step(1)}>+1 h</button>
      </div>
    </div>
    <div className="vl-hours" role="img" aria-label={"Selected starts in UTC. " + times}>
      {shifts.map((_, i) => <span key={i} data-selected={result.hours.includes(i)}>{hour(i)}</span>)}
    </div>
    <p className="vl-note">The underlined hours repeat daily. Shifts wrap within each UTC date.</p>
    <div className="vl-robust">
      <div>
        <h3>Mean QLIKE gap</h3>
        <p>Controls minus Reversal. A positive gap favours Reversal.</p>
        <div role="status" aria-atomic="true">
          <span className="visually-hidden">Selected UTC hours {times}.</span>
          <div className="vl-stat"><span>All 24 starts</span><b>{signed(sample.mean, 7)}</b></div>
          <div className="vl-stat"><span>Six selected starts</span><b>{signed(result.selected, 7)}</b></div>
          <div className="vl-stat"><span>Six minus all</span><b>{signed(result.change, 7)}</b></div>
          <p className="vl-callout">{comparison < 0 && "The ranking reverses. "}{verdict}</p>
        </div>
        <p className="vl-note">The six-start gap ranges from {signed(result.low, 7)} to {signed(result.high, 7)}.
          Of the 24 shifts, {result.positive} favour Reversal. Shifts can share hours.</p>
      </div>
      <div>
        <h3>How much does the schedule matter?</h3>
        <p>Root mean square (RMS) distance from the full-day gap across possible schedules, in QLIKE units.</p>
        <Table title="Historical scheduling errors">
          <thead><tr><th>Rule for six starts</th><th>RMS error</th></tr></thead>
          <tbody>
            <tr><th>Draw once and repeat</th><td>{format(result.fixed, 7)}</td></tr>
            <tr><th>New draw each day</th><td>{format(result.independent, 7)}</td></tr>
            <tr><th>Balance over 12 days</th><td>{format(result.balanced, 7)}</td></tr>
          </tbody>
        </Table>
        <p className="vl-note">Each shift is equally likely. Balanced blocks shuffle the 12 even or 12 odd shifts.
          Excluded dates still use a slot.</p>
        {Math.min(result.fixed, result.independent, result.balanced) > Math.abs(sample.mean) &&
          <p className="vl-note">All three RMS errors exceed the absolute full-day gap in this sample.</p>}
      </div>
    </div>
  </section>;
}
