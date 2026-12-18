import assert from "node:assert/strict";
import { test } from "node:test";
import observations from "../../research/intraday/schedule.json" with { type: "json" };
import { buildHash, parseHash } from "../src/lib/routes.ts";
import {
  horizons, keys, periods, results, scheduleComparison, scheduledStarts, selection, shifts,
} from "../src/views/intraday/study.ts";

function close(a: number, b: number) {
  assert.ok(Math.abs(a - b) < 1e-12, `${a} differs from ${b}`);
}

test("the historical clock shift is bounded and survives a shared link", () => {
  const options = { section: "methods", h: "6", period: "transport", workers: "4" };
  const defaults = selection(options);
  assert.equal(defaults.shift, "0");
  for (let i = 0; i < 24; i++) {
    const route = parseHash(buildHash("intraday", { ...options, shift: i }));
    assert.deepEqual(selection(route.params), { ...defaults, shift: String(i) });
  }
  for (const shift of ["24", "-1", "1.5", "1e1", "08", "__proto__", "NaN"]) {
    assert.deepEqual(selection({ ...options, shift }), defaults);
  }
});

test("all 96 historical rotations preserve the four-market benchmark and match the archived moments", () => {
  assert.deepEqual(observations.hours, scheduledStarts);
  for (const period of keys(periods)) for (const h of horizons) {
    const panel = observations.periods[period][h];
    const official = results.periods[period];
    assert.equal(panel.days, official.days);
    close(panel.mean, official.panels[h].contrasts.controls.delta);
    const rows = shifts.map(shift => scheduleComparison(panel, observations.hours, shift));
    const gaps = rows.map(r => r.selected);
    close(gaps.reduce((a, b) => a + b) / 24, panel.mean);
    assert.ok(Math.min(...gaps) < 0 && Math.max(...gaps) > 0);
    for (const [i, row] of rows.entries()) {
      assert.deepEqual(row.hours, scheduledStarts.map(hour => (hour + i) % 24).sort((a, b) => a - b));
      close(row.change * panel.days, panel.sum[i]!);
      close(row.selected - panel.mean, row.change);
      close(row.low, Math.min(...gaps));
      close(row.high, Math.max(...gaps));
      assert.equal(row.positive, gaps.filter(v => v > 0).length);
      close(row.fixed, Math.hypot(...rows.map(r => r.change)) / Math.sqrt(24));
    }
    for (const parity of [0, 1]) {
      const hours = rows.filter((_, i) => i % 2 === parity).flatMap(r => r.hours);
      for (let k = 0; k < 24; k++) assert.equal(hours.filter(t => t === k).length, 3);
    }
  }
});

test("the historical schedule rejects invalid shifts, incomplete moments and impossible summaries", () => {
  const panel = observations.periods.primary["6"];
  const starts = observations.hours;
  assert.throws(() => scheduleComparison(panel, starts, "24"), /schedule/);
  assert.throws(() => scheduleComparison({ ...panel, days: 0 }, starts, "0"), /schedule/);
  assert.throws(() => scheduleComparison({ ...panel, sum: panel.sum.slice(1) }, starts, "0"), /schedule/);
  const sum = panel.sum.map((v, i) => i < 2 ? v + (i === 0 ? .001 : -.001) : v);
  assert.throws(() => scheduleComparison({ ...panel, sum }, starts, "0"), /schedule/);
  const block_squares = panel.squares.map(v => 13 * v);
  assert.throws(() => scheduleComparison({ ...panel, block_squares }, starts, "0"), /schedule/);
});

test("three schedule errors agree with direct enumeration on two dates", () => {
  const starts = [...scheduledStarts];
  // Two dates from the same 12-day block. Form each date's 24 deviations from hourly values.
  const dates = [
    Array.from({ length: 24 }, (_, i) => i % 7 - 2),
    Array.from({ length: 24 }, (_, i) => i === 7 ? 10 : -1),
  ];
  const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
  const all = mean(dates.map(mean));
  const selected = dates.map(day => shifts.map(s => mean(starts.map(hour => day[(hour + Number(s)) % 24]!))));
  const deviations = selected.map((values, d) => values.map(v => v - mean(dates[d]!)));
  const sum = shifts.map((_, i) => deviations[0]![i]! + deviations[1]![i]!);
  const squares = shifts.map((_, i) => deviations[0]![i]! ** 2 + deviations[1]![i]! ** 2);
  const moments = { days: 2, mean: all, sum, squares, block_squares: sum.map(v => v * v) };
  const errors = { fixed: [] as number[], independent: [] as number[], balanced: [] as number[] };
  for (const [a, first] of selected[0]!.entries()) for (const [b, second] of selected[1]!.entries()) {
    const square = ((first + second) / 2 - all) ** 2;
    if (a === b) errors.fixed.push(square);
    errors.independent.push(square);
    if (a !== b && a % 2 === b % 2) errors.balanced.push(square);
  }
  assert.deepEqual(Object.values(errors).map(v => v.length), [24, 576, 264]);
  const result = scheduleComparison(moments, starts, "5");
  assert.deepEqual(result.hours, [0, 11, 12, 17, 18, 23]);
  close(result.selected, (selected[0]![5]! + selected[1]![5]!) / 2);
  close(result.change, result.selected - all);
  close(result.fixed, Math.sqrt(mean(errors.fixed)));
  close(result.independent, Math.sqrt(mean(errors.independent)));
  close(result.balanced, Math.sqrt(mean(errors.balanced)));
  // In separate blocks the two dates vary independently, even when other slots are missing.
  close(scheduleComparison({ ...moments, block_squares: squares }, starts, "0").balanced, result.independent);
});
