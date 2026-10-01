// @ts-nocheck -- node:test types are not part of the app's tsconfig (no @types/node); this file is
// never bundled. Run from web/:  node --test src/views/forecasts/holdoutNotes.test.ts
//
// The holdout block must never lose a negative result or a caveat while it drops the callout text
// that only restates the verdicts (the messages below are the backend's src/api/views.holdout_message).
import { test } from "node:test";
import assert from "node:assert/strict";
import { holdoutNotes, splitHoldoutNotes, worseNote, worseThan } from "./holdoutNotes.ts";

const v = (baseline, label, improvement, pvalue, verdict, n = 500) => ({
  baseline,
  baseline_label: label,
  improvement_pct: improvement,
  pvalue,
  verdict,
  n,
  start: "2024-09-16",
  end: "2026-08-31",
  sentence: `ML QLIKE vs ${label}: ...`,
});

const FLIP =
  "The direction of the comparison differs between the development period and the holdout: against the EWMA baseline the ML model's QLIKE was 86.1% higher on the development period (p = 0.222) but 22.2% lower on the holdout (p = 0.100). Neither period alone shows a stable advantage.";

test("a favourable message is not repeated; nothing else to show", () => {
  const verdicts = [v("hist", "historical-volatility", 20.5, 0.032, "better"), v("ewma", "EWMA", 9.1, 0.123, "no clear difference")];
  const notes = holdoutNotes({ kind: "success", text: "On the holdout the ML model's QLIKE was not higher ... This is evidence, not proof.", extra: [] }, verdicts);
  assert.deepEqual(notes, []);
});

test("the direction flip (extra) is kept as its own warning, the restated verdicts are dropped", () => {
  const verdicts = [v("hist", "historical-volatility", 26.1, 0.05, "better"), v("ewma", "EWMA", 22.2, 0.1, "no clear difference")];
  const notes = holdoutNotes({ kind: "warning", text: "On the holdout the ML model's QLIKE was not higher ...", extra: [FLIP] }, verdicts);
  assert.equal(notes.length, 1);
  assert.equal(notes[0].kind, "warning");
  assert.equal(notes[0].text, FLIP);
});

test("worse than a baseline (higher QLIKE, not significant) is always a warning naming it", () => {
  const verdicts = [v("hist", "historical-volatility", 3.0, 0.4, "no clear difference"), v("ewma", "EWMA", -4.2, 0.31, "no clear difference")];
  assert.deepEqual(worseThan(verdicts).map((x) => x.baseline), ["ewma"]);
  const notes = holdoutNotes({ kind: "warning", text: "On the holdout the ML model did worse than the EWMA baseline (...).", extra: [] }, verdicts);
  assert.equal(notes.length, 1);
  assert.equal(notes[0].kind, "warning");
  assert.match(notes[0].title, /did worse than the simple EWMA forecast$/);
  assert.match(notes[0].title, /^In the final test period \(holdout\)/);
});

test("worse than both baselines names both, and a flip is still added", () => {
  const verdicts = [v("hist", "historical-volatility", -12, 0.01, "worse"), v("ewma", "EWMA", -2, 0.6, "no clear difference")];
  const notes = holdoutNotes({ kind: "warning", text: "...", extra: [FLIP] }, verdicts);
  assert.equal(notes.length, 2);
  assert.match(notes[0].title, /the simple historical-volatility forecast and the simple EWMA forecast/);
  assert.equal(notes[1].text, FLIP);
});

test("the 'no clear advantage' info note is shown in full", () => {
  const text = "No statistically clear advantage for the ML model on the holdout: no comparison reached approximate Diebold-Mariano p < 0.05 in its favour.";
  const verdicts = [v("hist", "historical-volatility", 2, 0.4, "no clear difference"), v("ewma", "EWMA", 1, 0.7, "no clear difference")];
  const notes = holdoutNotes({ kind: "info", text, extra: [] }, verdicts);
  assert.equal(notes.length, 1);
  assert.equal(notes[0].kind, "info");
  assert.equal(notes[0].text, text);
});

test("nothing to evaluate: the message is shown in full as a warning", () => {
  const text = "The holdout has no evaluable forecasts, so the ML model cannot be compared with the baselines.";
  const notes = holdoutNotes({ kind: "warning", text, extra: [] }, [v("hist", "historical-volatility", null, null, "no clear difference", 0)]);
  assert.equal(notes.length, 1);
  assert.equal(notes[0].kind, "warning");
  assert.equal(notes[0].text, text);
});

test("an unrecognised warning without extras is never hidden", () => {
  const verdicts = [v("hist", "historical-volatility", 5, 0.2, "no clear difference")];
  const notes = holdoutNotes({ kind: "warning", text: "Something the UI does not know about.", extra: [] }, verdicts);
  assert.equal(notes.length, 1);
  assert.equal(notes[0].text, "Something the UI does not know about.");
});

test("the development rows get the same 'did worse' warning, and none when the model was not worse", () => {
  const dev = [v("hist", "historical-volatility", -40.1, 0.467, "no clear difference", 1123), v("ewma", "EWMA", -86.1, 0.222, "no clear difference", 1123)];
  const note = worseNote(dev, "development");
  assert.equal(note.kind, "warning");
  assert.match(note.title, /^In the development period the model did worse than the simple historical-volatility forecast and the simple EWMA forecast$/);
  assert.equal(worseNote([v("hist", "historical-volatility", 16.9, 0.016, "better")], "development"), null);
});

// A short-history run: the API appends the tier caveat to the holdout message's extra notes
// (src/api/views.holdout_message). It is the tier caveat, never a development / holdout flip.
const TIER =
  "Short-history analysis: SPY has 1,131 usable daily sessions since 2022-06-01 (about 4.5 years); a full analysis needs about 1,300. The model was tested with smaller windows and no hyper-parameter tuning, so there are fewer test points and these results are less reliable.";

test("short history: the tier caveat is its own titled warning, not a flip, and the info note stays", () => {
  const text =
    "No clear advantage for the model in the final test period (holdout). No comparison passed the significance test in its favour (approximate Diebold-Mariano p < 0.05), so the data cannot tell it apart from the simple baselines.";
  const verdicts = [v("hist", "historical-volatility", 38.6, 0.183, "no clear difference", 191), v("ewma", "EWMA", 26.6, 0.462, "no clear difference", 191)];
  const split = splitHoldoutNotes({ kind: "info", text, extra: [TIER] }, verdicts);
  assert.deepEqual(split.main.map((m) => [m.kind, m.text]), [["info", text]]);
  assert.deepEqual(split.tier.map((m) => [m.kind, m.title, m.text]), [["warning", "Less reliable: fewer test points", TIER]]);
  assert.deepEqual(split.extra, []);
  assert.deepEqual(holdoutNotes({ kind: "info", text, extra: [TIER] }, verdicts), [...split.main, ...split.tier]);
});

test("short history: a warning in its own words is still shown when only the tier caveat is extra", () => {
  const verdicts = [v("hist", "historical-volatility", 5, 0.2, "no clear difference")];
  const split = splitHoldoutNotes({ kind: "warning", text: "Something the UI does not know about.", extra: [TIER] }, verdicts);
  assert.deepEqual(split.main.map((m) => m.text), ["Something the UI does not know about."]);
  assert.equal(split.tier.length, 1);
  assert.deepEqual(split.extra, []);
});

test("short history with a flip: the flip stays an extra note, the tier caveat a titled warning, order kept", () => {
  const verdicts = [v("hist", "historical-volatility", 26.1, 0.05, "better"), v("ewma", "EWMA", 22.2, 0.1, "no clear difference")];
  const split = splitHoldoutNotes({ kind: "warning", text: "On the holdout the ML model's QLIKE was not higher ...", extra: [FLIP, TIER] }, verdicts);
  assert.deepEqual(split.main, []);
  assert.deepEqual(split.extra.map((m) => m.text), [FLIP]);
  assert.deepEqual(split.tier.map((m) => m.text), [TIER]);
  // A favourable success message with only the tier caveat restates the verdicts: only the caveat is shown.
  const ok = holdoutNotes({ kind: "success", text: "... This is evidence, not proof.", extra: [TIER] }, verdicts);
  assert.deepEqual(ok.map((m) => m.title), ["Less reliable: fewer test points"]);
});
