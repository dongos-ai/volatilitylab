// @ts-nocheck -- node:test types are not part of the app's tsconfig (no @types/node); this file is
// never bundled. Run from web/:  node --test src/views/common/text.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { joinAnd, leadAndRest, sentenceCase, splitLabelPrefix, splitTitle } from "./text.ts";

test("sentenceCase only changes the first letter", () => {
  assert.equal(sentenceCase("split- and dividend-adjusted close"), "Split- and dividend-adjusted close");
  assert.equal(sentenceCase("  QLIKE by year "), "QLIKE by year");
  assert.equal(sentenceCase(null), "");
});

test("splitTitle takes the last parenthetical as the detail", () => {
  assert.deepEqual(splitTitle("Development period (optimistic: used for tuning) (2020-03-02 to 2024-08-15, n = 1,123)"), {
    title: "Development period (optimistic: used for tuning)",
    detail: "2020-03-02 to 2024-08-15, n = 1,123",
  });
  assert.deepEqual(splitTitle("Per-fold results"), { title: "Per-fold results", detail: null });
});

test("leadAndRest turns an ALL-CAPS stamp into a sentence-case lead without changing the words", () => {
  const label =
    "RETROSPECTIVE (in-sample): posteriors from one mixture fitted on the full sample. Not an out-of-sample result; use the causal walk-forward assignments.";
  const { lead, rest } = leadAndRest(label);
  assert.equal(lead, "Retrospective (in-sample):");
  assert.equal(rest, "posteriors from one mixture fitted on the full sample. Not an out-of-sample result; use the causal walk-forward assignments.");
  assert.equal(`${lead} ${rest}`.toLowerCase(), label.toLowerCase());
  assert.deepEqual(leadAndRest("Retrospective (in-sample): already sentence case"), {
    lead: null,
    rest: "Retrospective (in-sample): already sentence case",
  });
});

test("joinAnd", () => {
  assert.equal(joinAnd([]), "");
  assert.equal(joinAnd(["a"]), "a");
  assert.equal(joinAnd(["a", "b"]), "a and b");
  assert.equal(joinAnd(["a", "b", "c"]), "a, b and c");
});

test("splitLabelPrefix keeps the label (sentence case) and the sentence unchanged", () => {
  const text = "[SYNTHETIC DEMO DATA] h = 5, holdout 2024-09-05 to 2026-09-23 (n = 535): the ML model's QLIKE was 20.5% lower.";
  assert.deepEqual(splitLabelPrefix(text), {
    label: "Synthetic demo data",
    rest: "h = 5, holdout 2024-09-05 to 2026-09-23 (n = 535): the ML model's QLIKE was 20.5% lower.",
  });
  assert.deepEqual(splitLabelPrefix("h = 20, holdout 2024-09-16 to 2026-08-31"), { label: null, rest: "h = 20, holdout 2024-09-16 to 2026-08-31" });
  assert.deepEqual(splitLabelPrefix("[Draft] text"), { label: "Draft", rest: "text" });
});
