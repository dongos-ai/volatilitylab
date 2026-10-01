// @ts-nocheck -- node:test types are not part of the app's tsconfig (no @types/node); this file is
// never bundled. Run from web/:  node --test src/views/forecasts/plainLabels.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { plainFactLabel } from "./plainLabels.ts";

test("headline fact labels read plain words first, the technical term second", () => {
  assert.equal(plainFactLabel("Point forecast (annualised)"), "Forecast volatility (% a year)");
  assert.equal(plainFactLabel("80% prediction interval"), "80 % range (prediction interval)");
  assert.equal(plainFactLabel("90 % prediction interval"), "90 % range (prediction interval)");
  assert.equal(plainFactLabel("Realised holdout coverage"), "Share inside the range, final test (holdout coverage)");
  assert.equal(plainFactLabel("Baselines at the same close"), "Simple forecasts at the same close (baselines)");
});

test("unknown labels are kept exactly", () => {
  assert.equal(plainFactLabel("Training cutoff"), "Training cutoff");
  assert.equal(plainFactLabel("Something new (units)"), "Something new (units)");
});
