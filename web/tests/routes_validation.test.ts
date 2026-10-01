import { test } from "node:test";
import assert from "node:assert/strict";
import { DEFAULT_VIEW, buildHash, parseHash } from "../src/lib/routes.ts";
import { mapServerErrors, validateForm } from "../src/lib/validation.ts";
import type { FormInputs } from "../src/api/types.ts";

test("hash routes", () => {
  assert.deepEqual(parseHash("#/forecasts"), { id: "forecasts", params: {}, canonical: true });
  assert.equal(parseHash("").id, DEFAULT_VIEW);
  assert.equal(parseHash("").canonical, false);
  assert.equal(parseHash("#/nonsense").id, DEFAULT_VIEW);
  assert.equal(parseHash("#/Regimes/").id, "regimes");
  assert.equal(parseHash("#/Regimes/").canonical, false);
  assert.deepEqual(parseHash("#/forecasts?h=5").params, { h: "5" });
  assert.equal(parseHash("#/gallery").id, "gallery");
  assert.equal(buildHash("backtest", { strategy: "vt_ml" }), "#/backtest?strategy=vt_ml");
});

const base: FormInputs = {
  mode: "synthetic",
  ticker: "SPY",
  benchmark: "SPY",
  start: "2016-01-01",
  end: "2026-09-30",
  horizon: 20,
  model: "gbm_qlike",
  target_vol_pct: 10,
  commission_bps: 1,
  slippage_bps: 1,
  rebalance_band_pct: 5,
  cash_rate_pct: 0,
  min_train_size: 504,
  calibration_size: 252,
  refit_every: 21,
  holdout_fraction: 0.3,
  n_states: 4,
  tune: true,
  point_model_training: "all_observable",
  synthetic_seed: 7,
};

test("valid defaults produce no errors", () => {
  assert.deepEqual(validateForm(base, { minStartDate: "1990-01-01", today: "2026-09-30", refitChoices: [5, 10, 21, 42, 63] }), {});
});

test("range, date and required-field errors", () => {
  const errors = validateForm(
    { ...base, ticker: " ", target_vol_pct: 45, n_states: 3.5, start: "2020-01-01", end: "2019-01-01" },
    { today: "2026-09-30" },
  );
  assert.ok(errors.ticker);
  assert.match(errors.target_vol_pct ?? "", /from 5 to 30/);
  assert.match(errors.n_states ?? "", /whole number/);
  assert.match(errors.end ?? "", /after the start date/);
  assert.match(validateForm({ ...base, end: "2027-01-01" }, { today: "2026-09-30" }).end ?? "", /after today/);
});

test("form messages ask the reader to type, never to 'enter' (a banned whole word in the trading-language guard)", () => {
  const errors = Object.values(
    validateForm({ ...base, ticker: " ", start: "x", end: "y", target_vol_pct: 45, n_states: 3.5, commission_bps: Number.NaN }, { today: "2026-09-30" }),
  );
  assert.ok(errors.length >= 5, JSON.stringify(errors));
  for (const e of errors) {
    assert.doesNotMatch(e ?? "", /\benter\b/i, e);
    assert.match(e ?? "", /^Type /, e);
  }
});

test("server errors map to fields without losing any", () => {
  const mapped = mapServerErrors(["Ticker 'XX Y' is not a valid symbol", "Something unrelated went wrong"]);
  assert.deepEqual(mapped.ticker, ["Ticker 'XX Y' is not a valid symbol"]);
  assert.equal(Object.keys(mapped).length, 1);
});
