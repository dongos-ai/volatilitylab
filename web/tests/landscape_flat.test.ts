// The volatility landscape's flat twin and captions (src/three/mapping.ts) for a scene WITHOUT a
// model forecast: a basic analysis sends `latest.point` (and lower / upper / coverage) as null.
// Screen-reader users, users without WebGL and users of the flat view must not get a "Latest
// forecast" table of n/a cells; the twin says there is no model forecast instead.
import { test } from "node:test";
import assert from "node:assert/strict";
import type { VolatilityLandscapeScene } from "../src/api/types.ts";
import {
  LANDSCAPE_NO_MODEL_LEGEND,
  LANDSCAPE_NO_MODEL_NOTE,
  landscapeCaption,
  landscapeForecastTable,
  landscapeHasForecast,
  landscapeLayout,
  landscapeWindowTable,
} from "../src/three/mapping.ts";
import { hasLandscapeForecast } from "../src/views/overview/landscape.ts";
import { findTradingInstructions } from "../src/views/overview/glance/glanceModel.ts";

function scene(latest: Partial<VolatilityLandscapeScene["latest"]> = {}): VolatilityLandscapeScene {
  return {
    scene: "volatility_landscape",
    provenance: "observed",
    dates: ["2026-08-31", "2026-09-01", "2026-09-02", "2026-09-03"],
    windows: [5, 20, 60],
    z: [
      [0.41, 0.44, 0.39, 0.52],
      [0.48, 0.47, 0.46, 0.5],
      [0.55, 0.54, 0.55, 0.56],
    ],
    latest: {
      date: "2026-09-03",
      horizon: 20,
      point: 0.3,
      lower: 0.2,
      upper: 0.5,
      coverage: 0.8,
      trailing: { "5": 0.52, "20": 0.5, "60": 0.56 },
      ...latest,
    },
    sampling_note: "Every session of the last 4.",
    alt: "fixture",
  };
}

/** A basic analysis: no model, so every forecast field is null (typed as numbers in the contract). */
const basic = scene({ point: null as never, lower: null as never, upper: null as never, coverage: null as never });

test("a scene without a model forecast has no forecast table (never a table of n/a cells)", () => {
  assert.equal(landscapeHasForecast(basic), false);
  assert.equal(hasLandscapeForecast(basic), false, "the same check as the Overview hero");
  assert.equal(landscapeForecastTable(basic), null);
  // NaN is not a forecast either.
  assert.equal(landscapeForecastTable(scene({ point: Number.NaN })), null);
  // The observed part of the twin is unaffected.
  const w = landscapeWindowTable(basic);
  assert.deepEqual(
    w.rows.map((r) => r.latest),
    [0.52, 0.5, 0.56],
  );
  assert.equal(w.provenance, "observed");
});

test("a scene with a model forecast keeps its forecast table, numbers unchanged", () => {
  const full = scene();
  assert.equal(landscapeHasForecast(full), true);
  const f = landscapeForecastTable(full);
  assert.ok(f);
  assert.equal(f.title, "Latest forecast");
  assert.equal(f.provenance, "forecast");
  assert.deepEqual([f.rows[0]?.point, f.rows[0]?.lower, f.rows[0]?.upper, f.rows[0]?.coverage], [0.3, 0.2, 0.5, 0.8]);
});

test("the caption and the note say why there is no forecast, without trading language", () => {
  const caption = landscapeCaption(basic, landscapeLayout(basic));
  assert.match(caption, /No model forecast in this analysis: observed volatility only/);
  assert.doesNotMatch(caption, /forecast interval/i);
  // A run with a point forecast but no interval keeps the older, precise sentence.
  const noRange = scene({ lower: null as never, upper: null as never });
  assert.match(landscapeCaption(noRange, landscapeLayout(noRange)), /No forecast interval is available for this run\./);
  assert.equal(LANDSCAPE_NO_MODEL_LEGEND, "No model forecast in this analysis: observed volatility only");
  assert.match(LANDSCAPE_NO_MODEL_NOTE, /basic analysis has no tested model/);
  for (const text of [caption, LANDSCAPE_NO_MODEL_LEGEND, LANDSCAPE_NO_MODEL_NOTE]) assert.deepEqual(findTradingInstructions(text), [], text);
});
