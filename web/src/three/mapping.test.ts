// @ts-nocheck -- node:test types are not part of the app's tsconfig (no @types/node); this file is
// never bundled. Run from web/:  node --test src/three/mapping.test.ts
//
// Checks that the 3D scenes place values on linear scales without altering them, that missing
// values leave holes, that the camera framing keeps every corner in view, and that the flat-twin
// tables carry the payload's full-precision numbers.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  COMPACT_WIDTH,
  FRAME_FILL,
  LABEL_EDGE,
  LANDSCAPE_SIZE,
  LANDSCAPE_VIEW,
  REGIME_SIZE,
  REGIME_VIEW,
  cameraBasis,
  forecastNoteY,
  fitCamera,
  hexToRgb,
  landscapeCurtains,
  landscapeDataLines,
  landscapeForecastTable,
  landscapeLayout,
  landscapeRamp,
  landscapeSurface,
  landscapeValuesTable,
  landscapeWindowTable,
  mapLinear,
  monthTicks,
  niceRange,
  niceStep,
  orbitDirection,
  orientedInsets,
  padBounds,
  percentDigits,
  placeInside,
  projectedRect,
  rampRgb,
  regimeCaption,
  regimeCurrentTable,
  regimeLayout,
  regimeStatesTable,
  safeProjection,
  srgbToLinear,
} from "./mapping.ts";

const close = (a: number, b: number, eps = 1e-9): void => assert.ok(Math.abs(a - b) <= eps, `${a} != ${b}`);

function landscapeFixture(overrides = {}) {
  return {
    scene: "volatility_landscape",
    provenance: "observed",
    dates: ["2025-01-30", "2025-01-31", "2025-02-03", "2025-02-04"],
    windows: [5, 20],
    z: [
      [0.1, 0.2, null, 0.4],
      [0.15, 0.25, 0.3, 0.35],
    ],
    latest: { date: "2025-02-04", horizon: 20, point: 0.3, lower: 0.2, upper: 0.5, coverage: 0.8, trailing: { "5": 0.4, "20": 0.35 } },
    sampling_note: "Every 2nd session.",
    alt: "fixture",
    ...overrides,
  };
}

function regimeFixture() {
  return {
    scene: "regime_space",
    provenance: "out_of_sample",
    axes: [
      { key: "x", label: "Annualised 20-session realised volatility", kind: "vol" },
      { key: "y", label: "60-session momentum (log return)", kind: "fraction_pct" },
      { key: "z", label: "Drawdown from the 252-session high", kind: "fraction_pct" },
    ],
    points: [
      { date: "2025-01-01", x: 0.1, y: -0.2, z: -0.3, state_id: 1 },
      { date: "2025-01-02", x: 0.3, y: 0.1, z: 0, state_id: 2 },
      { date: "2025-01-03", x: 0.5, y: 0.4, z: -0.1, state_id: 2 },
      { date: "2025-01-04", x: Number.NaN, y: 0.4, z: -0.1, state_id: 1 },
    ],
    states: [
      { state_id: 1, label: "Low-vol uptrend", display: "S1 · Low-vol uptrend", color_index: 0, glyph: "circle", n: 30 },
      { state_id: 2, label: "High-vol downtrend", display: "S2 · High-vol downtrend", color_index: 1, glyph: "square", n: 10 },
    ],
    current: { date: "2025-01-03", x: 0.5, y: 0.4, z: -0.1, state_id: 2, probability: 0.9 },
    sampling_note: "All 3 causal out-of-sample sessions.",
    alt: "fixture",
  };
}

test("niceStep and niceRange give nice, covering ticks", () => {
  assert.equal(niceStep(0.1535), 0.2);
  assert.equal(niceStep(0.2235), 0.25);
  assert.equal(niceStep(0.3175), 0.5);
  const r = niceRange(0, 0.614, 5, { lo: 0 });
  assert.deepEqual(r, { lo: 0, hi: 0.8, step: 0.2, values: [0, 0.2, 0.4, 0.6, 0.8] });
  const dd = niceRange(-0.454, 0, 5, { hi: 0 });
  assert.equal(dd.hi, 0);
  assert.ok(dd.lo <= -0.454);
  assert.ok(dd.values.includes(0));
  const flat = niceRange(0.2, 0.2, 5);
  assert.ok(flat.hi > flat.lo);
  assert.equal(percentDigits(0.25), 0);
  assert.equal(percentDigits(0.025), 1);
});

test("landscape heights are the values on one linear scale from 0", () => {
  const scene = landscapeFixture();
  const layout = landscapeLayout(scene);
  assert.equal(layout.yScale.d0, 0);
  assert.equal(layout.yRange.lo, 0);
  assert.ok(layout.yRange.hi >= 0.5, "the scale covers the forecast upper bound");
  const surf = landscapeSurface(scene, layout, landscapeRamp("#121417", "#5B9BF0", "#E6E8EB"));
  // vertex (row 1, col 2) = 0.3
  const k = 1 * 4 + 2;
  close(surf.positions[k * 3 + 1], (0.3 / layout.yRange.hi) * LANDSCAPE_SIZE.height, 1e-6);
  close(surf.positions[k * 3 + 1], mapLinear(layout.yScale, 0.3), 1e-6);
  // x runs left to right, rows back to front
  assert.ok(surf.positions[0] < surf.positions[3]);
  assert.ok(layout.zs[0] < layout.zs[1]);
});

test("missing values leave holes instead of zeros", () => {
  const scene = landscapeFixture();
  const layout = landscapeLayout(scene);
  const surf = landscapeSurface(scene, layout, landscapeRamp("#121417", "#5B9BF0", "#E6E8EB"));
  // 3 quads, the two touching the null (row 0, col 2) are dropped -> 1 quad = 2 triangles
  assert.equal(surf.indices.length, 6);
  const missing = 2; // vertex index of the null
  assert.ok(!Array.from(surf.indices).includes(missing));
  const lines = landscapeDataLines(scene, layout);
  // row 0: segments 0-1 only (1-2 and 2-3 touch the null); row 1: 3 segments; ribs at month ticks
  assert.ok(lines.length / 6 >= 4);
});

test("surface triangles face up", () => {
  const scene = landscapeFixture({ z: [[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]] });
  const layout = landscapeLayout(scene);
  const s = landscapeSurface(scene, layout, [[0, 0, 0]]);
  const p = (i) => [s.positions[i * 3], s.positions[i * 3 + 1], s.positions[i * 3 + 2]];
  for (let t = 0; t < s.indices.length; t += 3) {
    const [a, b, c] = [p(s.indices[t]), p(s.indices[t + 1]), p(s.indices[t + 2])];
    const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const ny = u[2] * v[0] - u[0] * v[2];
    assert.ok(ny > 0, "normal points up");
  }
  const curtains = landscapeCurtains(scene, layout, [[0, 0, 0]]);
  assert.ok(curtains.indices.length > 0);
});

test("the forecast slab spans the interval on the matching window row", () => {
  const scene = landscapeFixture();
  const layout = landscapeLayout(scene);
  assert.ok(layout.slab);
  assert.equal(layout.slab.row, 1); // horizon 20 = windows[1]
  close(layout.slab.yLower, mapLinear(layout.yScale, 0.2));
  close(layout.slab.yUpper, mapLinear(layout.yScale, 0.5));
  close(layout.slab.yPoint, mapLinear(layout.yScale, 0.3));
  assert.ok(layout.slab.x0 > LANDSCAPE_SIZE.width / 2, "after the last session");
  const noRow = landscapeLayout(landscapeFixture({ latest: { ...landscapeFixture().latest, horizon: 7 } }));
  assert.equal(noRow.slab.row, null);
  const none = landscapeLayout(landscapeFixture({ latest: { ...landscapeFixture().latest, point: null } }));
  assert.equal(none.slab, null);
});

test("month ticks sit on the first session of a month", () => {
  const dates = [];
  for (let m = 0; m < 24; m++) {
    const y = 2024 + Math.floor((m + 9) / 12);
    const mm = ((m + 9) % 12) + 1;
    dates.push(`${y}-${String(mm).padStart(2, "0")}-03`, `${y}-${String(mm).padStart(2, "0")}-17`);
  }
  const ticks = monthTicks(dates, 5);
  assert.ok(ticks.length > 0 && ticks.length <= 5);
  for (const t of ticks) {
    assert.equal(dates[t.index], t.date);
    assert.ok(t.date.endsWith("-03"), "first shown session of the month");
    assert.match(t.label, /^(Jan|Jul) \d{4}$/);
  }
  assert.deepEqual(monthTicks(["2025-01-02", "2025-01-03"], 5).map((t) => t.label), ["2025-01-02", "2025-01-03"]);
});

test("colour helpers", () => {
  assert.deepEqual(hexToRgb("#ff0000"), [1, 0, 0]);
  close(srgbToLinear(1), 1);
  close(srgbToLinear(0), 0);
  const ramp = [[0, 0, 0], [1, 1, 1]];
  assert.deepEqual(rampRgb(ramp, -1), [0, 0, 0]);
  assert.deepEqual(rampRgb(ramp, 2), [1, 1, 1]);
  assert.deepEqual(rampRgb(ramp, 0.5), [0.5, 0.5, 0.5]);
});

test("regime points map linearly per axis; incomplete points are dropped", () => {
  const scene = regimeFixture();
  const layout = regimeLayout(scene);
  assert.equal(layout.total, 3);
  assert.deepEqual(layout.groups.map((g) => [g.stateId, g.count, g.glyph]), [[1, 1, "circle"], [2, 2, "square"]]);
  const g2 = layout.groups[1];
  close(g2.positions[0], mapLinear(layout.scales.x, 0.3), 1e-6); // Float32 positions
  close(g2.positions[1], mapLinear(layout.scales.y, 0.1), 1e-6);
  close(g2.positions[2], mapLinear(layout.scales.z, 0), 1e-6);
  assert.equal(layout.ranges.z.hi, 0, "drawdown 0 is the front face");
  close(mapLinear(layout.scales.z, 0), REGIME_SIZE.z / 2);
  assert.deepEqual(layout.current, [mapLinear(layout.scales.x, 0.5), mapLinear(layout.scales.y, 0.4), mapLinear(layout.scales.z, -0.1)]);
  assert.equal(layout.currentGroup.stateId, 2);
  assert.match(regimeCaption(scene, layout), /Each axis is linear/);
  const noCurrent = regimeLayout({ ...scene, current: { ...scene.current, x: null } });
  assert.equal(noCurrent.current, null);
});

test("safe projection centres the view in the free area", () => {
  const plain = safeProjection(800, 400, { top: 0, right: 0, bottom: 0, left: 0 }, 30);
  assert.equal(plain.fullWidth, 800);
  assert.equal(plain.offsetX, 0);
  close(plain.tanY, Math.tan((15 * Math.PI) / 180));
  const p = safeProjection(1000, 420, { top: 10, right: 260, bottom: 30, left: 60 }, 30);
  const cx = 60 + (1000 - 60 - 260) / 2;
  const cy = 10 + (420 - 10 - 30) / 2;
  close(p.fullWidth / 2 - p.offsetX, cx);
  close(p.fullHeight / 2 - p.offsetY, cy);
  assert.ok(p.fullWidth >= 1000 + p.offsetX - 1e-9);
  // insets larger than half the canvas are scaled down
  const big = safeProjection(300, 300, { top: 0, right: 400, bottom: 0, left: 0 }, 30);
  assert.ok(big.tanX > 0);
});

const DEG = Math.PI / 180;

/** Camera basis orthonormal and right-handed (u x v = f), matching camera.lookAt with up = +y. */
test("cameraBasis is orthonormal and matches orbitDirection", () => {
  for (const [yaw, pitch] of [[0, 0.2], [0.4, 0.35], [2.5, 1.1], [-1, 0.1]]) {
    const { f, u, v } = cameraBasis(yaw, pitch);
    const d = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    close(d(f, u), 0);
    close(d(f, v), 0);
    close(d(u, v), 0);
    for (const w of [f, u, v]) close(d(w, w), 1);
    const cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    cross.forEach((c, i) => close(c, f[i]));
    orbitDirection(yaw, pitch).forEach((c, i) => close(c, f[i]));
    assert.equal(u[1], 0, "no roll: screen right stays horizontal");
  }
});

/** Canvas, label room (compact below COMPACT_WIDTH, turned with the yaw), projection and fit, as CameraRig does it. */
function frameScene(view, bounds, w, h, yaw = view.yaw0, pitch = view.pitch0) {
  const pad = orientedInsets(w < COMPACT_WIDTH ? view.labelPadCompact : view.labelPad, yaw);
  const proj = safeProjection(w, h, pad, view.fov);
  const fit = fitCamera(bounds, yaw, pitch, proj.tanX, proj.tanY);
  const rect = (b, y = yaw, p = pitch) => projectedRect(b, fit.target, fit.distance, y, p, proj, view.fov);
  return { pad, proj, fit, rect };
}

test("fitCamera fills the safe rectangle on the binding axis and centres the box on the other", () => {
  const bounds = { min: [-3.2, 0, -1.3], max: [3.4, 2.7, 1.55] };
  const pad = { top: 30, right: 20, bottom: 40, left: 70 };
  for (const [w, h] of [[800, 400], [360, 450], [1000, 300]]) {
    for (const [yaw, pitch] of [[0.4, 0.35], [-0.6, 0.2], [2.8, 0.5]]) {
      const proj = safeProjection(w, h, pad, 30);
      const fit = fitCamera(bounds, yaw, pitch, proj.tanX, proj.tanY);
      const r = projectedRect(bounds, fit.target, fit.distance, yaw, pitch, proj, 30);
      const safeW = w - pad.left - pad.right;
      const safeH = h - pad.top - pad.bottom;
      // inside the safe rectangle, with FRAME_FILL breathing room
      assert.ok(r.left >= pad.left - 1e-6 && r.right <= w - pad.right + 1e-6, `x inside at ${w}x${h}`);
      assert.ok(r.top >= pad.top - 1e-6 && r.bottom <= h - pad.bottom + 1e-6, `y inside at ${w}x${h}`);
      // centred in the safe rectangle on both axes (to a fraction of a pixel)
      close((r.left + r.right) / 2, pad.left + safeW / 2, 0.05);
      close((r.top + r.bottom) / 2, pad.top + safeH / 2, 0.05);
      // tight: the binding axis uses FRAME_FILL of the safe size
      const used = Math.max((r.right - r.left) / safeW, (r.bottom - r.top) / safeH);
      close(used, FRAME_FILL, 0.002);
      assert.ok(fit.near > 0 && fit.far > fit.near);
    }
  }
});

test("landscape framing: the surface fills 60-85 % of the stage width at the default angle, centred", () => {
  const layout = landscapeLayout(landscapeFixture());
  const bounds = padBounds(layout.bounds, LANDSCAPE_VIEW.boundsPad);
  // 16:9 and 4:5 stages, plus the overview hero at 1440 px (655 x 353 view) and a phone (330 x 210)
  for (const [w, h] of [[640, 360], [960, 540], [360, 450], [480, 600], [655, 353], [330, 210]]) {
    const { pad, rect } = frameScene(LANDSCAPE_VIEW, bounds, w, h);
    const data = rect(layout.bounds);
    const cover = (data.right - data.left) / w;
    assert.ok(cover >= 0.6 && cover <= 0.85, `landscape covers ${cover.toFixed(3)} of ${w}x${h}`);
    // the framed box (data + label anchors) stays inside the room left for the labels
    const box = rect(bounds);
    assert.ok(box.left >= pad.left - 0.5 && box.right <= w - pad.right + 0.5, `x inside at ${w}x${h}`);
    assert.ok(box.top >= pad.top - 0.5 && box.bottom <= h - pad.bottom + 0.5, `y inside at ${w}x${h}`);
    // vertically centred in the stage (the top and bottom label rooms differ by a few px only)
    const mid = (data.top + data.bottom) / 2;
    assert.ok(Math.abs(mid - h / 2) <= 0.05 * h, `vertical centre ${mid.toFixed(1)} of ${h}`);
    // no large empty band below the surface: at most as much room below as above (plus 5 %)
    assert.ok(h - data.bottom <= data.top + 0.05 * h, `room below ${(h - data.bottom).toFixed(0)} px, above ${data.top.toFixed(0)} px`);
  }
});

test("regime framing: the points box fills 60-85 % of the view width at the default angle", () => {
  const layout = regimeLayout(regimeFixture());
  const bounds = padBounds(layout.bounds, REGIME_VIEW.boundsPad);
  // 16:9 and 4:5 views; 752 x 440 is the view beside the legend column at 1440 px, 330 x 250 a phone
  for (const [w, h] of [[640, 360], [960, 540], [360, 450], [752, 440], [330, 250]]) {
    const { pad, rect } = frameScene(REGIME_VIEW, bounds, w, h);
    const data = rect(layout.bounds);
    const cover = (data.right - data.left) / w;
    assert.ok(cover >= 0.6 && cover <= 0.85, `regime covers ${cover.toFixed(3)} of ${w}x${h}`);
    const box = rect(bounds);
    assert.ok(box.left >= pad.left - 0.5 && box.right <= w - pad.right + 0.5, `x inside at ${w}x${h}`);
    assert.ok(box.top >= pad.top - 0.5 && box.bottom <= h - pad.bottom + 0.5, `y inside at ${w}x${h}`);
    const mid = (data.top + data.bottom) / 2;
    assert.ok(Math.abs(mid - h / 2) <= 0.05 * h, `vertical centre ${mid.toFixed(1)} of ${h}`);
  }
});

// FRAME_FILL leaves the room for the parallax; at most about a pixel of the label room is used.
test("the pointer parallax around the fitted target stays inside the label room", () => {
  const cases = [
    [LANDSCAPE_VIEW, padBounds(landscapeLayout(landscapeFixture()).bounds, LANDSCAPE_VIEW.boundsPad)],
    [REGIME_VIEW, padBounds(regimeLayout(regimeFixture()).bounds, REGIME_VIEW.boundsPad)],
  ];
  for (const [view, bounds] of cases) {
    for (const [w, h] of [[640, 360], [360, 450], [1000, 440]]) {
      const { pad, rect } = frameScene(view, bounds, w, h);
      for (const dy of [-2.5, 0, 2.5]) {
        for (const dp of [-1.5, 0, 1.5]) {
          const r = rect(bounds, view.yaw0 + dy * DEG, view.pitch0 + dp * DEG);
          assert.ok(r.left >= pad.left - 1.5 && r.right <= w - pad.right + 1.5, `parallax x at ${w}x${h} ${dy}/${dp}`);
          assert.ok(r.top >= pad.top - 1.5 && r.bottom <= h - pad.bottom + 1.5, `parallax y at ${w}x${h} ${dy}/${dp}`);
        }
      }
    }
  }
});

test("the forecast slab and the anchor of its note stay in view at every orbit angle", () => {
  const scene = landscapeFixture();
  const layout = landscapeLayout(scene);
  const bounds = padBounds(layout.bounds, LANDSCAPE_VIEW.boundsPad);
  const s = layout.slab;
  const slabBox = { min: [s.x0, s.yLower, s.z0], max: [s.x1, s.yUpper, s.z1] };
  const note = [s.x1, forecastNoteY(scene, layout), (s.z0 + s.z1) / 2];
  const noteBox = { min: note, max: note };
  for (const [w, h] of [[655, 353], [330, 210]]) {
    for (let deg = 0; deg < 360; deg += 15) {
      for (const pitch of [LANDSCAPE_VIEW.pitch0, 10 * DEG, 60 * DEG]) {
        const { rect } = frameScene(LANDSCAPE_VIEW, bounds, w, h, deg * DEG, pitch);
        const r = rect(slabBox);
        assert.ok(r.left >= 0 && r.right <= w && r.top >= 0 && r.bottom <= h, `slab in view at yaw ${deg}, ${w}x${h}`);
        // the note box itself is then kept inside by placeInside (tested below)
        const n = rect(noteBox);
        assert.ok(n.left >= 0 && n.left <= w && n.top >= 0 && n.top <= h, `note anchor in view at yaw ${deg}, ${w}x${h}`);
      }
    }
  }
});

test("label room turns with the scene: left and right swap smoothly when the camera goes behind", () => {
  const pad = { top: 30, right: 12, bottom: 26, left: 76 };
  assert.deepEqual(orientedInsets(pad, 0), pad);
  const behind = orientedInsets(pad, Math.PI);
  close(behind.left, 12);
  close(behind.right, 76);
  const side = orientedInsets(pad, Math.PI / 2);
  close(side.left, 44);
  close(side.right, 44);
  assert.equal(side.top, 30);
  assert.equal(side.bottom, 26);
});

test("titles and notes are mirrored and clamped to stay inside the stage", () => {
  const stage = [400, 300];
  // fits: placed from the anchor plus the offset
  assert.deepEqual(placeInside([100, 100], [80, 20], stage, "left", "bottom", [-10, -12]), [90, 68]);
  assert.deepEqual(placeInside([200, 100], [80, 20], stage, "center", "top", [0, 26]), [160, 126]);
  // a right-aligned note near the left edge flips to the other side of its anchor
  assert.deepEqual(placeInside([30, 100], [120, 40], stage, "right", "bottom", [0, -6]), [30, 54]);
  // a left-aligned title near the right edge flips too (its x offset mirrored)
  assert.deepEqual(placeInside([350, 100], [100, 20], stage, "left", "bottom", [-36, -12]), [286, 68]);
  // ... and is clamped when the mirrored side does not fit either
  assert.deepEqual(placeInside([380, 100], [100, 20], stage, "left", "bottom", [-36, -12]), [400 - LABEL_EDGE - 100, 68]);
  // clamped at the top edge and at the right edge when neither side fits
  const [x, y] = placeInside([200, 5], [300, 20], stage, "left", "bottom", [0, -6]);
  assert.equal(y, LABEL_EDGE);
  assert.ok(x >= LABEL_EDGE && x + 300 <= 400 - LABEL_EDGE);
  // centred labels never flip, only clamp
  assert.deepEqual(placeInside([10, 150], [60, 20], stage, "center", "middle"), [LABEL_EDGE, 140]);
});

test("flat-twin tables carry the payload numbers unchanged", () => {
  const scene = landscapeFixture();
  const w = landscapeWindowTable(scene);
  assert.equal(w.rows[0].latest, 0.4);
  assert.equal(w.rows[0].low, 0.1);
  assert.equal(w.rows[0].low_date, "2025-01-30");
  assert.equal(w.rows[0].high, 0.4);
  assert.equal(w.rows[1].high_date, "2025-02-04");
  assert.equal(w.provenance, "observed");
  const f = landscapeForecastTable(scene);
  assert.deepEqual([f.rows[0].point, f.rows[0].lower, f.rows[0].upper, f.rows[0].coverage], [0.3, 0.2, 0.5, 0.8]);
  assert.equal(f.provenance, "forecast");
  const all = landscapeValuesTable(scene);
  assert.equal(all.rows.length, 4);
  assert.equal(all.rows[0].date, "2025-02-04"); // newest first
  assert.equal(all.rows[1].w5, null); // the missing value stays missing
  const reg = regimeFixture();
  const cur = regimeCurrentTable(reg);
  assert.deepEqual([cur.rows[0].probability, cur.rows[0].x, cur.rows[0].y, cur.rows[0].z], [0.9, 0.5, 0.4, -0.1]);
  assert.equal(cur.rows[0].state, "S2 · High-vol downtrend");
  const st = regimeStatesTable(reg);
  close(st.rows.reduce((a, r) => a + r.share, 0), 1);
  assert.deepEqual(st.rows.map((r) => r.plotted), [2, 2]);
  assert.equal(st.rows[1].marker, "Square (cube in 3D)");
});
