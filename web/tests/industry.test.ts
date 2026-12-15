import { test } from "node:test";
import assert from "node:assert/strict";
import { buildHash, isRunView, parseHash, RUN_VIEWS } from "../src/lib/routes.ts";
import { choose, csvResults, matrix, panels, selection, series, signed } from "../src/views/industry/study.ts";

test("study is a standalone route with shareable, validated control state", () => {
  const route = parseHash(buildHash("industry", { h: 5, w: "equal", vs: "gjr" }));
  assert.equal(route.id, "industry");
  assert.equal(isRunView("industry"), false);
  assert.equal(RUN_VIEWS.length, 6);
  assert.deepEqual(selection(route.params), { h: 5, w: "equal", vs: "gjr" });
  assert.deepEqual(selection({ h: "6", w: "bogus", vs: "whatever" }), { h: 20, w: "value", vs: "own" });
});

test("every control combination reconciles chart endpoints, industry means, and inference status", () => {
  assert.equal(panels.length, 4);
  for (const w of ["value", "equal"] as const) {
    for (const h of [5, 20] as const) {
      for (const vs of ["own", "gjr"] as const) {
        const p = choose({ h, w, vs });
        const c = p.contrasts[vs];
        assert.equal(p.observations, p.dates * 10);
        assert.equal(c.adjusted_p === null, w === "equal");
        const points = series(p, vs);
        assert.equal(points.length, 240);
        assert.ok(Math.abs(points.at(-1)!.y / p.dates - c.delta) < 1e-10);
        const rows = matrix(p, vs);
        assert.equal(rows.length, 10);
        assert.ok(rows.every((row) => row.cells.length === 20));
        assert.ok(Math.abs(rows.reduce((x, row) => x + row.delta, 0) / 10 - c.delta) < 1e-10);
        assert.ok(Math.abs(rows[0]!.cells[0]!.delta - (p.industry[0]!.yearly[0]![vs] - p.industry[0]!.yearly[0]!.peers)) < 1e-10);
      }
    }
  }
});

test("CSV always exports the full family, including failures and controls", () => {
  const rows = csvResults().trim().split("\r\n");
  assert.equal(rows.length, 37);
  assert.ok(rows[0]!.includes("holm_p"));
  assert.ok(rows.some((row) => row.startsWith("value,20,gjr,") && row.includes(",0.154")));
  assert.ok(rows.some((row) => row.startsWith("equal,5,stale,")));
  assert.equal(signed(-0.000001, 2), "0.00");
  assert.equal(signed(0.0471, 2), "+0.05");
});
