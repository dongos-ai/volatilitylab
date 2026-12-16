import { test } from "node:test";
import assert from "node:assert/strict";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { readExperiment } from "../build/intradayData.mjs";
import { parseHash, buildHash, isRunView, RUN_VIEWS } from "../src/lib/routes.ts";
import {
  account, assets, dailyCSV, dateLabel, fees, monthLabel, history, horizons, keys, models, periods, pilot, references, results, restrictedPath,
  selection,
} from "../src/views/intraday/study.ts";

const data = readExperiment();

test("intraday study has an independent shareable route with finite, validated controls", () => {
  assert.match(monthLabel(dateLabel("2025-09-30")), /^Sep(t)? 2025$/);
  const route = parseHash(buildHash("intraday", { section: "holdout", period: "transport" }));
  assert.equal(route.id, "intraday");
  assert.equal(isRunView("intraday"), false);
  assert.equal(RUN_VIEWS.length, 6);
  const view = selection(route.params);
  assert.equal(view.section, "holdout");
  assert.equal(view.period, "transport");
  assert.equal(view.h, "6");
  assert.deepEqual(selection({ section: "__proto__", age: "toString", cost: "0.0001", h: "0", vs: "invalid", state: "constructor", model: "", asset: "???" }), selection({}));
  assert.equal(selection({ cost: "10", band: "on" }).band, "off");
  assert.deepEqual(selection({ spacing: "30", refit: "constructor", capital: "1", dates: "every" }), selection({}));
  assert.equal(selection({ spacing: "300" }).spacing, "300");
});

test("every forecast control reproduces the paired mean, excluded dates and CSV columns", () => {
  for (const period of keys(periods)) for (const h of horizons) for (const vs of references) {
    const options = selection({ period, h, vs });
    const rows = history(data.csv, options);
    const scope = results.periods[period];
    const p = scope.panels[h];
    const ok = rows.filter(r => r.daily !== null);
    assert.equal(ok.length, scope.days);
    assert.deepEqual(rows.filter(r => r.daily === null).map(r => r.date), scope.excluded);
    assert.ok(Math.abs(ok.at(-1)!.value! / ok.length - p.contrasts[vs].delta) < 1e-12);
    const lines = dailyCSV(rows, options).trim().split("\n");
    assert.equal(lines.length - 1, rows.length);
    for (const [i, day] of rows.entries()) {
      const cells = lines[i + 1]!.split(",");
      assert.deepEqual(cells.slice(0, 5), [period, day.date, h, vs, day.daily === null ? "0" : "1"]);
      assert.equal(cells.length, 9);
      if (day.daily === null) assert.deepEqual(cells.slice(5), ["", "", "", ""]);
      else assert.equal(+cells[5]! - +cells[6]!, +cells[7]!);
    }
  }
  const columns = data.csv.split("\n")[1]!.split(",");
  columns[7] = "9.5";
  assert.throws(() => history(data.csv.replace(data.csv.split("\n")[1]!, columns.join(",")), selection({})), /disagree/);
  assert.throws(() => history(data.csv.replace(",controls,", ",typo,"), selection({})), /score columns/);
});

test("the six-market exercise keeps the original calendar and agrees with both loss contrasts", () => {
  assert.ok(!("fits" in data.constraint));
  for (const stage of ["primary", "stress"] as const) for (const against of ["controls", "har"] as const) {
    const sample = data.constraint.periods[stage];
    const path = restrictedPath(data, selection({stage, against}));
    const present = path.filter(r => r.value !== null);
    assert.deepEqual(path.filter(r => r.value === null).map(r => r.date), sample.excluded);
    assert.equal(present.length * 144, sample.n);
    assert.ok(Math.abs(present.at(-1)!.value! / sample.days - sample.delta[against]) < 1e-12);
  }
  assert.equal(selection({stage: "__proto__", against:"typo"}).stage, "primary");
  assert.equal(selection({stage: "stress", against:"har"}).against, "har");
});

test("account selection keeps separate band and hourly paths, including entry and terminal fees", () => {
  for (const period of keys(periods)) for (const model of models) for (const cost of fees) {
    const { scope, paid, table, selected } = account(selection({ period, model, cost }));
    assert.equal(selected, paid);
    assert.equal(selected.model, model);
    assert.equal(selected.bps, +cost);
    assert.equal(selected.wealth.length, scope.months.length);
    assert.ok(Math.abs(selected.wealth.at(-1)! * 100 - 100 - selected.mean.return_pct) < 1e-6);
    assert.equal(table.length, fees.length);
    for (let i = 1; i < table.length; i++) assert.ok(table[i-1]!.mean.return_pct > table[i]!.mean.return_pct);
    const alt = account(selection({ period, model, cost, band: "on" }));
    assert.equal(alt.selected, cost === "5" ? alt.band : paid);
  }
});

test("each forward outcome joins the correct issue across all instruments and horizons", () => {
  for (const asset of assets) for (const h of horizons) for (const model of models) {
    const c = selection({ asset, h, model });
    const rows = pilot(data,c);
    assert.ok(rows.length >= 2);
    assert.equal(pilot({ ...data, ledger: data.ledger.slice(0, 2) }, c).filter(r => r.actual).length, 0);
    assert.equal(pilot({ ...data, ledger: [] }, c).length, 0);
    for (const r of rows) {
      assert.equal(r.f.symbol, asset);
      assert.equal(r.f.horizon, +h);
      assert.ok(Date.parse(r.issue.recorded) < Date.parse(r.issue.body.start));
      if (!r.actual) { assert.equal(r.score, undefined); continue; }
      assert.equal(r.score!.body.issue, r.issue.hash);
      assert.equal(r.actual.symbol, asset);
      const ratio = r.actual.variance / r.f.models[model].variance;
      assert.ok(Math.abs(ratio - 1 - Math.log(ratio) - r.actual.qlike[model]) < 1e-12);
      assert.ok(Date.parse(r.score!.recorded) >= Date.parse(r.issue.body.start) + (+h*60+1)*60000);
    }
  }
});

test("building the portable view refuses altered scores, ledger gaps and resequenced receipts", () => {
  const root = mkdtempSync(join(tmpdir(), "volatilitylab-test-"));
  const source = fileURLToPath(new URL("../../research/intraday/", import.meta.url));
  try {
    for (const dir of ["evidence", "forward", "constraint"]) cpSync(join(source, dir), join(root, dir), { recursive: true });
    const manifest = join(root,"evidence/SHA256SUMS");
    const original = readFileSync(manifest);
    writeFileSync(manifest, original.toString().slice(4));
    assert.throws(() => readExperiment(root), /evidence digest/);
    writeFileSync(manifest, original);
    const bound = join(root,"constraint/summary.json");
    const saved = readFileSync(bound);
    writeFileSync(bound, saved.subarray(1));
    assert.throws(() => readExperiment(root), /constraint digest/);
    writeFileSync(bound, saved);
    const receipt = join(root,"pilot.json");
    writeFileSync(receipt, JSON.stringify({ records: [{ seq: 2, run: 12, hash: data.ledger[0]!.hash }] }));
    assert.throws(() => readExperiment(root), /receipts/);
    rmSync(receipt);
    const path = join(root,"forward/000001.json");
    const content = readFileSync(path,"utf8");
    writeFileSync(path,content.replace("BTCUSDT","ETHUSDT"));
    assert.throws(() => readExperiment(root), /forecast chain/);
    rmSync(path);
    assert.throws(() => readExperiment(root), /forecast chain/);
  } finally {
    rmSync(root, {recursive: true,force: true});
  }
});
