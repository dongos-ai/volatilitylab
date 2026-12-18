import { test } from "node:test";
import assert from "node:assert/strict";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { readExperiment } from "../build/intradayData.mjs";
import { parseHash, buildHash, isRunView, RUN_VIEWS } from "../src/lib/routes.ts";
import {
  account, pairingExample, pilotCSV, probabilities, publicationWindows, assets, dailyCSV, dateLabel, fees, monthLabel, history, horizons, keys, models, periods, pilot, references, results, restrictedPath,
  selection, cohorts, contrasts, universePath, reserveExample, outcomes,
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
  assert.deepEqual(selection({ trained: "__proto__", prices: "A", observed: "Q", grid: "30", block: "constructor", tie: "t" }), selection({}));
  assert.equal(selection({section:"venue", prices:"Y", observed:"Y", grid:"15"}).grid, "15");
});

test("one reserve balance charges on issue and credits only the matured outcome", () => {
  assert.deepEqual(selection({ outcome: "constructor", reserveSample: "__proto__" }), selection({}));
  assert.equal(selection({ outcome: "shock", reserveSample: "earlier" }).reserveSample, "earlier");
  const loss = (y: number, f: number) => y / f - 1 - Math.log(y / f);
  for (const key of keys(outcomes)) {
    const x = reserveExample(key);
    assert.ok(Math.abs(Math.log(x.issued) * 7 - Math.LN2) < 1e-14);
    assert.ok(x.next >= 1 && x.next <= 2 && Math.log(x.next) <= x.credit + 1e-13);
    if (x.ratio === null) {
      assert.equal(x.next, 1);
      assert.equal(x.extra, null);
    } else {
      assert.ok(Math.abs(loss(x.ratio, x.issued) - loss(x.ratio, 1) - x.extra!) < 1e-13);
    }
  }
  assert.ok(reserveExample("quiet").extra! > 0);
  assert.ok(reserveExample("shock").extra! < 0);
  assert.equal(reserveExample("shock").next, 2);
});

test("swapping the unwind keeps both marginals fixed and reverses covariance", () => {
  const a = pairingExample("matched");
  const b = pairingExample("swapped");
  assert.equal(a.high, b.low);
  assert.equal(a.product, b.product);
  assert.ok(Math.abs(a.joint - .222) < 1e-14);
  assert.ok(Math.abs(b.joint - .078) < 1e-14);
  assert.ok(Math.abs((a.joint - a.product) + (b.joint - b.product)) < 1e-14);
  assert.equal(selection({ordering:"constructor"}).ordering, "matched");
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

test("pilot exports retain publication times, all quantiles and blank outcomes", () => {
  const choices = selection({ h:"6", model:"jump", asset:"ETHUSDT" });
  const windows = publicationWindows(data, choices);
  assert.deepEqual(windows.map(w => w.end), [12,13,18,19,24,25]);
  assert.equal(windows[0]!.row!.lead, 2318);
  assert.equal(windows[1]!.row!.lead, 2775);
  const partial = { ...data, ledger:data.ledger.slice(0,2), receipts:data.receipts.slice(0,1) };
  const [title, first, second] = pilotCSV(partial, choices).trim().split("\n");
  const columns = title!.split(",");
  const fields = (csv: string) => Object.fromEntries(csv.split(",").map((v,i) => [columns[i],v]));
  const row = fields(first!);
  assert.equal(row["published_at"], data.receipts[0]!.created);
  assert.equal(row["target_end"], "2026-12-16T12:00:00.000Z");
  assert.equal(row["lead_seconds_at_least"], "2318");
  assert.equal(row["horizon_hours"], "6");
  assert.equal(row["symbol"], choices.asset);
  assert.equal(fields(second!)["published_at"], "");
  for (const col of ["outcome_variance","score_published_at","qlike","scored_at","score_hash","outcome_input_sha256"]) {
    assert.equal(row[col], "");
  }
  assert.deepEqual(probabilities.map(k => Number(row["vol_" + k])), windows[0]!.row!.quantiles);
  const all = pilotCSV(data, choices, true).trim().split("\n").slice(1);
  assert.equal(all.length, pilot(data, choices).length * assets.length * horizons.length * models.length);
  const rows = all.map(fields);
  assert.equal(new Set(rows.map(x => [x.record_hash,x.symbol,x.horizon_hours,x.model].join("|"))).size,rows.length);
  const settled = rows.filter(x => x.outcome_variance);
  assert.equal(settled.length, data.ledger.filter(x => x.type === "score").length * assets.length * models.length);
  for (const r of settled) {
    const ratio = Number(r.outcome_variance) / Number(r.variance);
    assert.ok(Math.abs(Number(r.qlike) - (ratio - 1 - Math.log(ratio))) < 1e-12);
  }
});

test("building the portable view refuses altered scores, ledger gaps and resequenced receipts", () => {
  const root = mkdtempSync(join(tmpdir(), "volatilitylab-test-"));
  const source = fileURLToPath(new URL("../../research/intraday/", import.meta.url));
  try {
    for (const dir of ["evidence", "forward", "constraint", "universe", "pilot.json"]) cpSync(join(source, dir), join(root, dir), { recursive: true });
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
    const screen = join(root,"universe/daily.csv.gz");
    const scores = readFileSync(screen);
    writeFileSync(screen, scores.subarray(1));
    assert.throws(() => readExperiment(root), /universe digest/);
    writeFileSync(screen, scores);
    const receipt = join(root,"pilot.json");
    const receipts = JSON.parse(readFileSync(receipt, "utf8"));
    const shortened = structuredClone(receipts);
    shortened.records.pop();
    shortened.head = shortened.records.at(-1).hash;
    writeFileSync(receipt, JSON.stringify(shortened));
    assert.throws(() => readExperiment(root), /receipts/);
    // Shortening the ledger and the matching receipts together must fail too.
    const tail = join(root, "forward/000018.json");
    const score = readFileSync(tail);
    rmSync(tail);
    assert.throws(() => readExperiment(root), /receipts/);
    writeFileSync(tail, score);
    for (const change of [{ seq: 2 }, { run: 0 }, { commit: "invalid" }, { hash: "a".repeat(64) },
      { created:"2026-12-16T05:20:00Z" }, { created:"2026-12-16T06:00:00Z" }, { created:"invalid" }]) {
      const mod = structuredClone(receipts);
      Object.assign(mod.records[0], change);
      writeFileSync(receipt, JSON.stringify(mod));
      assert.throws(() => readExperiment(root), /receipts/);
    }
    writeFileSync(receipt, JSON.stringify({ ...receipts, head: "0".repeat(64) }));
    assert.throws(() => readExperiment(root), /receipts/);
    rmSync(receipt);
    assert.throws(() => readExperiment(root), /receipts/);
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

test("selection paths give equal weight to each eligible market-day and preserve gaps", () => {
  const u = data.universe;
  for (const cohort of keys(cohorts)) for (const contrast of keys(contrasts)) {
    const days = universePath(u, selection({ cohort, contrast }));
    const group = u[cohort];
    assert.equal(days.length, 1430);
    assert.equal(days.at(-1)!.value, null);
    const filled = days.filter(p => p.n > 0);
    assert.equal(filled.length, group.dates);
    assert.equal(filled.reduce((n, p) => n + p.n, 0), group.rows);
    const ref = filled.reduce((s, p) => s + p.benchmark!, 0);
    const pct = 100 * filled.at(-1)!.value! / ref;
    assert.ok(Math.abs(pct - group.contrasts[contrast].pct) < 1e-10);
  }
  for (const asset of u.assets) {
    assert.equal(asset.spans.reduce((n,[a,b]) => n + b - a, 0), asset.alone.rows);
    assert.equal(asset.without.rows + asset.alone.rows, u.all.rows);
    assert.equal(asset.endpoint, asset.last === "2026-11-30");
  }
  assert.deepEqual(selection({ cohort: "constructor", contrast: "toString" }), selection({}));
  const bad = structuredClone(u);
  bad.days[0]!.endpoint[3]! += 1;
  assert.throws(() => universePath(bad, selection({})), /path disagrees/);
});

test("the six-hour warning rule is shareable and independent of the market and horizon controls", () => {
  const params = { section: "holdout", h: "1", omit: "TRXUSDT" };
  const initial = selection(params);
  assert.equal(initial.warning, "gap");
  for (const warning of ["gap", "levels"] as const) {
    const route = parseHash(buildHash("intraday", { ...params, warning }));
    assert.deepEqual(selection(route.params), { ...initial, warning });
  }
  assert.deepEqual(selection({ ...params, warning: "__proto__" }), initial);
});
