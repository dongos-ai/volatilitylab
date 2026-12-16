/** Only the published aggregates and canonical forecast records can enter the static explorer. */
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, existsSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";
import { universeStudy } from "./universeData.mjs";

const study = fileURLToPath(new URL("../../research/intraday/", import.meta.url));
const id = "virtual:intraday-data";
const bytes = ["controls.json", "daily.csv.gz", "economics.json", "native.json", "summary.json", "tape.json"];
const sha = (value) => createHash("sha256").update(value).digest("hex");

// Reduce to daily cross-market means at build time. Retain the 1,236 fit certificates in the source packet.
function boundStudy(read) {
  const dir = "constraint/";
  const [daily, pins, summary] = ["daily.csv.gz", "minutes.json", "summary.json"].map(name => read(dir + name));
  const manifest = sha(daily) + "  daily.csv.gz\n" + sha(pins) + "  minutes.json\n" + sha(summary) + "  summary.json\n";
  if (manifest !== read(dir + "SHA256SUMS").toString("utf8")) throw new Error("Invalid constraint digest");
  const { periods, avax, kkt } = JSON.parse(summary);
  const markets = Object.keys(periods.primary.by_market).sort();
  const [fields, ...rows] = gunzipSync(daily, { maxOutputLength: 1 << 20 }).toString("utf8").trim().split("\n");
  if (fields !== "date,asset,included,controls,har,restricted" || markets.length !== 6) throw new Error("Invalid study columns");
  const days = [];
  for (const sample of Object.values(periods)) {
    const excluded = new Set(sample.excluded);
    const first = Date.parse(sample.start);
    const n = sample.days + excluded.size;
    const totals = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const date = new Date(first + i * 86_400_000).toISOString().slice(0, 10);
      const observed = !excluded.has(date);
      const scores = [0, 0, 0];
      for (const [offset, symbol] of markets.entries()) {
        const [day, market, flag, ...values] = rows[days.length * markets.length + offset].split(",");
        if (day !== date || market !== symbol || flag !== String(Number(observed)) || values.length !== 3) {
          throw new Error("Unbalanced constraint calendar");
        }
        for (const [j, x] of values.entries()) {
          if (observed ? (!x || !Number.isFinite(+x) || +x < 0) : x !== "") throw new Error("Invalid constraint score");
          scores[j] += Number(x) / markets.length;
        }
      }
      scores.forEach((v, j) => { totals[j] += v; });
      days.push({ date, means: observed ? { controls:scores[0], har:scores[1], restricted:scores[2] } : null });
    }
    for (const [i, model] of ["controls", "har", "restricted"].entries()) {
      if (Math.abs(totals[i] / sample.days - sample.means[model]) > 1e-10) throw new Error("Constraint means disagree");
    }
  }
  if (days.length * markets.length !== rows.length) throw new Error("Extra constraint rows");
  return { periods, avax, kkt, days };
}

export function readExperiment(root = study, watch = () => {}) {
  const read = (file) => {
    const source = resolve(root, file);
    watch(source);
    return readFileSync(source);
  };
  const files = new Map(bytes.map((name) => [name, read("evidence/" + name)]));
  const manifest = bytes.map((name) => sha(files.get(name)) + "  " + name + "\n").join("");
  if (manifest !== read("evidence/SHA256SUMS").toString("utf8")) throw new Error("Invalid intraday evidence digest");
  const csv = gunzipSync(files.get("daily.csv.gz"), { maxOutputLength: 1 << 20 }).toString("utf8");
  const names = readdirSync(resolve(root, "forward")).filter((n) => n.endsWith(".json")).sort();
  let prev = "0".repeat(64);
  const ledger = names.map((name, index) => {
    const raw = read("forward/" + name).toString("utf8");
    const event = JSON.parse(raw);
    // Preserve Python's full floating-point spelling when checking the hash.
    const payload = raw.replace(/,"hash":"[a-f0-9]{64}","prev":/, ',"prev":');
    if (name !== String(index + 1).padStart(6, "0") + ".json" || event.seq !== index + 1 ||
        event.prev !== prev || event.hash !== sha(payload)) throw new Error("Broken forecast chain at " + name);
    prev = event.hash;
    return event;
  });
  if (!existsSync(resolve(root, "pilot.json"))) throw new Error("Missing publication receipts");
  const receipt = JSON.parse(read("pilot.json"));
  // A new event is committed before the public run ID exists. Only validate the published prefix during collection.
  const rows = receipt?.records;
  if (!Array.isArray(rows) || !rows.length || rows.length > ledger.length || receipt.head !== rows.at(-1)?.hash) {
    throw new Error("Publication receipts have the wrong head or length");
  }
  for (const [i, r] of rows.entries()) {
    const event = ledger[i];
    const sent = Date.parse(r?.created);
    const recorded = Date.parse(event.recorded);
    if (r?.seq !== i + 1 || r.hash !== event.hash || !Number.isSafeInteger(r.run) || r.run <= 0 ||
        !/^[a-f0-9]{40}$/.test(r.commit) || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/.test(r.created) ||
        !Number.isFinite(sent) || !Number.isFinite(recorded) || sent + 1000 <= recorded ||
        (i > 0 && sent < Date.parse(rows[i - 1].created)) ||
        (event.type === "issue" && !(sent + 1000 <= Date.parse(event.body.start)))) {
      throw new Error("Publication receipts do not match the forecast record or target clock");
    }
  }
  return { csv, ledger, receipts: receipt.records, constraint: boundStudy(read), universe: universeStudy(read) };
}

export default function intradayData() {
  return {
    name: "volatilitylab-intraday",
    resolveId(name) { if (name === id) return "\0" + id; },
    load(name) {
      if (name !== "\0" + id) return;
      const data = readExperiment(study, (path) => this.addWatchFile(path));
      return "export default " + JSON.stringify(data);
    },
  };
}
