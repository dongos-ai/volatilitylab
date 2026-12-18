/** Aggregate at build time without filling trailing gaps or weighting sparse dates as full ones. */
import { createHash } from "node:crypto";
import { gunzipSync } from "node:zlib";

const methods = ["har", "controls", "reversal", "rotated", "restricted"];
const empty = () => [0, 0, 0, 0, 0, 0]; // number of markets, then sums in the published column order
const add = (a, b) => a.map((x, j) => x + b[j]);

export function universeStudy(read) {
  const names = ["inventory.json", "minutes.json", "daily.csv.gz", "summary.json"];
  const files = names.map(n => read("universe/" + n));
  const digest = files.map((b, i) => createHash("sha256").update(b).digest("hex") + "  " + names[i] + "\n").join("");
  if (digest !== read("universe/SHA256SUMS").toString()) throw new Error("Invalid universe digest");
  const { selected, daily } = JSON.parse(files[0]);
  const { ranking, coverage, by_asset, omit, omit_event, years, all, endpoint, other, decomposition } = JSON.parse(files[3]);
  const [header, ...lines] = gunzipSync(files[2], { maxOutputLength: 3 << 20 }).toString().trimEnd().split("\n");
  if (header !== ["date","asset","included",...methods].join(",") ||
      ranking.length !== 12 || new Set(ranking).size !== 12 || JSON.stringify(selected) !== JSON.stringify(ranking) ||
      lines.length !== 1430 * ranking.length) throw new Error("Invalid market selection or calendar");

  const days = [];
  const assets = ranking.map(key => ({
    key, volume: daily[key + "-1d-2022-11.zip"].quote_volume, endpoint: coverage[key].endpoint, spans: [],
    last: coverage[key].last_minute.slice(0, 10), alone: by_asset[key], without: omit[key],
  }));
  const totals = ranking.map(empty);
  for (let i = 0; i < 1430; i++) {
    const date = new Date(Date.UTC(2023, 0, 1 + i)).toISOString().slice(0, 10);
    const day = { date, endpoint: empty(), other: empty() };
    for (const [j, row] of assets.entries()) {
      const [d, symbol, flag, ...scores] = lines[i * ranking.length + j].split(",");
      if (d !== date || symbol !== row.key || !["0","1"].includes(flag) || scores.length !== methods.length ||
          scores.some(x => flag === "1" ? (!x.trim() || !Number.isFinite(+x) || +x < 0) : x !== "")) {
        throw new Error("Invalid market-day data on " + date);
      }
      if (flag === "0") continue;
      const cohort = row.endpoint ? "endpoint" : "other";
      const values = [1, ...scores.map(Number)];
      day[cohort] = add(day[cohort], values);
      totals[j] = add(totals[j], values);
      // Half-open ranges allow drawing coverage at any width without inventing observations.
      const span = row.spans.at(-1);
      if (span?.[1] === i) span[1]++;
      else row.spans.push([i, i + 1]);
    }
    days.push(day);
  }
  function reconcile(sample, sums) {
    if (sums[0] !== sample.rows || !sample.rows ||
        methods.some((m,j) => !(Math.abs(sums[j + 1] / sample.rows - sample.means[m]) < 1e-10))) {
      throw new Error("Market selection totals disagree");
    }
  }
  assets.forEach((row,j) => reconcile(row.alone, totals[j]));
  reconcile(all, totals.reduce(add, empty()));
  reconcile(endpoint, days.reduce((acc, day) => add(acc, day.endpoint), empty()));
  reconcile(other, days.reduce((acc, day) => add(acc, day.other), empty()));
  return { days, assets, all, endpoint, other, decomposition, omit_event, years };
}
