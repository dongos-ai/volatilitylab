/** Pure queries over the release. User-supplied route fragments never enter the evidence or file names. */
import type screen from "../../../../research/intraday/universe/summary.json";
import type bound from "../../../../research/intraday/constraint/summary.json";
import followup from "../../../../research/intraday/replication/summary.json" with { type: "json" };
import results from "../../../../research/intraday/evidence/summary.json" with { type: "json" };
import costs from "../../../../research/intraday/evidence/economics.json" with { type: "json" };
import tape from "../../../../research/intraday/evidence/tape.json" with { type: "json" };
import controls from "../../../../research/intraday/evidence/controls.json" with { type: "json" };
import native from "../../../../research/intraday/evidence/native.json" with { type: "json" };

export { results, costs, tape, controls, native };
export const repo = "https://github.com/dongos-ai/volatilitylab";
export const sources = repo + "/blob/main/research/intraday/";
export const host = "https://dongos-ai.github.io/volatilitylab/";
export const labels = {
  trailing: "Trailing 24h", har: "HAR", jump: "Jump", controls: "Controls",
  rotated: "Rotated", reversal: "Reversal", unconditional: "Unconditional", unit: "Full exposure", cash: "Cash",
};
export const help = {
  trailing: "The preceding 24 hours of variance, with no fitted terms.",
  har: "Recurring volatility over 1, 6, 24 and 168 hours, with calendar effects.",
  jump: "HAR plus jump share, downside variation and the signed hourly return.",
  controls: "Jump plus activity, imbalance, shock size, pressure and reversal measured separately.",
  rotated: "Controls plus a placebo that shifts the response by 27 minutes within the hour.",
  reversal: "Controls plus one term that pairs each shock’s pressure with its own five-minute unwind.",
};
export const sections = {
  forecasts: "Forecasts", liquidity: "Order book", holdout: "Stress test", venue: "Exchanges", constraint: "Weekly slope", universe: "Selection", intervals: "Intervals", costs: "Trading costs",
  record: "Forward record", methods: "Replication",
};
export const exchanges = { B: "Binance", Y: "Bybit" };
export const clocks = ["1","5","15"] as const;
export const blocks = { full:"Full week", exposed:"First 142", after:"Final 26" };
export const outcomes = { quiet: "Quiet", typical: "As forecast", shock: "Shock", missing: "Missing" };
export const reserveSamples = { original: "2023–Nov 2026", outside: "Skip shock week", earlier: "2022 sensitivity" };

/** One initially unused balance in the continuous, exact-arithmetic example.
 * This illustration never generates or updates an archived forecast. */
export function reserveExample(key: keyof typeof outcomes) {
  const ratio = { quiet: 0.1, typical: 1, shock: 10, missing: null }[key];
  const debit = Math.LN2 / 7;
  const issued = Math.exp(debit);
  const credit = ratio === null ? 0 : -ratio * Math.expm1(-debit);
  const extra = ratio === null ? null : debit - credit;
  return { ratio, debit, issued, credit, extra, next: Math.exp(Math.min(Math.LN2, credit)) };
}

export const warningRules = { gap: "Gap", levels: "Levels" };
export const ties = { last:"Last in file", first:"First in file" };
export const cohorts = { all: "All 12", endpoint: "At end", other: "Ended early" };
export const contrasts = {
  reversal_vs_controls: ["Reversal", "Controls", 3, 2],
  rotated_vs_controls: ["Rotated", "Controls", 4, 2],
  restricted_vs_controls: ["Restricted", "Controls", 5, 2],
  restricted_vs_har: ["Restricted", "HAR", 5, 1],
} as const;
export const periods = { primary: "2023–25", transport: "Jan–Nov 2026" };
export const samples = { primary: "2 seconds", fresh: "0.5 seconds", relaxed: "10 seconds", disjoint: "2s · disjoint" };
export const regimes = { all: "All hours", ordinary: "Ordinary", high: "High volatility" };
export const assets = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"] as const;
export const references = ["controls", "jump", "har", "rotated", "trailing"] as const;
export const models = ["trailing", "har", "jump", "controls", "rotated", "reversal"] as const;
export const horizons = ["1", "6"] as const;
export const shifts = Array.from({ length: 24 }, (_, i) => String(i));
export const probabilities = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"] as const;
export const fees = ["0", "1", "5", "10", "25"] as const;
export type Model = typeof models[number];
export type Benchmark = typeof references[number];
export type Section = keyof typeof sections;
export type Period = keyof typeof periods;
export type Asset = typeof assets[number];
export type Horizon = typeof horizons[number];
type Losses = Record<Model, number>;

interface EventHeader {
  recorded: string; seq: number; hash: string; prev: string;
}
interface Forecast {
  horizon: number; symbol: Asset; state: string; fit: string;
  models: Record<Model, { variance: number; quantiles: number[] }>;
}
interface Outcome { symbol: Asset; variance: number; qlike: Losses; input_sha256: string }
interface Issue extends EventHeader {
  type: "issue";
  body: { start: string; cutoff: string; forecasts: Forecast[]; commit: string; inputs: Record<Asset, string> };
}
interface Score extends EventHeader {
  type: "score";
  body: { issue: string; horizon: number; end: string; results: Outcome[] };
}
export interface BrowserEvidence {
  csv: string;
  universe: Pick<typeof screen, "all" | "endpoint" | "other" | "omit_event" | "years" | "decomposition"> & {
    days: { date: string; endpoint: number[]; other: number[] }[];
    assets: {
      key: string; volume: string; endpoint: boolean; spans: [number, number][]; last: string;
      alone: typeof screen.all; without: typeof screen.all;
    }[];
  };
  constraint: Pick<typeof bound, "periods" | "avax" | "kkt"> & {
    days: { date: string; means: { controls: number; har: number; restricted: number } | null }[];
  };
  ledger: (Issue | Score)[];
  receipts: { seq: number; commit: string; run: number; created: string; hash: string }[];
}

function pick<T extends string>(value: string | undefined, items: readonly T[], fallback: T): T {
  return items.find((x) => x === value) ?? fallback;
}

export function keys<T extends object>(o: T) {
  return Object.keys(o) as (keyof T & string)[];
}
export function selection(q: Record<string, string>) {
  return {
    section: pick(q.section, keys(sections), "forecasts"),
    period: pick(q.period, keys(periods), "primary"),
    h: pick(q.h, horizons, q.section === "holdout" ? "6" : "1"),
    shift: pick(q.shift, shifts, "0"),
    vs: pick(q.vs, references, "controls"),
    model: pick(q.model, models, "reversal"),
    state: pick(q.state, keys(regimes), "all"),
    age: pick(q.age, keys(samples), "primary"),
    cost: pick(q.cost, fees, "5"),
    band: q.band === "on" && (q.cost === undefined || q.cost === "5") ? "on" : "off",
    asset: pick(q.asset, assets, "BTCUSDT"),
    dates: pick(q.dates, ["all", "primary", "transport"] as const, "all"),
    capital: pick(q.capital, ["10000", "100000", "1000000"] as const, "100000"),
    grid: pick(q.grid, clocks, "5"),
    block: pick(q.block, keys(blocks), "full"),
    tie: pick(q.tie, keys(ties), "last"),
    trained: pick(q.trained, keys(exchanges), "B"),
    prices: pick(q.prices, keys(exchanges), "B"),
    observed: pick(q.observed, keys(exchanges), "B"),
    cohort: pick(q.cohort, keys(cohorts), "all"),
    contrast: pick(q.contrast, keys(contrasts), "reversal_vs_controls"),
    stage: pick(q.stage, ["primary", "stress"] as const, "primary"),
    against: pick(q.against, ["controls", "har"] as const, "controls"),
    workers: pick(q.workers, ["1", "2", "4"] as const, "1"),
    ordering: pick(q.ordering, ["matched", "swapped"] as const, "matched"),
    breakdown: pick(q.breakdown, ["each", "omit"] as const, "each"),
    book: pick(q.book, ["primary", "post", "disjoint"] as const, "primary"),
    omit: pick(q.omit, keys(followup.cohorts.assets.panels["1"].exclude_market_pct), "AVAXUSDT"),
    experiment: pick(q.experiment, ["baseline", "event_removed", "placebo"] as const, "baseline"),
    warning: pick(q.warning, keys(warningRules), "gap"),
    outcome: pick(q.outcome, keys(outcomes), "quiet"),
    reserveSample: pick(q.reserveSample, keys(reserveSamples), "original"),
    spacing: pick(q.spacing, ["60", "300"] as const, "60"),
    refit: pick(q.refit, ["controls", "reversal", "har", "restricted"] as const, "controls"),
    caseModel: pick(q.caseModel, ["controls", "reversal"] as const, "controls"),
    level: pick(q.level, ["50", "80", "90"] as const, "80"),
  } as const;
}
export type Choice = ReturnType<typeof selection>;
export type Change = (options: Partial<Choice>) => void;

interface ScheduleMoments {
  days: number; mean: number;
  sum: number[]; squares: number[]; block_squares: number[];
}

/** Only the hours sampled for scoring change. No pilot outcomes enter these historical moments. */
export function scheduleComparison(sample: ScheduleMoments, starts: readonly number[], shift: string) {
  const { days, mean, sum, squares, block_squares } = sample;
  const offset = shifts.indexOf(shift);
  if (offset < 0 || !Number.isInteger(days) || days <= 0 || !Number.isFinite(mean) ||
      starts.length !== scheduledStarts.length || starts.some((t, i) => t !== scheduledStarts[i]) ||
      [sum, squares, block_squares].some(v => v.length !== 24 || !v.every(Number.isFinite))) {
    throw new Error("Invalid historical schedule");
  }
  // The twelve shifts of either parity sample each clock hour exactly three times.
  for (const parity of [0, 1]) {
    const total = sum.reduce((a, v, i) => i % 2 === parity ? a + v : a, 0);
    if (Math.abs(total) > 1e-11) throw new Error("Unbalanced schedule moments");
  }
  const hours = starts.map(t => (t + offset) % 24).sort((a, b) => a - b);
  const gaps = sum.map(total => mean + total / days);
  const rms = (v: number[]) => Math.sqrt(v.reduce((a, b) => a + b, 0) / v.length) / days;
  // In one block each shift is drawn without replacement from 12 of the same parity.
  const balanced = squares.map((v, i) => {
    const block = block_squares[i]!;
    if (v < 0 || block < 0 || block > 12 * v + 1e-11 || sum[i]! ** 2 > days * v + 1e-11) {
      throw new Error("Inconsistent schedule moments");
    }
    return Math.max(0, 12 * v - block) / 11;
  });
  return {
    hours, selected: gaps[offset]!, change: sum[offset]! / days,
    low: Math.min(...gaps), high: Math.max(...gaps), positive: gaps.filter(v => v > 0).length,
    fixed: rms(sum.map(v => v * v)), independent: rms(squares), balanced: rms(balanced),
  };
}

export function pairingExample(ordering: Choice["ordering"]) {
  const high = ordering === "matched" ? 80 : 20;
  const low = 100 - high;
  const product = 0.6 * ((0.9 + 0.1) / 2) * ((high + low) / 200);
  const joint = 0.3 * (0.9 * high + 0.1 * low) / 100;
  return { high, low, joint, product };
}

export function format(x: number, d = 2) {
  return x.toFixed(d).replace("-", "−");
}
export function signed(x: number, d = 3) {
  return Math.abs(Number(x.toFixed(d))) === 0 ? format(0, d) : (x > 0 ? "+" : "") + format(x, d);
}
export const count = (x: number) => x.toLocaleString("en-US");
export const pct = (x: number, d = 1) => format(100 * x, d) + "%";
const calendar = new Intl.DateTimeFormat("en-GB", {
  day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
});

export const dateLabel = (s: string) => calendar.format(new Date(s.slice(0, 10) + "T00:00Z"));
export const monthLabel = (date: string) => date.slice(date.indexOf(" ") + 1);

export interface Day {
  date: string; daily: number | null; value: number | null; base: number | null; candidate: number | null;
}
export function history(csv: string, { period, h, vs }: Choice): Day[] {
  const [header, ...lines] = csv.trim().split("\n");
  const fields = ["period", "date", "included", "horizon", ...models];
  if (header !== fields.join(",")) throw new Error("Invalid score columns");
  const ref = fields.indexOf(vs);
  const rev = fields.indexOf("reversal");
  let acc = 0;
  const rows: Day[] = [];
  for (const line of lines) {
    const cells = line.split(",");
    if (cells[0] !== period || cells[3] !== h) continue;
    const date = cells[1]!;
    if (cells[2] === "False") {
      rows.push({ date, daily: null, value: null, base: null, candidate: null });
      continue;
    }
    const base = Number(cells[ref]);
    const candidate = Number(cells[rev]);
    if (!cells[ref] || !cells[rev] || cells[2] !== "True" || !Number.isFinite(base + candidate)) {
      throw new Error("Invalid observed loss");
    }
    const daily = base - candidate;
    acc += daily;
    rows.push({ date, daily, value: acc, base, candidate });
  }
  const sample = results.periods[period];
  const panel = sample.panels[h];
  if (rows.length !== sample.days + sample.excluded.length ||
      Math.abs(acc - panel.contrasts[vs].delta * sample.days) > 1e-8) throw new Error("Daily scores disagree with the study");
  return rows;
}

export function dailyCSV(rows: Day[], { period, h, vs }: Choice) {
  const header = "period,date_utc,horizon_hours,comparator,included,comparator_qlike,reversal_qlike,delta,cumulative_delta";
  const lines = rows.map(r => [period, r.date, h, vs, Number(r.daily !== null), r.base, r.candidate, r.daily, r.value].join(","));
  return [header, ...lines, ""].join("\n");
}

export function restrictedPath({ constraint }: BrowserEvidence, { stage, against }: Choice): Day[] {
  const period = constraint.periods[stage];
  let total = 0;
  return constraint.days.filter(r => r.date >= period.start && r.date < period.end_exclusive)
    .map(({ date, means }) => {
      if (!means) return { date, daily: null, value: null, base: null, candidate: null };
      const base = means[against];
      const candidate = means.restricted;
      const daily = base - candidate;
      total += daily;
      return { date, daily, value: total, base, candidate };
    });
}

export function account(c: Choice) {
  const scope = costs.periods[c.period];
  const table = scope.results.filter(row => row.model === c.model);
  const baseline = table.find(row => row.bps === 0)!;
  const paid = table.find(row => row.bps === Number(c.cost))!;
  const band = scope.band.find(row => row.model === c.model)!;
  const selected = c.band === "on" ? band : paid;
  return { scope, baseline, paid, band, selected, table };
}

export function pilot(packet: BrowserEvidence, { asset, h, model }: Choice) {
  const issues = packet.ledger.filter((e): e is Issue => e.type === "issue");
  return issues.map(issue => {
    const f = issue.body.forecasts.find(r => r.symbol === asset && r.horizon === +h)!;
    const score = packet.ledger.find((e): e is Score =>
      e.type === "score" && e.body.issue === issue.hash && e.body.horizon === +h);
    const actual = score?.body.results.find(r => r.symbol === asset);
    const pred = f.models[model];
    const receipt = packet.receipts.find(row => row.hash === issue.hash);
    const scoreReceipt = score && packet.receipts.find(row => row.hash === score.hash);
    const lead = receipt ? (Date.parse(issue.body.start) - Date.parse(receipt.created)) / 1000 - 1 : null;
    return { issue, score, receipt, scoreReceipt, lead, actual, f, point: Math.sqrt(pred.variance), quantiles: pred.quantiles };
  });
}

export const scheduledStarts = [6, 7, 12, 13, 18, 19] as const;

export function publicationWindows(packet: BrowserEvidence, c: Choice) {
  const rows = pilot(packet, c);
  const hour = 3_600_000;
  const midnight = Date.UTC(2026, 11, 16);
  return scheduledStarts.map(start => {
    const expected = midnight + start * hour;
    const r = rows.find(row => Date.parse(row.issue.body.start) === expected);
    const published = r?.receipt ? (Date.parse(r.receipt.created) - midnight) / hour : null;
    return { start, end: start + Number(c.h), published, row: r };
  });
}

export function pilotCSV(packet: BrowserEvidence, c: Choice, all = false) {
  const header = [
    "issued_at", "published_at", "lead_seconds_at_least", "data_cutoff", "refit", "target_start", "target_end",
    "horizon_hours", "symbol", "model", "variance", ...probabilities.map(q => "vol_" + q),
    "outcome_variance", "qlike", "scored_at", "score_published_at", "issue_commit", "score_commit",
    "forecast_input_sha256", "outcome_input_sha256", "score_hash", "record_hash",
  ];
  const lines = [header.join(",")];
  for (const asset of all ? assets : [c.asset])
    for (const h of all ? horizons : [c.h])
      for (const model of all ? models : [c.model])
        for (const r of pilot(packet, { ...c, asset, h, model })) {
          const b = r.issue.body;
          const end = new Date(Date.parse(b.start) + Number(h) * 3_600_000).toISOString();
          lines.push([
            r.issue.recorded, r.receipt?.created, r.lead, b.cutoff, r.f.fit, b.start, end,
            h, asset, model, r.f.models[model].variance, ...r.quantiles, r.actual?.variance,
            r.actual?.qlike[model], r.score?.recorded, r.scoreReceipt?.created, r.receipt?.commit,
            r.scoreReceipt?.commit, b.inputs[asset], r.actual?.input_sha256, r.score?.hash, r.issue.hash,
          ].join(","));
        }
  return lines.join("\n") + "\n";
}

/** Each market-day contributes once. A time step with no observations has no plotted value. */
export function universePath(u: BrowserEvidence["universe"], { cohort, contrast }: Choice) {
  const [,, model, base] = contrasts[contrast];
  let total = 0;
  let rows = 0;
  const path = u.days.map(day => {
    const sum = (j: number) => cohort === "all" ? day.endpoint[j]! + day.other[j]! : day[cohort][j]!;
    const n = sum(0);
    const date = day.date;
    if (!n) return { date, n, benchmark: null, candidate: null, daily: null, value: null };
    rows += n;
    const benchmark = sum(base);
    const candidate = sum(model);
    const daily = benchmark - candidate;
    total += daily;
    return { date, n, benchmark, candidate, daily, value: total };
  });
  const group = u[cohort];
  if (rows !== group.rows || !(Math.abs(total / rows - group.contrasts[contrast].delta) < 1e-10)) {
    throw new Error("Market-day path disagrees with the study");
  }
  return path;
}
