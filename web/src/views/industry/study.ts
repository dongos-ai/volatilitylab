/** The study is an immutable release. No ticker, form, server cache or remote request is involved. */
import release from "../../../../research/industry/evidence/summary.json" with { type: "json" };
import controls from "../../../../research/industry/controls.json" with { type: "json" };

export type Comparator = "gjr" | "own";
export type Weighting = "value" | "equal";
export type Choice = { h: 5 | 20; w: Weighting; vs: Comparator };
export const panels = release.panels;
export type Panel = (typeof panels)[number];
export type Model = keyof Panel["metrics"];
export const protocolDigest = release.protocol_sha256;
export { controls };

export const labels: Record<Model, string> = {
  peers: "Own + peers",
  own: "Own history",
  gjr: "GJR-GARCH",
  har_ridge: "HAR ridge",
  symmetric: "Symmetric HAR",
  lag1: "Peers delayed 1 day",
  stale: "Peers delayed 252 days",
  hist: "Trailing 20-day RMS",
  ewma: "EWMA",
};

export const industries: Record<string, string> = {
  NoDur: "Nondurables", Durbl: "Durables", Manuf: "Manufacturing", Enrgy: "Energy", HiTec: "Technology",
  Telcm: "Telecom", Shops: "Shops", Hlth: "Health", Utils: "Utilities", Other: "Other",
};

export function selection(params: Record<string, string>): Choice {
  return {
    h: params.h === "5" ? 5 : 20,
    w: params.w === "equal" ? "equal" : "value",
    vs: params.vs === "gjr" ? "gjr" : "own",
  };
}

export function choose({ h, w }: Choice): Panel {
  const found = panels.find((p) => p.horizon === h && p.weighting === w);
  if (!found) throw new Error("Missing study panel");
  return found;
}

export function series(p: Panel, vs: Comparator) {
  return p.path.map((item) => ({ date: item.date, y: item[vs] }));
}

export function matrix(p: Panel, vs: Comparator) {
  return p.industry.map((row) => ({
    name: industries[row.name] ?? row.name,
    code: row.name,
    delta: row.qlike[vs] - row.qlike.peers,
    cells: row.yearly.map((x) => ({ year: x.year, delta: x[vs] - x.peers, peer: x.peers, base: x[vs] })),
  }));
}

export function signed(value: number, decimals = 4): string {
  const n = value.toFixed(decimals);
  return Number(n) === 0 ? (0).toFixed(decimals) : n.startsWith("-") ? "−" + n.slice(1) : "+" + n;
}

export function csvResults(): string {
  const rows = ["weighting,horizon,model,dates,industry_forecasts,mean_qlike,mae_vol_pp,variance_ratio,delta_vs_peers,ci_low,ci_high,raw_p,holm_p"];
  for (const panel of panels) {
    for (const key of Object.keys(panel.metrics) as Model[]) {
      const m = panel.metrics[key];
      const contrast = key === "own" || key === "gjr" ? panel.contrasts[key] : null;
      const test = contrast?.tests[0];
      rows.push([panel.weighting, panel.horizon, key, panel.dates, panel.observations, m.qlike, m.mae_pp,
                 m.variance_ratio, contrast?.delta, test?.lo, test?.hi, test?.p, contrast?.adjusted_p].join(","));
    }
  }
  return rows.join("\r\n") + "\r\n";
}
