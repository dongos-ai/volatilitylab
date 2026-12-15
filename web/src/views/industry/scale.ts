import earlier from "../../../../research/calibration/evidence/earlier/summary.json" with { type: "json" };
import recent from "../../../../research/calibration/evidence/recent/summary.json" with { type: "json" };

export const scalePanels = [
  ...earlier.panels.map(results => ({ era: "earlier", results, title: "1967–1989" } as const)),
  ...recent.panels.map(results => ({ era: "recent", results, title: "2005–2024" } as const)),
];

type ScalePanel = (typeof scalePanels)[number]["results"];
type Model = keyof ScalePanel["metrics"];

export function gapBreakdown(panel: ScalePanel) {
  return {
    fullHar: panel.metrics.har_ridge.qlike, rawGjr: panel.metrics.gjr.qlike,
    gap: panel.scale.raw_gap, scale: panel.scale.removable_gap, residual: panel.scale.residual_gap,
  };
}

export function scaleCsv(): string {
  const rows = ["era,horizon,model,start,end,dates,industry_forecasts,qlike,mae_vol_pp,variance_ratio,raw_har_minus_scaled,ci_low,ci_high,raw_p,holm_p"];
  for (const { era, results: p } of scalePanels) {
    for (const key of Object.keys(p.metrics) as Model[]) {
      const m = p.metrics[key];
      const c = key === "har_ridge_504" ? p.contrasts.har_ridge : null;
      const test = c?.tests[0];
      rows.push([era, p.horizon, key, p.start, p.end, p.dates, p.observations, m.qlike, m.mae_pp,
                 m.variance_ratio, c?.delta, test?.lo, test?.hi, test?.p, c?.adjusted_p].join(","));
    }
  }
  return rows.join("\r\n") + "\r\n";
}
