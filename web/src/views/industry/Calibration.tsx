import { useState } from "react";
import { saveScores } from "./export";
import { gapBreakdown, scaleCsv, scalePanels } from "./scale";
import { signed } from "./study";

/** Keep the new two-test family separate from the peer model and its controls. */
export function Calibration() {
  const [index, setIndex] = useState(0);
  const { results, title } = scalePanels[index]!;
  const gap = gapBreakdown(results);
  const corrected = results.metrics.har_ridge_504;
  const wins = results.industry.filter((row) => row.qlike.har_ridge_504 < row.qlike.har_ridge).length;
  const rows = [
    ["HAR ridge", gap.fullHar],
    ["HAR ridge, corrected", corrected.qlike],
    ["GJR-GARCH", gap.rawGjr],
    ["GJR-GARCH, corrected", results.metrics.gjr_504.qlike],
  ] as const;
  const max = Math.max(...rows.map((row) => row[1]));
  const inspect = (row: number) => {
    setIndex(row);
    document.getElementById("is-scale-result")?.focus();
  };
  return (
    <section id="is-calibration" tabIndex={-1} aria-labelledby="is-calibration-title" className="is-section is-cal">
      <div className="is-label">Follow-up study · Value-weighted portfolios</div>
      <div className="is-section-top">
        <h2 id="is-calibration-title">Can past misses improve the next forecast?</h2>
        <button type="button" className="is-screen-only is-download" onClick={() => saveScores(scaleCsv(), "volatilitylab-scale-scores.csv")}>
          Export follow-up CSV
        </button>
      </div>
      <p>HAR ridge often underestimated variance. To correct it, multiply each industry’s next variance forecast by
        the average of its last 504 realised-to-forecast variance ratios. Only completed outcomes count.
        At 20 days, the newest ratio comes from a forecast made 20 sessions ago.</p>
      <p>We chose the rule after seeing 2005–2024 and tested it on a separate history from 1967–1989.
        The two earlier horizons form a new testing family. The recent period is descriptive.
        Both eras use the same US data source.</p>
      <div className="is-scroll" role="region" tabIndex={0} aria-label="Delayed scale correction results">
        <table className="is-table">
          <caption className="visually-hidden">QLIKE reduction versus raw HAR ridge and change in absolute volatility error. Select an era to see the QLIKE scores.</caption>
          <thead><tr><th scope="col">Era and horizon</th><th scope="col">Lower loss</th><th scope="col">95% interval for gain</th><th scope="col">Holm p</th><th scope="col">Δ MAE (pp)</th></tr></thead>
          <tbody>
            {scalePanels.map(({ results: p, title: label }, i) => {
              const c = p.contrasts.har_ridge;
              const test = c.tests[0]!;
              return (
                <tr key={label + p.horizon} className={i === index ? "is-highlight" : ""}>
                  <th scope="row"><button type="button" className="is-jump" aria-pressed={i === index} onClick={() => inspect(i)}>
                    {label} · {p.horizon} days
                  </button></th>
                  <td>{c.pct.toFixed(2)}%</td>
                  <td>{signed(test.lo, 4)} to {signed(test.hi, 4)}</td>
                  <td>{c.adjusted_p?.toFixed(4) ?? "—"}</td>
                  <td className="is-negative">{signed(p.metrics.har_ridge_504.mae_pp - p.metrics.har_ridge.mae_pp, 3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="is-note">The intervals measure absolute QLIKE gains using the same 63-session resampling method. Only the earlier five-day test cleared 5% after adjustment.
        Absolute volatility error increased in every row. <span className="is-screen-only">Choose a row to inspect the comparison below.</span></p>
      <div id="is-scale-result" tabIndex={-1} aria-live="polite" className="is-scale-result">
        <h3>{title} · {results.horizon} days · {results.dates.toLocaleString("en-US")} forecast dates</h3>
        <div className="is-robust">
          <div>
            <p>Mean QLIKE · Lower is better</p>
            {rows.map(([name, score]) => <div key={name} className="is-scale-bar">
              <div><span>{name}</span><strong>{score.toFixed(4)}</strong></div>
              <div aria-hidden="true"><i style={{ width: 100 * score / max + "%" }} /></div>
            </div>)}
          </div>
          <div>
            <p>Correction reduced HAR ridge’s loss in <strong>{wins} of 10 industries</strong>.
              GJR-GARCH still had the lowest average loss. Applying the same correction to GJR-GARCH made its score worse.</p>
            <p><strong>In hindsight,</strong> giving each model its best constant multiplier for each industry
              would shrink the gap from {gap.gap.toFixed(4)} to {gap.residual.toFixed(4)}.
              That attributes {(100 * gap.scale / gap.gap).toFixed(1)}% of the gap to scale.
              Those constants require future outcomes.</p>
          </div>
        </div>
      </div>
      <p className="is-note">See the <a href="https://github.com/dongos-ai/volatilitylab/tree/main/research/calibration">follow-up design and evidence</a> for the formula, shorter windows and all industry scores.
        <code>python scripts/run_industry.py calibrate --download --jobs 4 --check</code></p>
    </section>
  );
}
