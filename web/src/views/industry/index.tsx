import { useEffect } from "react";
import { useRoute } from "../../lib/useRoute";
import { Calibration } from "./Calibration";
import { saveScores } from "./export";
import { IndustryMatrix, Ranking } from "./Breakdown";
import { Estimate, Robustness, SimulationEvidence } from "./Evidence";
import { PathChart } from "./PathChart";
import { choose, csvResults, labels, panels, protocolDigest, selection, signed, type Choice, type Comparator } from "./study";
import "./study.css";

function Switch<T extends string | number>({ title, options, value, change }: {
  title: string;
  options: readonly (readonly [T, string])[];
  value: T;
  change: (next: T) => void;
}) {
  return (
    <div className="is-switch">
      <span>{title}</span>
      <div role="group" aria-label={title}>
        {options.map(([key, label]) => <button key={key} type="button" aria-pressed={key === value} onClick={() => change(key)}>{label}</button>)}
      </div>
    </div>
  );
}

function PrimaryTable({ update, choice }: { update: (choice: Choice) => void; choice: Choice }) {
  return (
    <section className="is-section" aria-labelledby="is-planned">
      <h2 id="is-planned">The four planned tests</h2>
      <p>Value-weighted portfolios form the primary sample. A positive difference means the peer model reduced QLIKE. <span className="is-screen-only">Select a comparison to load it above.</span></p>
      <div className="is-scroll" role="region" tabIndex={0} aria-label="Four primary comparisons">
        <table className="is-table">
          <caption className="visually-hidden">Primary comparisons on the value-weighted portfolios</caption>
          <thead><tr><th scope="col">Compare peers against</th><th scope="col">Change in loss</th><th scope="col">Difference</th><th scope="col">Raw p</th><th scope="col">Holm p</th></tr></thead>
          <tbody>
            {panels.filter((p) => p.weighting === "value").flatMap((p) => (["own", "gjr"] as Comparator[]).map((vs) => {
              const c = p.contrasts[vs];
              const active = choice.w === "value" && p.horizon === choice.h && choice.vs === vs;
              return (
                <tr key={vs + p.horizon} className={active ? "is-highlight" : ""}>
                  <th scope="row"><button type="button" className="is-jump is-primary-jump" onClick={() => {
                    update({ w: "value", h: p.horizon === 5 ? 5 : 20, vs });
                    document.getElementById("is-filters")?.focus();
                  }}>{labels[vs]} · {p.horizon} days <span className="is-screen-only" aria-hidden="true">↗</span></button></th>
                  <td>{Math.abs(c.pct).toFixed(2)}% {c.pct > 0 ? "lower" : "higher"}</td>
                  <td>{signed(c.delta, 5)}</td><td>{c.tests[0]!.p.toFixed(4)}</td><td>{c.adjusted_p!.toFixed(4)}</td>
                </tr>
              );
            }))}
          </tbody>
        </table>
      </div>
      <p className="is-note">The smallest raw p-value is 0.0385. Accounting for the four opportunities to find a difference raises it to 0.1540. No test cleared 0.05. Equal-weighted results are a sensitivity check on overlapping firms.</p>
    </section>
  );
}

export default function IndustryStudy({ standalone = false }: { standalone?: boolean }) {
  const [route, navigate] = useRoute();
  const choice = selection(route.params);
  const { h, w, vs } = choice;
  const panel = choose(choice);
  const update = (next: Choice) => navigate("industry", next, { replace: !standalone });
  useEffect(() => { window.scrollTo(0, 0); }, []);
  return (
    <div className="is-page">
      <a className="is-skip" href="#main" onClick={(event) => {
        event.preventDefault();
        document.getElementById("main")?.focus();
      }}>Skip to results</a>
      <header className="is-mast">
        <div className="is-wrap is-head">
          <span className="is-brand">
            <svg width="33" height="28" viewBox="0 0 33 28" fill="none" aria-hidden="true">
              <path d="M1 15H7L10 11L14 19L18 3L22 24L26 12L29 15H32" stroke="currentColor" strokeWidth="2.6" strokeLinejoin="round" />
            </svg>
            <b>Volatility<span>Lab</span></b><span className="is-brand-note">Industry study</span>
          </span>
          <div className="is-actions">
            {!standalone && <a href="#/overview">Dashboard</a>}
            <button type="button" onClick={() => window.print()}>Print</button>
            <button type="button" className="is-export" onClick={() => saveScores(csvResults(), "volatilitylab-industry-scores.csv")}>
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                <path d="M8 1v9m-4-4 4 4 4-4M2 10v4h12v-4"/>
              </svg>Export CSV
            </button>
          </div>
        </div>
      </header>
      <main id="main" className="is-wrap" tabIndex={-1}>
        <div className="is-intro">
          <div className="is-label">US equities <span>·</span> 2005–2024 <span>·</span> 10 industries</div>
          <h1>Do other industries help forecast volatility?</h1>
          <p>Adding returns from the other nine industries gave no clear forecast gain at five or twenty trading days. GJR-GARCH had the lowest mean variance loss (QLIKE) in all four samples.</p>
        </div>
        <div className="is-lab">
          <div id="is-filters" tabIndex={-1} className="is-filters">
            <Switch title="Horizon" options={[[5, "5 days"], [20, "20 days"]]} value={h} change={(next) => update({ ...choice, h: next })} />
            <Switch title="Compare peers against" options={[["own", "Own history"], ["gjr", "GJR-GARCH"]]} value={vs} change={(next) => update({ ...choice, vs: next })} />
            <Switch title="Portfolio weights" options={[["value", "Value"], ["equal", "Equal"]]} value={w} change={(next) => update({ ...choice, w: next })} />
          </div>
          <div className="is-focus">
            <Estimate panel={panel} vs={vs} />
            <PathChart panel={panel} vs={vs} />
          </div>
          <div className="is-context">
            <span>{panel.start} to {panel.end}</span>
            <span>{panel.observations.toLocaleString("en-US")} forecasts per model</span>
            <span>Outcomes through {panel.last_label}</span>
          </div>
        </div>
        <p className="is-rule"><b>Reading the chart.</b> QLIKE measures error in forecast variance and penalises underestimation heavily. Each day we subtract the peer model’s loss from the comparison model’s loss and average across industries. A rising line means peers helped over that period.</p>
        <aside className="is-rule is-interpret">
          <b>Why the scoring rule matters.</b> HAR ridge had the smallest absolute volatility error in all four samples.
          In this sample, realised variance averaged <strong>{panel.metrics.har_ridge.variance_ratio.toFixed(2)} times</strong> its prediction.
          Large underestimates can outweigh many small errors under QLIKE.{" "}
          <button type="button" className="is-screen-only is-download" onClick={() => {
            document.getElementById("is-calibration")?.focus();
          }}>See the follow-up test ↓</button>
        </aside>
        <p className="is-rule">
          <b>How much does one shock matter?</b> For value-weighted portfolios at 20 days,
          the peer model’s worst 63-session stretch against GJR-GARCH accounted for 48% of its net loss gap.
          Those forecasts ran from 11 February to 11 May 2020. The window was identified after scoring.
        </p>
        <IndustryMatrix panel={panel} vs={vs} />
        <Ranking panel={panel} vs={vs} />
        <PrimaryTable update={update} choice={choice} />
        <Robustness panel={panel} vs={vs} />
        <Calibration />
        <SimulationEvidence />
        <section className="is-section is-method" aria-labelledby="is-method">
          <h2 id="is-method">Reproduce the experiment</h2>
          <div className="is-robust">
            <div>
              <h3>Design</h3>
              <p>Every 21 sessions, each industry model uses the last 2,520 outcomes available at that close. The target is the annualised mean squared log return over the next 5 or 20 sessions. The GJR-GARCH benchmark instead fits the last 2,520 returns and updates daily.</p>
              <p>The peer basket averages the other nine simple returns before taking logs. Both regressions use volatility at several time scales, the share of variance from losses and the latest signed shock. The peer model adds the same inputs from the basket.</p>
            </div>
            <div>
              <h3>Data and limits</h3>
              <p>The <a href="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html">Kenneth R. French Data Library</a> supplies the December 2024 archive of <a href="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_ind_port.html">ten US industry portfolios</a>. Training history begins in 1990.</p>
              <p>These are reconstructed portfolios. Same-day availability is unverified. Shared firms, overlapping outcomes and changing markets limit inference. Forecast scores do not measure trading returns.</p>
            </div>
          </div>
          <p>From the <a href="https://github.com/dongos-ai/volatilitylab">project</a> root, replay the saved losses offline or rebuild from the checksum-verified archive.</p>
          <pre tabIndex={0}><code>{"python scripts/run_industry.py verify\npython scripts/run_industry.py run --download --jobs 4 --check"}</code></pre>
          <p className="is-note">Canonical protocol SHA-256 <code>{protocolDigest}</code></p>
        </section>
      </main>
      <footer className="is-wrap is-footer">VolatilityLab · Historical research and education only. No investment advice or trade recommendations.</footer>
    </div>
  );
}
