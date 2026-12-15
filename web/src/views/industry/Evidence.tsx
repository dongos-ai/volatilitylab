import { useId } from "react";
import { controls, labels, signed, type Comparator, type Panel } from "./study";

type Props = { panel: Panel; vs: Comparator };

export function Estimate({ panel, vs }: Props) {
  const c = panel.contrasts[vs];
  const test = c.tests[0]!;
  const bound = Math.max(Math.abs(test.lo), Math.abs(test.hi), Math.abs(c.delta)) * 1.15;
  const position = (n: number) => 50 + 50 * n / bound;
  const adjusted = c.adjusted_p;
  const n = panel.industry.filter((industry) => industry.qlike.peers < industry.qlike[vs]).length;
  return (
    <div className="is-estimate" aria-live="polite" aria-atomic="true">
      <div>
        <div className="is-label">Peer model vs {labels[vs]}</div>
        <div className="is-effect">
          <span className={c.pct >= 0 ? "is-positive" : "is-negative"}>{Math.abs(c.pct).toFixed(2)}%</span>
          <strong>{c.pct >= 0 ? "lower" : "higher"} loss</strong>
        </div>
        <p>{adjusted === null ? "Sensitivity check only. These portfolios share many of the same firms."
          : adjusted < 0.05 ? "The difference clears the adjusted 5% threshold."
          : "The difference is inconclusive after correcting for four tests."}</p>
      </div>
      <div className="is-interval">
        <div>Mean QLIKE difference <b>{signed(c.delta, 5)}</b></div>
        <div className="is-interval-rule" aria-hidden="true">
          <i className="is-interval-line" style={{ left: position(test.lo) + "%", width: position(test.hi) - position(test.lo) + "%" }} />
          <i className="is-interval-dot" style={{ left: position(c.delta) + "%" }} />
        </div>
        <div className="is-interval-values">
          <span>{signed(test.lo, 5)}</span><span>95% interval</span><span>{signed(test.hi, 5)}</span>
        </div>
      </div>
      <dl className="is-numbers">
        <div><dt>{adjusted === null ? "Raw p" : "Holm p"}</dt><dd>{(adjusted ?? test.p).toFixed(4)}</dd></div>
        <div><dt>Industries won</dt><dd>{n} / {panel.industry.length}</dd></div>
        <div><dt>Dates</dt><dd>{panel.dates.toLocaleString("en-US")}</dd></div>
      </dl>
    </div>
  );
}

export function Robustness({ panel, vs }: Props) {
  const id = useId();
  const c = panel.contrasts[vs];
  const omission = panel.yearly.map((r) => r.omit[vs]);
  const positive = c.offsets.filter((d) => d > 0).length;
  const annual = panel.yearly.filter((r) => r.qlike.peers < r.qlike[vs]).length;
  const direction = omission.every((d) => d > 0) ? "positive" : omission.every((d) => d < 0) ? "negative" : "mixed";
  return (
    <section className="is-section" aria-labelledby={id}>
      <h2 id={id}>How sensitive is the result?</h2>
      <p>Five- and twenty-day outcomes overlap. Industries move together. We keep all ten industries together and resample blocks of consecutive dates.</p>
      <div className="is-robust">
        <div>
          <h3>Block length</h3>
          <div className="is-scroll" role="region" aria-label="Block length sensitivity" tabIndex={0}>
            <table className="is-table">
              <caption className="visually-hidden">Basic bootstrap intervals for the mean QLIKE difference</caption>
              <thead><tr><th scope="col">Sessions</th><th scope="col">95% interval</th><th scope="col">Raw p</th></tr></thead>
              <tbody>{c.tests.map((test, i) => (
                <tr key={test.block} className={i === 0 ? "is-highlight" : ""}>
                  <th scope="row">{test.block} {i === 0 && <small>planned</small>}</th>
                  <td>{signed(test.lo, 5)} to {signed(test.hi, 5)}</td>
                  <td>{test.p.toFixed(4)}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
          <p className="is-note">The 9,999 circular resamples produce pointwise basic intervals and two-sided absolute-tail tests. With skewed errors these need not agree at 5%.</p>
        </div>
        <div className="is-stress">
          <h3>Timing and concentration</h3>
          <p>Peers won <strong>{positive} of {panel.horizon} start offsets</strong> when scoring every {panel.horizon} sessions. The offsets share returns with one another.</p>
          <p>Peers beat {labels[vs]} in <strong>{annual} of {panel.yearly.length} years</strong>. Omitting one year at a time gave {direction} differences, from {signed(Math.min(...omission), 5)} to {signed(Math.max(...omission), 5)}.</p>
          <p>The worst 63 sessions for peers ran from <strong>{c.worst_block.start} to {c.worst_block.end}</strong>. The cumulative gap was {signed(c.worst_block.sum, 2)}.</p>
          <p className="is-note">The omission check removes forecasts issued in that year or whose outcomes end in that year. It keeps later fits unchanged. The worst block was identified after scoring.</p>
        </div>
      </div>
      <details className="is-details">
        <summary>All {panel.horizon} non-overlapping start offsets</summary>
        <ol className="is-offsets" start={0}>
          {c.offsets.map((d, i) => <li key={i}><span className={d > 0 ? "is-positive" : "is-negative"}>{signed(d, 5)}</span></li>)}
        </ol>
      </details>
    </section>
  );
}

export function SimulationEvidence() {
  const id = useId();
  const oracle = controls.oracle_expected_gain;
  return (
    <section className="is-section" aria-labelledby={id}>
      <div className="is-label is-sim">{controls.data}</div>
      <h2 id={id}>Can the test detect a signal we put there?</h2>
      <p>Each pair uses identical target returns. In one run, peers reflect the shock driving tomorrow’s variance. In the other, they reflect an independent shock. We repeated the experiment with {controls.replications} seeds.</p>
      <div role="region" className="is-scroll" aria-label="Matched simulation results" tabIndex={0}>
        <table className="is-table">
          <caption className="visually-hidden">Simulated peer-model gains over the own-history model</caption>
          <thead><tr><th scope="col">Peer input</th><th scope="col">Horizon</th><th scope="col">Mean difference</th><th scope="col">Peers won</th></tr></thead>
          <tbody>{controls.results.map((r) => (
            <tr key={r.scenario + r.horizon}>
              <th scope="row">{r.scenario === "signal" ? "Informative" : "Independent"}</th>
              <td>{r.horizon} days</td>
              <td className={r.mean > 0 ? "is-positive" : "is-negative"}>{signed(r.mean, 5)}</td>
              <td>{r.positive} / {controls.replications}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p className="is-note">
        With the true volatility state known, observing the exact shock is worth {oracle["5"].toFixed(4)} expected QLIKE units at five days and {oracle["20"].toFixed(4)} at twenty.
        The fitted model uses noisy proxies and loses on average at twenty days even with informative peers. A weak result cannot rule out shared information.
      </p>
    </section>
  );
}
