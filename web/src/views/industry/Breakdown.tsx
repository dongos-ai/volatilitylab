import { useId, useRef, useState, type CSSProperties, type KeyboardEvent } from "react";
import { labels, matrix, signed, type Comparator, type Model, type Panel } from "./study";

type Props = { panel: Panel; vs: Comparator };
const tone = (delta: number) => delta < 0 ? "is-negative" : "is-positive";

export function IndustryMatrix({ panel, vs }: Props) {
  const id = useId();
  const grid = useRef<HTMLTableElement>(null);
  const rows = matrix(panel, vs);
  const years = rows[0]!.cells.map((c) => c.year);
  const [selected, setSelected] = useState({ row: 0, col: 0 });
  const active = rows[selected.row]!;
  const cell = active.cells[selected.col]!;
  const onKey = (e: KeyboardEvent<HTMLButtonElement>, row: number, col: number) => {
    if (e.key === "ArrowLeft") col--;
    else if (e.key === "ArrowRight") col++;
    else if (e.key === "ArrowDown") row++;
    else if (e.key === "ArrowUp") row--;
    else if (e.key === "Home") col = 0;
    else if (e.key === "End") col = years.length - 1;
    else return;
    e.preventDefault();
    if (col >= years.length || row >= rows.length || col < 0 || row < 0) return;
    grid.current?.querySelector<HTMLButtonElement>(`[data-pos="${row}-${col}"]`)?.focus();
  };
  const wins = rows.filter((row) => row.delta > 0).length;
  return (
    <section className="is-section" aria-labelledby={id}>
      <div className="is-section-top">
        <div>
          <h2 id={id}>Where did peers help?</h2>
          <p>Peers had lower average loss in <strong>{wins} of {rows.length} industries</strong> versus {labels[vs]}. Each cell covers one forecast year.</p>
        </div>
        <div className="is-key">
          <span className="is-negative">− Higher loss</span>
          <span className="is-positive">+ Lower loss</span>
        </div>
      </div>
      <div className="is-selection" aria-live="polite" aria-atomic="true">
        <strong>{active.name} · {cell.year}</strong>
        <span>Own + peers <b>{cell.peer.toFixed(4)}</b></span>
        <span>{labels[vs]} <b>{cell.base.toFixed(4)}</b></span>
        <span>Difference <b className={tone(cell.delta)}>{signed(cell.delta)}</b></span>
      </div>
      <div className="is-scroll is-matrix" role="region" aria-label="Industry-by-year loss differences" tabIndex={0}>
        <table ref={grid}>
          <caption className="visually-hidden">Annual QLIKE difference by industry. Use arrow keys to move between cells. The last column is the mean over all dates.</caption>
          <thead><tr><th scope="col">Industry</th>{years.map((year) => <th key={year} scope="col"><span aria-hidden="true">’{year % 100 < 10 ? "0" : ""}{year % 100}</span><span className="visually-hidden">{year}</span></th>)}<th scope="col">All</th></tr></thead>
          <tbody>
            {rows.map((r, row) => (
              <tr key={r.code}>
                <th scope="row">{r.name}</th>
                {r.cells.map(({ year, delta }, col) => {
                  const current = row === selected.row && col === selected.col;
                  // Skip middle shades on which neither text colour reaches 4.5:1.
                  const intensity = Math.min(1, Math.sqrt(Math.abs(delta) / 0.08));
                  const strong = intensity >= 0.65;
                  const opacity = (strong ? 33 : 12) + 58 * intensity;
                  const color = delta < 0 ? "var(--color-amber)" : "var(--color-teal)";
                  const name = `${r.name}, ${year}, QLIKE difference ${signed(delta, 5)}`;
                  return (
                    <td key={year}>
                      <button type="button" data-pos={`${row}-${col}`} tabIndex={current ? 0 : -1}
                        aria-label={name} aria-pressed={current}
                        style={{ "--cell-ink": color, "--cell-weight": opacity + "%",
                                 color: strong ? "var(--color-bg)" : "var(--color-text)" } as CSSProperties}
                        onKeyDown={(e) => onKey(e, row, col)}
                        onFocus={() => setSelected({ row, col })}
                        onClick={() => setSelected({ row, col })}>
                        {delta > 0 ? "+" : delta < 0 ? "−" : "·"}
                      </button>
                    </td>
                  );
                })}
                <td className={tone(r.delta)}>{signed(r.delta, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="is-note"><span className="is-screen-only">Select a cell or use the arrow keys to inspect its scores. </span>More saturated colours indicate larger absolute differences, up to 0.08. The last column weights each date equally.</p>
    </section>
  );
}

export function Ranking({ panel, vs }: Props) {
  const id = useId();
  const keys = (Object.keys(panel.metrics) as Model[]).sort((a, b) => panel.metrics[a].qlike - panel.metrics[b].qlike);
  const max = Math.max(...keys.map((k) => panel.metrics[k].qlike));
  return (
    <section aria-labelledby={id} className="is-section">
      <h2 id={id}>All nine forecasts</h2>
      <p>Each model used the same {panel.dates.toLocaleString("en-US")} dates. Lower QLIKE and mean absolute error (MAE) are better.</p>
      <div role="region" className="is-scroll" aria-label="Ranked model metrics" tabIndex={0}>
        <table className="is-table is-rank">
          <caption className="visually-hidden">Models ranked by mean variance QLIKE</caption>
          <thead><tr><th scope="col">Model</th><th scope="col">QLIKE</th><th scope="col">MAE (pp)</th><th scope="col">Variance ratio</th></tr></thead>
          <tbody>{keys.map((key, index) => {
            const m = panel.metrics[key];
            return (
              <tr key={key} className={key === "peers" || key === vs ? "is-highlight" : ""}>
                <th scope="row"><span className="is-rank-index">{index + 1}</span>{labels[key]}</th>
                <td>
                  <span className="is-meter" aria-hidden="true"><i style={{ width: m.qlike / max * 100 + "%" }} /></span>
                  {m.qlike.toFixed(4)}
                </td>
                <td>{m.mae_pp.toFixed(2)}</td>
                <td>{m.variance_ratio.toFixed(3)}</td>
              </tr>
            );
          })}</tbody>
        </table>
      </div>
      <p className="is-note">MAE uses annualised volatility in percentage points. The variance ratio divides average realised variance by average predicted variance. Values above 1 indicate forecasts that were too low in aggregate.</p>
    </section>
  );
}
