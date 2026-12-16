import evidence from "../../../../research/intraday/venue/summary.json" with { type: "json" };
import { saveScores } from "../industry/export";
import { Choose, Download, Toggle, type Selection } from "./Controls";
import { Table } from "./Table";
import { blocks, clocks, count, exchanges, format, keys, signed, sources, ties } from "./study";

const names = keys(exchanges);
const channels = { fit: "Training and fit", features: "Forecast inputs", target: "Scoring prices" };
type Market = keyof typeof exchanges;
const key = (fit: Market, x: Market, y: Market) => `${fit}${x}${y}` as const;

export function Venue({ c, set }: Selection) {
  const { grid, tie, trained, prices, observed, block } = c;
  const sample = evidence.grids[grid];
  const test = sample[tie];
  const spacing = <Toggle label="Price spacing" values={clocks} selected={grid} change={grid => set({grid})} title={k => k + " min"} />;
  if (!test.periods || !test.fits || !test.event_shares) return <>
    <div className="vl-tools">{spacing}</div>
    <section className="vl-slab" aria-live="polite">
      <div className="vl-between"><h2>One-minute comparison unresolved</h2><a href={sources+"venue-plan.md"}>Coverage rule ↗</a></div>
      <p>The longest complete Bybit stretch was <b>{test.Y.longest_run} hours</b>. HAR needs 168 consecutive hours just to compute its inputs. There are no common training rows.</p>
      <Table title="Uninterrupted history on the one-minute clock">
        <thead><tr><th>Venue</th><th>Empty minutes</th><th>Longest run</th></tr></thead>
        <tbody>{names.map(k => {
          const info = k === "B" ? sample.B : test.Y;
          return <tr key={k}><th>{exchanges[k]}</th><td>{count(info.buckets - info.observed)}</td><td>{count(info.longest_run)} h</td></tr>;
        })}</tbody>
      </Table>
      <p>A price needs an actual trade in the preceding interval. Carrying earlier prices forward could hide a gap. The original provider-bar test retained explicitly reported zero-trade closes.</p>
      <button type="button" className="vl-action" onClick={() => set({ grid:"5" })}>View the five-minute comparison →</button>
    </section>
  </>;
  const { fits, event_shares:shares } = test;
  const section = test.periods[block];
  const { losses, trailing, change } = section;
  const maximum = Math.max(...Object.values(losses));
  const cost = losses[key(trained,prices,observed)];
  const own = losses[key(observed,observed,observed)];
  const mixed = observed !== trained || observed !== prices;
  function download() {
    const csv = ["grid_minutes,bybit_tie,period,cutoffs,training,inputs,outcomes,har_qlike,local_trailing_qlike"];
    for (const f of names) for (const x of names) for (const y of names) {
      csv.push([grid,tie,block,section.n,exchanges[f],exchanges[x],exchanges[y],losses[key(f,x,y)],trailing[y]].join(","));
    }
    saveScores(csv.join("\n") + "\n", `volatilitylab-avax-${grid}m-${tie}-${block}.csv`);
  }
  return <>
    <div className="vl-tools">
      {spacing}
      <Toggle label="Forecast cutoffs" values={keys(blocks)} selected={block} change={block => set({ block })} title={k => blocks[k]} />
      <Choose label="Final timestamp tie on Bybit" values={keys(ties)} selected={tie} change={tie => set({ tie })} title={k => ties[k]} />
      <Download action={download} />
    </div>
    <div className="vl-feature">
      <section className="vl-drawing">
        <div className="vl-between">
          <h2>Mean loss by data source</h2>
          <Toggle label="Scoring prices" values={names} selected={observed} change={observed => set({observed})} title={k => exchanges[k]} />
        </div>
        <p>Pick a cell to switch training data and forecast inputs. Lower loss is better.</p>
        <table className="vl-matrix" aria-label="HAR loss by training and predictor venue">
          <thead><tr><th scope="col">Trained on</th>{names.map(k => <th scope="col" key={k}>{exchanges[k]} inputs</th>)}</tr></thead>
          <tbody>{names.map(f => <tr key={f}><th scope="row">{exchanges[f]}</th>
            {names.map(x => {
              const loss = losses[key(f,x,observed)];
              const selected = trained === f && prices === x;
              return <td key={x}>
                <button type="button" aria-pressed={selected} onClick={() => set({trained:f, prices:x})}
                  aria-label={exchanges[f] + " fit, " + exchanges[x] + " inputs, " + format(loss, 3) + " QLIKE"}>
                  {format(loss,3)}
                  <span aria-hidden="true"><i style={{ width: 100 * loss / maximum + "%" }} /></span>
                </button>
              </td>;
            })}
          </tr>)}</tbody>
        </table>
        <p className="vl-note">Bars use the largest of the eight losses for this clock and period as their scale. Switch the scoring prices to see the other four results.</p>
      </section>
      <section className="vl-readout" aria-live="polite" aria-atomic="true">
        <div className="vl-kicker">{mixed ? "Mixed sources" : exchanges[observed] + " only"}</div>
        <div className="vl-big vl-absolute">{format(cost, 3)}</div>
        <p>Mean QLIKE over {section.n} six-hour forecasts</p>
        <div className="vl-stat"><span>Trained on</span><b>{exchanges[trained]}</b></div>
        <div className="vl-stat"><span>Inputs from</span><b>{exchanges[prices]}</b></div>
        <div className="vl-stat"><span>Scored on</span><b>{exchanges[observed]}</b></div>
        <p className="vl-callout">{mixed ? "Compared with " + exchanges[observed] + " alone, the change in loss is " + signed(cost - own,4) + "." :
          "The trailing 24-hour average on " + exchanges[observed] + " scored " + format(trailing[observed],4) + "."}</p>
      </section>
    </div>
    <p className="vl-note vl-caption">AVAX / USDT spot. The fit at 00:00 UTC on 12 October 2025 used {count(test.n)} matched rows. The shock remained in the weekly input for the first 142 cutoffs and was absent for the final 26. The default five-minute grid was fixed before inspecting Bybit’s history.</p>
    <div className="vl-pair">
      <section className="vl-slab">
        <div className="vl-between"><h2>What accounts for the difference?</h2><a href={sources+"venue.md"}>Full calculation ↗</a></div>
        <p>Start on Binance and switch all three sources to Bybit. Average each change over all six possible orders. Negative values mean lower loss.</p>
        <Table title="Attribution of the change in mean QLIKE">
          <thead><tr><th>Source</th><th>Mean</th><th>Range over orders</th></tr></thead>
          <tbody>{keys(channels).map(k => <tr key={k}><th>{channels[k]}</th><td>{signed(change[k].mean,4)}</td>
            <td>{signed(change[k].min,4)} to {signed(change[k].max,4)}</td></tr>)}
            <tr><th>Total change</th><td>{signed(losses.YYY - losses.BBB,4)}</td><td>—</td></tr>
          </tbody>
        </Table>
        <p className="vl-note">The range shows how much the order of changes matters. It carries no probability level. The table always compares the two same-exchange results.</p>
      </section>
      <section className="vl-slab">
        <h2>One shock, two measurements</h2>
        <p>Six training labels include the hour starting at 21:00 UTC on 10 October. Their share of training variance changes with price spacing.</p>
        <Table title="Shock hour and weekly refit">
          <thead><tr><th>Venue</th><th>Variation¹</th><th>Label share</th><th>Weekly slope</th></tr></thead>
          <tbody>{names.map(k => <tr key={k}><th>{exchanges[k]}</th><td>{format((k === "B" ? sample.B : test.Y).event_rv, 5)}</td>
            <td>{format(shares[k] * 100)}%</td><td>{signed(fits[k].slope_168,4)}</td></tr>)}</tbody>
        </Table>
        <p className="vl-note">¹ Sum of squared log changes, before annualisation. Taking the first instead of the last print at the final timestamp changes {count(sample.changed)} of {count(test.Y.buckets)} Bybit prices.</p>
        <p>Both exchanges experienced the same event. This price-only test cannot validate the original trade direction measure or establish which venue moved first.</p>
      </section>
    </div>
  </>;
}
