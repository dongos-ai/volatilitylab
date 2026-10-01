/**
 * The opening element of the regimes view: the 3D "state space" hero and its flat twin (the 2D
 * scatter chart, the number of sessions per state and the last session's exact coordinates).
 */
import { useId } from "react";
import { useScene } from "../../api/hooks";
import type { Fact, Provenance, RegimeSpaceScene, RegimesView } from "../../api/types";
import { Chart, ErrorPanel, FactList, ProvenanceMark, SceneHeroSlot, Skeleton } from "../../components";
import { fmtDate, fmtInt, formatValue } from "../../lib/format";
import { useMediaQuery } from "../../lib/useMediaQuery";
import { RegimeGlyph } from "./RegimeGlyph";
import { fmtProbability } from "./regimeFormat";

export interface StateSpaceProps {
  id: string;
  runId: string;
  view: RegimesView;
  isSynthetic: boolean;
}

function axisText(scene: RegimeSpaceScene | undefined): string {
  const labels = (scene?.axes ?? []).map((a) => a.label.charAt(0).toLowerCase() + a.label.slice(1));
  if (labels.length === 3) return `${labels[0]} (left to right), ${labels[1]} (bottom to top) and ${labels[2]} (back to front)`;
  return "20-day volatility (annualised), 60-day momentum and distance below the 1-year high (drawdown)";
}

/**
 * Sessions per state, with each state's marker (a small table built here because its row labels
 * carry the marker glyph). Same structure as the shared MetricTable: caption above the scroll
 * region, the table labelled by it.
 */
function StateCounts({ scene, synthetic }: { scene: RegimeSpaceScene; synthetic: boolean }) {
  const captionId = `${useId().replace(/[^a-zA-Z0-9_-]/g, "")}-counts`;
  return (
    <div className="mtable rg-counts">
      <div id={captionId} className="mtable__cap">
        <span>Trading days in each state (classified out-of-sample)</span>
        <ProvenanceMark kind={scene.provenance} synthetic={synthetic} className="mtable__prov" />
      </div>
      <div className="mtable__scroll">
        <table aria-labelledby={captionId}>
          <thead>
            <tr>
              <th scope="col">State</th>
              <th scope="col" className="num">
                Trading days
              </th>
            </tr>
          </thead>
          <tbody>
            {scene.states.map((s) => {
              const isCurrent = s.state_id === scene.current.state_id;
              return (
                <tr key={s.state_id} className={isCurrent ? "is-highlighted" : undefined}>
                  <th scope="row">
                    <span className="rg-state-cell">
                      <RegimeGlyph colorIndex={s.color_index} glyph={s.glyph} />
                      <span>{s.display}</span>
                      {isCurrent ? <span className="rg-probs__tag">Current state</span> : null}
                    </span>
                  </th>
                  <td className="num">{fmtInt(s.n)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function currentFacts(scene: RegimeSpaceScene): Fact[] {
  const cur = scene.current;
  const state = scene.states.find((s) => s.state_id === cur.state_id);
  const facts: Fact[] = [
    { label: "Session", value: fmtDate(cur.date) },
    { label: "State", value: state?.display ?? `S${cur.state_id}` },
    {
      label: "Membership probability",
      value: fmtProbability(cur.probability),
      sub: "Within the fitted mixture; not a probability of profit or direction",
      provenance: "model_probability",
    },
  ];
  for (const axis of scene.axes) {
    const value = cur[axis.key as "x" | "y" | "z"];
    // Momentum (y) is a return: show its sign explicitly.
    facts.push({ label: axis.label, value: formatValue(value, axis.kind, { signed: axis.key === "y" }).text });
  }
  return facts;
}

function FlatTwin({ runId, view, scene, sceneError, onRetry, synthetic }: {
  runId: string;
  view: RegimesView;
  scene: RegimeSpaceScene | undefined;
  sceneError: unknown;
  onRetry: () => void;
  synthetic: boolean;
}) {
  return (
    <div className="rg-flat">
      {/* The flat-view heading above titles this chart; the figure's own lines (sampling) stay as its caption. */}
      <Chart runId={runId} chart={view.charts.regime_scatter} showHeader={false} synthetic={synthetic} className="rg-flat__chart" />
      <div className="rg-flat__aside">
        {sceneError ? (
          <ErrorPanel error={sceneError} title="The session counts could not be loaded" onRetry={onRetry} />
        ) : !scene ? (
          <Skeleton lines={6} height={18} label="Loading the session counts" />
        ) : (
          <>
            <StateCounts scene={scene} synthetic={synthetic} />
            <div>
              <h4 className="vw-subhead vw-subhead--sm">Last session in this space</h4>
              <FactList facts={currentFacts(scene)} layout="rows" label="Coordinates of the last session" synthetic={synthetic} />
            </div>
          </>
        )}
      </div>
    </div>
  );
}

export function StateSpace({ id, runId, view, isSynthetic }: StateSpaceProps) {
  const sceneRes = useScene(runId, "regime_space");
  const scene = sceneRes.data;
  const phone = useMediaQuery("(max-width: 767px)");
  const provenance: Provenance = scene?.provenance ?? (isSynthetic ? "simulated" : "out_of_sample");
  const caption = (
    <>
      Each point is one trading day, classified by a model fitted on earlier data only (out-of-sample), placed by{" "}
      {axisText(scene)}, each on a linear scale. Colour and marker shape show its state; the ringed point is the last session.{scene?.sampling_note ? ` ${scene.sampling_note}` : ""} In
      the 3D view, drag or use the buttons to turn the scene; the flat view below has the exact numbers.
    </>
  );
  return (
    <div id={id} className="vw-anchor">
      <SceneHeroSlot
        scene="regime_space"
        runId={runId}
        title="Regime map (state space)"
        provenance={provenance}
        synthetic={isSynthetic}
        caption={caption}
        flatTitle="The same trading days as a flat view, with exact numbers"
        height={phone ? 320 : 440}
        flat={
          <FlatTwin
            runId={runId}
            view={view}
            scene={scene}
            sceneError={sceneRes.status === "error" ? sceneRes.error : null}
            onRetry={sceneRes.reload}
            synthetic={isSynthetic}
          />
        }
      />
    </div>
  );
}
