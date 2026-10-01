/**
 * The opening element of the overview: the 3D volatility landscape (the page's one luminous
 * element) framed next to a readout of the exact numbers it draws after its last session. Every
 * value of the surface is also in the "Volatility landscape in numbers" section further down.
 *
 * A basic analysis has no model: the scene's forecast fields are null, so the readout and the
 * captions say that only observed volatility is drawn (never "forecast").
 */
import type { ReactNode } from "react";
import type { Resource } from "../../api/hooks";
import type { Fact, Provenance, VolatilityLandscapeScene } from "../../api/types";
import { Callout, ErrorPanel, FactList, Icon, ProvenanceMark, SceneHeroSlot, Section, Skeleton, useViewMode } from "../../components";
import { fmtDate, fmtFractionPct, fmtInt, fmtVol } from "../../lib/format";
import { DESKTOP_QUERY, useMediaQuery } from "../../lib/useMediaQuery";
import { fmtVolYear } from "./glance/glanceModel";
import { LANDSCAPE_RETURN_KEY, hasLandscapeForecast, lastSampledDate, notAvailableMessage, windowList } from "./landscape";

export interface LandscapeHeroProps {
  runId: string;
  scene: Resource<VolatilityLandscapeScene>;
  /** Observed history provenance ("simulated" on synthetic runs). */
  observed: Provenance;
  /** The run uses synthetic demo data (marks say "simulated data"). */
  synthetic: boolean;
  /** Jump to the full flat view (heatmap + table) further down the page. */
  onShowAllValues: () => void;
  /** The run's ticker (Simple mode's caption names it). */
  ticker?: string;
  /** The run has no model (basic analysis): the captions say so before the scene has loaded. */
  noModel?: boolean;
}

const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

function Readout({ scene, observed, synthetic, onShowAllValues }: { scene: VolatilityLandscapeScene; observed: Provenance; synthetic: boolean; onShowAllValues: () => void }) {
  // Simple mode uses the glance's words and units ("trading days", "% a year"); Detailed keeps the technical labels.
  const { simple } = useViewMode();
  const lastDate = lastSampledDate(scene);
  const latest = scene.latest;
  const vol = simple ? fmtVolYear : fmtVol;
  const trailing: Fact[] = scene.windows.map((w) => ({
    label: simple ? `Last ${w} trading days` : `${w} sessions`,
    value: vol(latest.trailing[String(w)] ?? null),
  }));
  const coverage = fmtFractionPct(latest.coverage, 0);
  const forecast: Fact[] = [
    { label: simple ? "Forecast" : "Point forecast", value: vol(latest.point) },
    { label: simple ? `${coverage} range` : `${coverage} interval`, value: `${fmtVol(latest.lower)} to ${vol(latest.upper)}` },
  ];
  const sameDay = lastDate !== null && fmtDate(lastDate) === fmtDate(latest.date);
  const horizonText = simple ? `${fmtInt(latest.horizon)} trading days` : `${fmtInt(latest.horizon)} sessions`;
  // A basic analysis has no model: the scene's forecast fields are null and nothing is drawn after the last session.
  const withForecast = hasLandscapeForecast(scene);
  return (
    <div className="ov-readout">
      <p className="ov-readout__meta">
        {simple ? `Close of ${fmtDate(lastDate)}. Volatility in % a year.` : `Close of ${fmtDate(lastDate)}. Annualised, 252-session convention.`}
      </p>
      <div className="ov-readout__group">
        <h4 className="ov-readout__head">
          <span>{simple ? "How much it moved (realised volatility)" : "Trailing realised volatility"}</span>
          <ProvenanceMark kind={observed} synthetic={synthetic} />
        </h4>
        <FactList facts={trailing} layout="grid" minColumn={100} label="Latest trailing realised volatility by window" className="ov-readout__facts" />
      </div>
      {withForecast ? (
        <>
          <div className="ov-readout__group">
            <h4 className="ov-readout__head">
              <span>
                Forecast, next {horizonText}
                {sameDay ? "" : `, made at the close of ${fmtDate(latest.date)}`}
              </span>
              <ProvenanceMark kind="forecast" synthetic={synthetic} />
            </h4>
            <FactList facts={forecast} layout="grid" minColumn={100} label="Latest volatility forecast and interval" className="ov-readout__facts" />
          </div>
          <p className="ov-readout__units">
            {simple
              ? "This latest forecast was not part of the accuracy test or the backtest."
              : "The forecast comes from a separate fit at the last close and is never part of the historical out-of-sample evaluation or the backtest."}
          </p>
        </>
      ) : (
        <p className="ov-readout__units">
          No model forecast: this analysis has no tested model, so nothing is drawn after the last session. The simple estimates are in
          “At a glance” above.
        </p>
      )}
      <button type="button" className="link-button ov-readout__more" data-evidence-key={LANDSCAPE_RETURN_KEY} onClick={onShowAllValues}>
        <Icon name="table" />
        <span>See every sampled value{simple ? " (Detailed view)" : ""}</span>
      </button>
    </div>
  );
}

/** Simple mode's caption: what the picture shows in one or two plain sentences. */
function simpleCaption(data: VolatilityLandscapeScene | undefined, ticker: string | undefined, synthetic: boolean, noModel: boolean): ReactNode {
  // A synthetic run's ticker is only a label: say so rather than naming the real security.
  const whose = synthetic ? "The simulated prices’ volatility" : ticker ? `${ticker}’s volatility` : "Volatility";
  if (!data) {
    return noModel
      ? `${whose} over its short history, without a model forecast. Drag or use the buttons to turn it.`
      : `${whose} over the last two years, with the latest forecast after the last session. Drag or use the buttons to turn it.`;
  }
  const latest = data.latest;
  const slab = isNum(latest.lower) && isNum(latest.upper);
  const n = data.windows.length;
  return (
    <>
      {whose} from {fmtDate(data.dates[0])} to {fmtDate(lastSampledDate(data))} (left to right) for {fmtInt(n)} look-back{" "}
      {n === 1 ? "window" : "windows"} (back to front); taller means more volatile, and the colour shows the same.{" "}
      {slab
        ? `The teal slab is the latest ${fmtInt(latest.horizon)}-trading-day forecast range. `
        : hasLandscapeForecast(data)
          ? ""
          : "There is no model forecast here, only observed volatility. "}
      Drag or use the buttons to turn it.
    </>
  );
}

/** What the stage shows and how to read it (the scene's own caption is replaced by this one). */
function caption(data: VolatilityLandscapeScene | undefined, noModel: boolean): ReactNode {
  const hint = "In the 3D view, drag or use the buttons to turn the scene. Exact values: the readout here and the table further down.";
  if (!data) {
    return noModel
      ? `Trailing realised volatility over the available history; this analysis has no model forecast. ${hint}`
      : `Trailing realised volatility over the last two years, with the latest forecast after the last session. ${hint}`;
  }
  const first = data.windows[0];
  const last = data.windows[data.windows.length - 1];
  const latest = data.latest;
  const slab = isNum(latest.lower) && isNum(latest.upper);
  return (
    <>
      Trailing realised volatility (annualised) for the {windowList(data.windows)} windows at {fmtInt(data.dates.length)} sampled sessions,{" "}
      {fmtDate(data.dates[0])} to {fmtDate(lastSampledDate(data))}. Time runs left to right
      {first !== undefined && last !== undefined ? `; depth is the trailing window, ${first} sessions at the back to ${last} at the front` : ""};
      height and colour both show the volatility.{" "}
      {slab
        ? `The teal slab after the last session is the ${fmtFractionPct(latest.coverage, 0)} interval of the latest ${fmtInt(latest.horizon)}-session forecast, with a bright bar at the point forecast.`
        : hasLandscapeForecast(data)
          ? "No forecast interval is available for this run."
          : "This analysis has no model forecast, so nothing is drawn after the last session."}{" "}
      {hint}
    </>
  );
}

export function LandscapeHero({ runId, scene, observed, synthetic, onShowAllValues, ticker, noModel = false }: LandscapeHeroProps) {
  const { simple } = useViewMode();
  const desktop = useMediaQuery(DESKTOP_QUERY);
  const wide = useMediaQuery("(min-width: 1200px)");
  const height = !desktop ? 260 : wide ? 400 : 340;
  const data = scene.data;

  // Too little history for a surface (a basic analysis): the server's plain reason, not an error.
  const missing = scene.status === "error" ? notAvailableMessage(scene.error) : null;
  if (missing) {
    return (
      <Section title="Volatility landscape" provenance={observed} synthetic={synthetic} className="ov-landscape-na">
        <Callout message={missing} />
      </Section>
    );
  }

  let flat: ReactNode;
  if (scene.status === "error") {
    flat = <ErrorPanel error={scene.error} title="The landscape values could not be loaded" onRetry={scene.reload} />;
  } else if (!data) {
    flat = <Skeleton lines={6} height={18} label="Loading the landscape values" />;
  } else {
    flat = <Readout scene={data} observed={observed} synthetic={synthetic} onShowAllValues={onShowAllValues} />;
  }

  return (
    <div className="ov-hero">
      <SceneHeroSlot
        scene="volatility_landscape"
        runId={runId}
        title="Volatility landscape"
        provenance={observed}
        synthetic={synthetic}
        caption={simple ? simpleCaption(data, ticker, synthetic, noModel) : caption(data, noModel)}
        flat={flat}
        flatTitle="Latest values in numbers"
        height={height}
      />
    </div>
  );
}
