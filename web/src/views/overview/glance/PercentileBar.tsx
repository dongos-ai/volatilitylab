/**
 * Where the forecast and the latest trailing 20-day volatility sit within the stock's own history
 * of 20-day volatility (percentiles from GlanceOutlook). The bar is decoration for sighted readers
 * (aria-hidden); the same facts are in the text legend under it, so nothing depends on colour or
 * shape alone. Static: markers are placed once, never animated.
 */
import type { CSSProperties } from "react";
import { fmtDate } from "../../../lib/format";
import { COPY, LEVEL_BANDS, LEVEL_TICKS, barPosition, levelForPercentile, percentileWords } from "./glanceModel";

export interface PercentileBarProps {
  ticker: string;
  forecastPercentile: number | null;
  trailingPercentile: number | null;
  historyStart: string | null;
  /** Name of the main marker: "Forecast" (default), or "Simple estimate" in a basic analysis. */
  markerLabel?: string;
  /** Caption, with "the stock's" replaced by the ticker (default COPY.barCaption). */
  caption?: string;
}

function markerStyle(position: number): CSSProperties {
  return { left: `${position}%` };
}

function describe(p: number | null): string {
  const band = levelForPercentile(p);
  if (p === null || band === null) return "no history to compare with";
  return `higher than ${percentileWords(p)} of past readings (${band.label.toLowerCase()})`;
}

export function PercentileBar({
  ticker,
  forecastPercentile,
  trailingPercentile,
  historyStart,
  markerLabel = COPY.forecastMarker,
  caption = COPY.barCaption,
}: PercentileBarProps) {
  const forecast = barPosition(forecastPercentile);
  const trailing = barPosition(trailingPercentile);
  if (forecast === null && trailing === null) {
    return <p className="pbar__none">No history to compare with: the percentile bar is not available for this run.</p>;
  }
  const since = historyStart ? ` since ${fmtDate(historyStart)}` : "";
  return (
    <figure className="pbar">
      <figcaption className="pbar__caption">
        {caption.replace("the stock's", `${ticker}'s`)}
        {since}
      </figcaption>
      <div className="pbar__graphic" aria-hidden="true">
        <div className="pbar__track">
          {LEVEL_BANDS.map((band) => (
            <span key={band.level} className={`pbar__band pbar__band--${band.level}`} style={{ width: `${band.to - band.from}%` }} />
          ))}
          {trailing !== null ? <span className="pbar__mark pbar__mark--trailing" style={markerStyle(trailing)} /> : null}
          {forecast !== null ? <span className="pbar__mark pbar__mark--forecast" style={markerStyle(forecast)} /> : null}
        </div>
        <div className="pbar__ticks">
          {LEVEL_TICKS.filter((t) => t > 0 && t < 100).map((t) => (
            <span key={t} className="pbar__tick" style={markerStyle(t)}>
              {t}
            </span>
          ))}
        </div>
        <div className="pbar__ends">
          <span>Calmer</span>
          <span>More volatile</span>
        </div>
      </div>
      <ul className="pbar__legend" role="list">
        {forecast !== null ? (
          <li>
            <span className="pbar__key pbar__key--forecast" aria-hidden="true" />
            <span>
              <strong>{markerLabel}:</strong> {describe(forecastPercentile)}
            </span>
          </li>
        ) : null}
        {trailing !== null ? (
          <li>
            <span className="pbar__key pbar__key--trailing" aria-hidden="true" />
            <span>
              <strong>{COPY.trailingMarker}:</strong> {describe(trailingPercentile)}
            </span>
          </li>
        ) : null}
      </ul>
    </figure>
  );
}
