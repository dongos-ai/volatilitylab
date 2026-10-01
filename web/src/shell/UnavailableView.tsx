/**
 * What a direct link to a view the analysis has no content for shows (e.g. #/forecasts on a basic
 * analysis): the view's name, the plain reason, the tier callout (what is included, why, what
 * more history would allow) and ways on. Never an error: nothing failed.
 *
 * The reason: a basic analysis lacks every model view for one reason (no tested model), which
 * lib/tier.ts states with the requirement. A short-history analysis lacks a view only when that
 * part's own requirement is not met (the regime model's complete rows, the holdout size, the
 * number of out-of-sample forecasts), so the view's endpoint is asked once: its 404 answer (kind
 * "info") carries the pipeline's own reason ("Market regimes are not included: ..."), shown as the
 * reason paragraph. Until it arrives, or when it cannot be fetched, the generic sentence stands.
 */
import { useView } from "../api/hooks";
import type { RunHeader } from "../api/types";
import { Icon } from "../components/Icon";
import { TierCallout } from "../components/TierCallout";
import { buildHash, viewLabel, type RunViewId } from "../lib/routes";
import { isRunViewAvailable, tierOf, unavailableViewReason } from "../lib/tier";
import { notAvailableMessage } from "../views/common/tierText";

export interface UnavailableViewProps {
  viewId: RunViewId;
  header: RunHeader;
}

export function UnavailableView({ viewId, header }: UnavailableViewProps) {
  const label = viewLabel(viewId);
  const ticker = header.status.ticker;
  // Short-history analysis: the server's own reason for this view (one request, cached per URL).
  const probe = useView(tierOf(header) === "short" ? header.run_id : null, viewId);
  const serverReason = probe.status === "error" ? (notAvailableMessage(probe.error)?.text ?? null) : null;
  const reason = serverReason ?? unavailableViewReason(header.tier, ticker);
  const notes = viewId !== "notes" && isRunViewAvailable(header, "notes");
  return (
    <section className="view unavailable-view" aria-labelledby="unavailable-view-title">
      <h2 id="unavailable-view-title" className="unavailable-view__title">
        <Icon name="unavailable" size={20} />
        {label}: not available for {ticker}
      </h2>
      <p className="unavailable-view__reason" aria-live="polite">
        {reason}
      </p>
      <TierCallout info={header.tier} ticker={ticker} requestedStart={header.inputs.start} headingLevel={3} variant="compact" />
      <div className="unavailable-view__actions">
        <a className="btn btn--primary" href={buildHash("overview")}>
          Go to the Overview of {ticker}
        </a>
        {notes ? (
          <a className="btn btn--secondary" href={buildHash("notes")}>
            Notes &amp; downloads
          </a>
        ) : null}
        <a className="btn btn--secondary" href={buildHash("compare")}>
          Compare tickers
        </a>
      </div>
    </section>
  );
}
