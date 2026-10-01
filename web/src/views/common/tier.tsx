/**
 * The analysis tier inside the views:
 *
 * - `ViewTierCallout`: the tier callout for a view's "In short" block (compact variant, heading
 *   level 3 under the block's "In short"): for a short-history or basic analysis only; a full
 *   analysis shows nothing (unchanged). Shown in both reading modes: it is a caveat.
 * - `NotAvailablePanel`: a view, or a part of one, that this analysis does not include. The API
 *   answers such a request with 404 and an ApiError of kind "info" ("Not available in this
 *   analysis", the plain reason, the tier explanation in `extra`); that is not a failure, so it
 *   is shown calmly (no alert role, no "Try again") with the reason and the tier callout.
 * - `ViewError`: picks `NotAvailablePanel` for such an answer and the usual `ErrorPanel` otherwise.
 */
import "./common.css";
import { useId } from "react";
import type { RunHeader } from "../../api/types";
import { ErrorPanel, Icon, TierCallout } from "../../components";
import { tierOf } from "../../lib/tier";
import { notAvailableMessage } from "./tierText";

export interface ViewTierCalloutProps {
  header: RunHeader;
  id?: string;
}

export function ViewTierCallout({ header, id }: ViewTierCalloutProps) {
  if (tierOf(header) === "full") return null;
  return (
    <TierCallout
      id={id}
      info={header.tier}
      ticker={header.status.ticker}
      requestedStart={header.inputs.start}
      headingLevel={3}
      variant="compact"
      className="vw-tier"
    />
  );
}

export interface NotAvailablePanelProps {
  header: RunHeader;
  /** What is missing, e.g. "Backtest" (the heading reads "Backtest: not included in this analysis"). */
  what: string;
  /** The API's plain reason (ApiError.text); the tier explanation comes from the header's tier callout. */
  reason: string;
  /** The tier explanation sent with the answer (ApiError.extra), shown only when the header has no tier. */
  extra?: string[];
  /** Heading level (2 for a whole view, 3 for a part of a section). */
  headingLevel?: 2 | 3;
}

export function NotAvailablePanel({ header, what, reason, extra = [], headingLevel = 2 }: NotAvailablePanelProps) {
  const uid = useId();
  const titleId = `${uid}-title`;
  const Heading = `h${headingLevel}` as "h2" | "h3";
  const hasTier = tierOf(header) !== "full";
  return (
    <section className="vw-unavailable" aria-labelledby={titleId}>
      <Heading id={titleId} className="vw-unavailable__title">
        <Icon name="unavailable" size={18} />
        <span>{what}: not included in this analysis</span>
      </Heading>
      <p className="vw-unavailable__reason">{reason}</p>
      {hasTier ? (
        <TierCallout
          info={header.tier}
          ticker={header.status.ticker}
          requestedStart={header.inputs.start}
          headingLevel={headingLevel === 2 ? 3 : 4}
          variant="compact"
          className="vw-tier"
        />
      ) : (
        extra.map((text, i) => (
          <p key={i} className="vw-unavailable__extra">
            {text}
          </p>
        ))
      )}
    </section>
  );
}

export interface ViewErrorProps {
  error: unknown;
  header: RunHeader;
  /** Title of the error panel for a real failure ("The backtest could not be loaded"). */
  title: string;
  /** What is missing, for a "not available in this analysis" answer ("Backtest"). */
  what: string;
  onRetry?: () => void;
  headingLevel?: 2 | 3;
}

export function ViewError({ error, header, title, what, onRetry, headingLevel }: ViewErrorProps) {
  const missing = notAvailableMessage(error);
  if (missing) {
    return <NotAvailablePanel header={header} what={what} reason={missing.text} extra={missing.extra ?? []} headingLevel={headingLevel} />;
  }
  return <ErrorPanel error={error} title={title} onRetry={onRetry} />;
}
