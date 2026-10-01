/**
 * What a short-history or basic analysis includes, why, and what more history would allow. For
 * views to place (Overview puts it at the top) and used by the shell's panel for a view that is
 * not available. Renders nothing for a full analysis (unless `showFull`).
 *
 * The server's explanation (AnalysisTierInfo.explanation: why this tier, what is and is not
 * included) is shown unchanged; the included / not included lists and the next-tier hint come
 * from lib/tier.ts (the built-in "why" line appears only when the server sends no explanation).
 *
 * The badge in the head is decorative for assistive technology (aria-hidden): the heading already
 * carries the tier label (a visually hidden prefix in the short / basic branch), so screen readers
 * hear the label once, not twice. The badge looks the same.
 */
import { useId } from "react";
import type { AnalysisTierInfo } from "../api/types";
import { TIER_DESCRIPTIONS, isTier, nextTierHint, tierContents, tierLabel } from "../lib/tier";
import { Disclosure } from "./Disclosure";
import { Icon } from "./Icon";
import { TierBadge } from "./TierBadge";

export interface TierCalloutProps {
  /** RunHeader.tier. */
  info: AnalysisTierInfo | null | undefined;
  /** RunHeader.status.ticker. */
  ticker: string;
  /**
   * RunHeader.inputs.start: when the history starts at the chosen start date, the hint suggests an
   * earlier start date instead of "more months of trading history".
   */
  requestedStart?: string | null;
  /** Heading level of the callout title (default 2). */
  headingLevel?: 2 | 3 | 4;
  /**
   * "full" (default): explanation, included / not included lists and the hint, all visible.
   * "compact": explanation and hint; the lists sit in a closed "What this analysis includes".
   */
  variant?: "full" | "compact";
  /** Render a one-line confirmation for a full analysis too (default: nothing). */
  showFull?: boolean;
  id?: string;
  className?: string;
}

export function TierCallout({ info, ticker, requestedStart, headingLevel = 2, variant = "full", showFull = false, id, className }: TierCalloutProps) {
  const uid = useId();
  const titleId = `${id ?? uid}-title`;
  if (!info || !isTier(info.tier)) return null;
  const Heading = `h${headingLevel}` as "h2" | "h3" | "h4";
  const serverText = info.explanation?.trim() ?? "";
  const explanation = serverText !== "" ? serverText : TIER_DESCRIPTIONS[info.tier];

  if (info.tier === "full") {
    if (!showFull) return null;
    return (
      <section id={id} className={["tier-callout", "tier-callout--full", className].filter(Boolean).join(" ")} aria-labelledby={titleId}>
        <div className="tier-callout__head">
          <span className="tier-callout__badge" aria-hidden="true">
            <TierBadge tier="full" label={info.label} size="md" />
          </span>
          <Heading id={titleId} className="tier-callout__title">
            {tierLabel("full", info.label)}
          </Heading>
        </div>
        <p className="tier-callout__text">{explanation}</p>
      </section>
    );
  }

  const contents = tierContents(info, ticker);
  const hint = nextTierHint(info, ticker, requestedStart);
  const lists = contents ? (
    <div className="tier-callout__lists">
      <div className="tier-callout__list">
        <p className="tier-callout__list-title">
          <Icon name="check" size={14} />
          Included
        </p>
        <ul>
          {contents.included.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </div>
      <div className="tier-callout__list">
        <p className="tier-callout__list-title">
          <Icon name="cross" size={14} />
          Not included
        </p>
        <ul>
          {contents.excluded.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </div>
    </div>
  ) : null;

  return (
    <section
      id={id}
      className={["tier-callout", `tier-callout--${info.tier}`, className].filter(Boolean).join(" ")}
      aria-labelledby={titleId}
    >
      <div className="tier-callout__head">
        <span className="tier-callout__badge" aria-hidden="true">
          <TierBadge tier={info.tier} label={info.label} size="md" />
        </span>
        <Heading id={titleId} className="tier-callout__title">
          <span className="visually-hidden">{tierLabel(info.tier, info.label)}: </span>
          {contents?.title ?? tierLabel(info.tier, info.label)}
        </Heading>
      </div>
      <p className="tier-callout__text">{explanation}</p>
      {/* The server's explanation already says why; the built-in line only stands in for it. */}
      {contents && serverText === "" ? <p className="tier-callout__why">{contents.why}</p> : null}
      {variant === "compact" && lists ? (
        <Disclosure summary="What this analysis includes" variant="inline" className="tier-callout__more">
          {lists}
        </Disclosure>
      ) : (
        lists
      )}
      {hint ? (
        <p className="tier-callout__hint">
          <Icon name="clock" size={14} />
          <span>{hint}</span>
        </p>
      ) : null}
    </section>
  );
}
