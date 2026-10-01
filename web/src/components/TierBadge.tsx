/**
 * The analysis tier as a badge: bars icon (3 / 2 / 1 filled) + the tier's label, never colour
 * alone. With an `explanation` the badge is a button whose tooltip (hover, focus, tap; Esc
 * closes) explains the tier; screen readers get the same text as its description.
 */
import type { Ref } from "react";
import type { AnalysisTier } from "../api/types";
import { TIER_DESCRIPTIONS, isTier, tierLabel } from "../lib/tier";
import { Icon, type IconName } from "./Icon";
import { Tooltip } from "./Tooltip";

const TIER_ICON: Readonly<Record<AnalysisTier, IconName>> = {
  full: "tier-full",
  short: "tier-short",
  basic: "tier-basic",
};

export interface TierBadgeProps {
  tier: AnalysisTier | null | undefined;
  /** The server's label (RunHeader.tier.label / StatusStrip.tier_label); default "Full analysis" etc. */
  label?: string | null;
  /**
   * The explanation shown in the tooltip (RunHeader.tier.explanation). `true` uses the built-in
   * one-line description; omit (or null) for a static badge with no tooltip.
   */
  explanation?: string | boolean | null;
  size?: "sm" | "md";
  className?: string;
}

export function TierBadge({ tier, label, explanation, size = "sm", className }: TierBadgeProps) {
  const t: AnalysisTier = isTier(tier) ? tier : "full";
  const text = tierLabel(t, label);
  const classes = ["tier-badge", `tier-badge--${t}`, size === "md" ? "tier-badge--md" : "", className].filter(Boolean).join(" ");
  const body = (
    <>
      <Icon name={TIER_ICON[t]} size={size === "md" ? 16 : 14} className="tier-badge__icon" />
      <span className="tier-badge__label">{text}</span>
    </>
  );
  const help = explanation === true ? TIER_DESCRIPTIONS[t] : typeof explanation === "string" && explanation.trim() !== "" ? explanation : null;
  if (!help) return <span className={classes}>{body}</span>;
  return (
    <Tooltip
      content={
        <>
          <strong className="tooltip__title">{text}</strong>
          <span className="tooltip__body">{help}</span>
        </>
      }
      description={help}
    >
      {(props) => (
        <button type="button" className={`${classes} tier-badge--interactive`} {...props} ref={props.ref as Ref<HTMLButtonElement>}>
          {body}
        </button>
      )}
    </Tooltip>
  );
}
