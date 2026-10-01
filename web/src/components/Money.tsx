/**
 * A money amount in its listing currency (lib/money.ts): "$1,234.50", "¥1,235", "122.70p"; with
 * `price`, a quoted price keeps at least two decimals ("¥2,845.50").
 * When the unit needs words (pence and other minor units, a code the browser does not know,
 * synthetic runs' simulated price units, a missing currency), the amount explains itself: by
 * default a dotted-underlined term whose tooltip (hover, focus, tap; Esc closes) names the unit,
 * e.g. "British pence (1/100 of a pound)"; screen readers get the same text as its description.
 * Missing values show "n/a" (read as "not available"), never 0.
 */
import type { Ref } from "react";
import { currencyInfo, formatMoney, formatPrice } from "../lib/money";
import { Tooltip } from "./Tooltip";

export interface MoneyProps {
  value: number | null | undefined;
  /** The provider's currency code (StatusStrip.currency etc.), unchanged; null on synthetic runs. */
  currency: string | null | undefined;
  /** Decimals (default: the currency's own; JPY 0, USD 2, pence 2; a `price` at least 2). */
  digits?: number | null;
  /**
   * The value is a quoted price (e.g. a last close): keep the quote's precision, at least two
   * decimals in every currency ("¥2,845.50", not "¥2,846"; lib/money.ts formatPrice).
   */
  price?: boolean;
  /** Gains / losses: explicit "+" (pair it with a direction icon). */
  signed?: boolean;
  /** Synthetic demo data: shown as simulated price units. */
  synthetic?: boolean;
  /**
   * How the unit is explained when it needs words: "tooltip" (default), "inline" (the unit words
   * in brackets after the amount) or "none" (the caller explains it nearby).
   */
  explain?: "tooltip" | "inline" | "none";
  className?: string;
}

export function Money({ value, currency, digits, price = false, signed, synthetic = false, explain = "tooltip", className }: MoneyProps) {
  const text = (price ? formatPrice : formatMoney)(value, currency, { digits, signed, synthetic });
  const classes = ["money", className].filter(Boolean).join(" ");
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return (
      <span className={`${classes} cell-na`}>
        <span aria-hidden="true">{text}</span>
        <span className="visually-hidden">not available</span>
      </span>
    );
  }
  const info = currencyInfo(currency, synthetic);
  if (!info.needsExplanation || explain === "none") return <span className={classes}>{text}</span>;
  if (explain === "inline") {
    return (
      <span className={classes}>
        {text} <span className="money__unit">({info.label})</span>
      </span>
    );
  }
  return (
    <Tooltip content={<span className="tooltip__body">{info.label}</span>} description={info.label}>
      {(props) => (
        <button type="button" className={`term ${classes}`} {...props} ref={props.ref as Ref<HTMLButtonElement>}>
          {text}
        </button>
      )}
    </Tooltip>
  );
}
