/**
 * "In short" for the Backtest & risk view: what was simulated, the head-to-head of the two
 * volatility-targeting rules in one sentence (the run's glance, GlanceSizing.backtest_sentence,
 * computed in src/reporting/glance.py; negative results included), and why lower risk is not
 * proof of skill. When the glance cannot be loaded, the view's own comparison sentence is used,
 * so the head-to-head is always stated. The per-strategy numbers follow in the next section.
 * A short-history analysis puts its tier callout ("Less reliable: fewer test points") first.
 */
import type { ReactNode } from "react";
import type { BacktestView, GlanceView } from "../../api/types";
import type { Resource } from "../../api/cache";
import { NoWrapDates, Skeleton } from "../../components";
import { fmtDate, fmtInt } from "../../lib/format";
import { Lead, ViewSummary } from "../common/Summary";
import { factValue } from "../common/summaryText";

export const SHORT_INTERPRETATION =
  "Having less money in the stock lowers volatility and drawdowns by itself, so a calmer result than staying fully invested is not proof that the forecast is skilful. These are simulated results, not trading recommendations.";

function HeadToHead({ view, glance }: { view: BacktestView; glance: Resource<GlanceView> }) {
  const sentence = glance.data?.sizing.backtest_sentence?.trim();
  if (sentence)
    return (
      <Lead label="Head-to-head:">
        <NoWrapDates text={sentence} />
      </Lead>
    );
  if (glance.status === "error" || glance.data)
    return (
      <Lead label="Head-to-head:">
        <NoWrapDates text={view.comparison_sentence} />
      </Lead>
    );
  return <Skeleton lines={2} height={16} label="Loading the head-to-head in plain words" />;
}

export interface BacktestSummaryProps {
  id: string;
  view: BacktestView;
  glance: Resource<GlanceView>;
  /** The analysis-tier callout (common/tier.tsx ViewTierCallout); nothing for a full analysis. */
  callout?: ReactNode;
}

export function BacktestSummary({ id, view, glance, callout }: BacktestSummaryProps) {
  const target = factValue(view.assumptions, "Target volatility");
  const { start, end, n_days } = view.period;
  return (
    <ViewSummary
      id={id}
      callout={callout}
      points={[
        {
          kind: "simulated",
          content: (
            <Lead label="What was tested:">
              a simulated rule that puts less money in the stock when volatility is expected to be high, aiming for a volatility
              of {target ? `${target} a year` : "the target level"} (no leverage, no shorting; the rest stays in cash). One
              version sizes with the model’s forecast, one with recent historical volatility; staying fully invested is the
              reference.
              Same dates for all: {fmtDate(start)} to {fmtDate(end)} ({fmtInt(n_days)} trading days), net of illustrative costs.
            </Lead>
          ),
        },
        { kind: view.comparison_level === "warning" ? "warning" : "simulated", content: <HeadToHead view={view} glance={glance} /> },
        { kind: "warning", content: SHORT_INTERPRETATION },
      ]}
    />
  );
}

/** What the full backtest evidence adds (Simple-mode stand-in). */
export function MoreBacktestSummary() {
  return (
    <p className="vw-short">
      The full evidence adds every performance and risk metric, how close each rule stayed to its target, results before and
      after costs, the final test period (holdout) on its own, calendar-year returns, what happens with higher trading costs,
      and every trade.
    </p>
  );
}
