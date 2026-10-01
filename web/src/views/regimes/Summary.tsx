/**
 * "In short" for the Market regimes view: the current state and its membership probability (from
 * the view payload), what that state looked like historically in plain words (the run's glance,
 * src/reporting/glance.py), what regimes are for, and the probability caveat in short form.
 * Nothing here forecasts direction; state ids are identifiers, not a ranking.
 *
 * A short-history analysis puts its tier callout first ("Less reliable: fewer test points"): the
 * regime model was fitted on a shorter history, and its caveat also leads the caveat list below.
 */
import type { ReactNode } from "react";
import type { GlanceView, RegimesView } from "../../api/types";
import type { Resource } from "../../api/cache";
import { fmtDate, fmtFractionPct } from "../../lib/format";
import { Lead, ViewSummary } from "../common/Summary";
import { flaggedRefits } from "./regimeFormat";

/** Used when the glance is not available (same meaning as GlanceRegime.disclaimer). */
export const SHORT_DISCLAIMER =
  "The probability says how well the last session fits this group inside the fitted model. It is not a forecast of direction or of profit, and the groups can change when the model is refitted.";

export function shortDisclaimer(glance: GlanceView | undefined): string {
  const text = glance?.regime.disclaimer?.trim();
  return text ? text : SHORT_DISCLAIMER;
}

export interface RegimeSummaryProps {
  id: string;
  view: RegimesView;
  glance: Resource<GlanceView>;
  synthetic: boolean;
  /** The analysis-tier callout (common/tier.tsx ViewTierCallout); nothing for a full analysis. */
  callout?: ReactNode;
}

export function RegimeSummary({ id, view, glance, synthetic, callout }: RegimeSummaryProps) {
  const cur = view.current;
  const hasState = cur.state_id !== null && cur.state_id !== undefined && Boolean(cur.display);
  const g = glance.data;
  // The glance describes the same last session; its plain description is used only when it names the same state.
  const plain = g && hasState && g.regime.state_id === cur.state_id ? g.regime.plain : null;
  const n = view.states.length;
  return (
    <ViewSummary
      id={id}
      synthetic={synthetic}
      callout={callout}
      points={[
        hasState
          ? {
              kind: "model_probability",
              content: (
                <Lead label="Current state:">
                  {cur.display}, with a membership probability of {fmtFractionPct(cur.probability, 0)} (last session,{" "}
                  {fmtDate(cur.date)}).
                </Lead>
              ),
            }
          : {
              kind: "warning",
              content: <Lead label="No current state:">the regime model produced no state for the last session of this run.</Lead>,
            },
        plain ? { content: <Lead label="What it looked like:">{plain}</Lead> } : null,
        {
          content: (
            <Lead label="What regimes are for:">
              the model sorts trading days into {n > 0 ? `${n} groups (states)` : "groups (states)"} by how volatile they were,
              how they trended and how far prices were below their 1-year high. The states describe the market’s recent
              character, not where the price goes next. State numbers (S1, S2, …) are names, not a ranking.
            </Lead>
          ),
        },
        { kind: "warning", content: shortDisclaimer(g) },
      ]}
    />
  );
}

/** What the full regime evidence adds (Simple mode stand-in). */
export function MoreRegimeSummary({ view }: { view: RegimesView }) {
  const flagged = flaggedRefits(view.refits);
  return (
    <p className="vw-short">
      The full evidence adds each state’s measured profile and why it got its name, how often the states switch, the{" "}
      {view.refits.rows.length > 0 ? `${view.refits.rows.length} refits of the model (${flagged} flagged)` : "refit history"} and
      the method.
    </p>
  );
}
