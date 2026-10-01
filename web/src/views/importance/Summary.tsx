/**
 * "In short" for the Model inputs view: which groups of inputs the model relied on most on the
 * final test period, the single most important input in plain words, and what importance does
 * not mean. Every number is the importance table's own value (relative increase of the holdout
 * QLIKE when inputs are shuffled), formatted by its column; the ranking is the table's `rank`.
 *
 * A short-history analysis puts its tier callout first ("Less reliable: fewer test points"): the
 * audit then runs on a shorter final test period, so small effects are even harder to tell apart
 * from noise.
 */
import type { ReactNode } from "react";
import type { ImportanceView } from "../../api/types";
import { useViewMode } from "../../components";
import { presetLabel } from "../../lib/presets";
import { Lead, ViewSummary, type SummaryNumber } from "../common/Summary";
import { capitalise, formatByColumn, plainGroup, plainLeadingInput, rankedRows } from "../common/summaryText";
import { joinAnd } from "../common/text";

const REL = { kind: "percent_value", digits: 2 } as const;

/** The short caveats shown in Simple mode (the full list is in Detailed mode). */
export const SHORT_CAVEATS: readonly string[] = [
  "Importance is predictive, not causal: it shows what the fitted model relied on in this period, not what drives volatility.",
  "Inputs that carry similar information share or split the credit, so one of them can look unimportant on its own.",
  "It is an audit on the final test period (holdout) after every modelling choice was fixed; it was not used to pick inputs.",
  "The error bars show only the randomness of the shuffling, not the uncertainty of a short test period; small effects may be noise.",
];

export interface ImportanceSummaryProps {
  id: string;
  data: ImportanceView;
  synthetic: boolean;
  /** The analysis-tier callout (common/tier.tsx ViewTierCallout); nothing for a full analysis. */
  callout?: ReactNode;
}

export function ImportanceSummary({ id, data, synthetic, callout }: ImportanceSummaryProps) {
  const { detailed } = useViewMode();
  const horizon = presetLabel(data.horizon).toLowerCase();
  if (!data.available) {
    return (
      <ViewSummary
        id={id}
        synthetic={synthetic}
        callout={callout}
        points={[
          { kind: "warning", content: <Lead label="Not available for this run:">{data.reason ?? "the server gave no reason."}</Lead> },
          { content: "The documentation of every input the model can use is still listed below." },
        ]}
      />
    );
  }
  const groups = rankedRows(data.groups, "group", "rel_increase_pct");
  const relied = groups.filter((g) => g.value > 0);
  const unused = groups.filter((g) => g.value <= 0);
  const top = relied.slice(0, 3);
  const fmt = (value: number): string => formatByColumn(data.groups, "rel_increase_pct", value, REL);
  const lead = data.leading[0] ?? null;
  const numbers: SummaryNumber[] = top.map((g, i) => ({
    label: `${i + 1}. ${capitalise(plainGroup(g.name))}`,
    value: fmt(g.value),
    sub: "rise in the forecast error score (QLIKE) when shuffled",
    provenance: "out_of_sample",
  }));
  return (
    <ViewSummary
      id={id}
      synthetic={synthetic}
      callout={callout}
      numbers={numbers}
      numbersLabel="Input groups the model relied on most"
      points={[
        {
          content: (
            <Lead label="How it was measured:">
              on the final test period (holdout) of the forecasts for the {horizon}, each input, and each group of inputs, was
              shuffled. The more the forecast error score (QLIKE) rose, the more the model relied on it.
            </Lead>
          ),
        },
        top.length > 0
          ? {
              kind: "out_of_sample",
              content: (
                <Lead label="Relied on most:">
                  {top.length === 1
                    ? `${plainGroup(top[0]?.name)} inputs.`
                    : `${plainGroup(top[0]?.name)} inputs, then ${joinAnd(top.slice(1).map((g) => plainGroup(g.name)))}.`}
                  {lead ? (
                    detailed ? (
                      <>
                        {" "}
                        The single most important input was “{lead.feature}”: {lead.description}
                      </>
                    ) : (
                      <> The single most important input was {plainLeadingInput(lead)}.</>
                    )
                  ) : null}
                </Lead>
              ),
            }
          : {
              kind: "out_of_sample",
              content: "Shuffling no group of inputs raised the error score on the final test period, so no group stands out.",
            },
        unused.length > 0
          ? {
              content: `Shuffling the ${joinAnd(unused.map((g) => plainGroup(g.name)))} inputs did not raise the error score in this test.`,
            }
          : null,
        { kind: "warning", content: SHORT_CAVEATS[0] },
      ]}
      simpleNote="how importance was measured, the full tables, what each leading input measures and the documentation of every input"
    />
  );
}
