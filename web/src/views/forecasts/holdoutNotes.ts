/**
 * Which callouts the holdout and development comparisons need (pure; tested in holdoutNotes.test.ts).
 *
 * The holdout block shows the backend's summary once at the top and one verdict card per
 * baseline. The backend's callout message restates those verdicts, so it is shown only where it
 * adds something the summary and the cards do not say:
 *
 *   - nothing to evaluate (no baseline comparison has forecasts): the message, in full;
 *   - the ML model did worse than a baseline (higher mean QLIKE, whatever the p-value): a short
 *     warning naming the baselines (the cards carry the size and the p-value);
 *   - a caveat in its own words (the "no statistically clear advantage" note, or any other warning
 *     or error this module does not recognise): the message, in full;
 *   - every extra note (e.g. the development / holdout direction flip): its own warning;
 *   - the analysis-tier caveat of a short-history run, which the API also appends to the extra
 *     notes ("Short-history analysis: ... fewer test points ... less reliable."): its own warning
 *     titled "Less reliable: fewer test points", kept apart from the flip notes so that Simple
 *     mode never shows it as a flip (and a flip is never announced when only the tier caveat is
 *     there).
 *
 * The development block has no backend message; it gets the same "did worse" warning (worseNote).
 *
 * A favourable message ("not higher than any baseline ... evidence, not proof") is not repeated:
 * the summary already states each verdict and that verdicts are evidence rather than proof.
 * Negative results are never dropped: the "worse" rule is the backend's own (ML QLIKE higher, or
 * verdict "worse"), and an unrecognised warning is always shown.
 */
import type { ComparisonVerdict, Message } from "../../api/types";
import { SHORT_TIER_CAVEAT } from "../../lib/tier.ts";
import { isTierCaveat } from "../common/tierText.ts";
import { joinAnd } from "../common/text.ts";
import { COPY } from "../overview/glance/glanceModel.ts";

/** Simple mode's short form of the development / holdout flip (direction-neutral; the same words as the Overview). */
export const FLIP_TITLE: string = COPY.flipTitle;
export const FLIP_SHORT: string = COPY.flipShort;

/** Comparisons with at least one scored forecast. */
export function evaluable(verdicts: readonly ComparisonVerdict[]): ComparisonVerdict[] {
  return verdicts.filter((v) => Number.isFinite(v.n) && v.n > 0);
}

/** Baselines the ML model did worse than: a higher mean QLIKE (improvement < 0) or the verdict "worse". */
export function worseThan(verdicts: readonly ComparisonVerdict[]): ComparisonVerdict[] {
  return evaluable(verdicts).filter(
    (v) => v.verdict.trim().toLowerCase() === "worse" || (typeof v.improvement_pct === "number" && Number.isFinite(v.improvement_pct) && v.improvement_pct < 0),
  );
}

/**
 * A short warning naming every baseline the model did worse than in `period` (null when there is
 * none), in plain words ("the simple EWMA forecast"). The verdict cards carry the size of each
 * difference and its p-value.
 */
export function worseNote(verdicts: readonly ComparisonVerdict[], period: "holdout" | "development"): Message | null {
  const worse = worseThan(verdicts);
  if (worse.length === 0) return null;
  const names = joinAnd(worse.map((v) => `the simple ${v.baseline_label} forecast`));
  const where = period === "holdout" ? "In the final test period (holdout)" : "In the development period";
  return {
    kind: "warning",
    title: `${where} the model did worse than ${names}`,
    text:
      worse.length === 1
        ? "Its average forecast error score (QLIKE) was higher. The verdict below gives the size of the difference and its p-value."
        : "Its average forecast error score (QLIKE) was higher than each of them. The verdicts below give the size of each difference and its p-value.",
    extra: [],
  };
}

export function holdoutNotes(callout: Message | null | undefined, verdicts: readonly ComparisonVerdict[]): Message[] {
  const { main, tier, extra } = splitHoldoutNotes(callout, verdicts);
  return [...main, ...tier, ...extra];
}

export interface HoldoutNotes {
  /** Nothing to evaluate / did worse / the callout's own caveat. */
  main: Message[];
  /** The analysis-tier caveat (short-history run), titled "Less reliable: fewer test points". */
  tier: Message[];
  /** Every other extra note of the callout (e.g. the development / holdout flip), each its own warning. */
  extra: Message[];
}

/**
 * The holdout notes in three parts (see the module comment): `main`, `tier` and `extra`. Simple
 * mode shows `extra` (the flip) in a short form and `main` and `tier` in full; Detailed mode shows
 * everything in full.
 */
export function splitHoldoutNotes(callout: Message | null | undefined, verdicts: readonly ComparisonVerdict[]): HoldoutNotes {
  const notes: Message[] = [];
  const extras = (callout?.extra ?? []).map((s) => s.trim()).filter((s) => s !== "");
  const tierTexts = extras.filter((s) => isTierCaveat(s));
  const extra = extras.filter((s) => !isTierCaveat(s));
  const scored = evaluable(verdicts);
  const worse = worseNote(verdicts, "holdout");

  if (scored.length === 0) {
    notes.push({
      kind: callout?.kind === "error" ? "error" : "warning",
      title: callout?.title ?? "Nothing to evaluate in the final test period (holdout)",
      text: callout?.text ?? "The final test period (holdout) has no scored forecasts, so the model cannot be compared with the simple forecasts.",
      extra: [],
    });
  } else if (worse) {
    notes.push(worse);
  } else if (callout && (callout.kind === "info" || callout.kind === "error" || (callout.kind === "warning" && extra.length === 0))) {
    // A warning whose reason is not a flip note is a caveat in its own words (the tier caveat
    // alone does not make the message a flip warning).
    notes.push({ kind: callout.kind, title: callout.title ?? null, text: callout.text, extra: [] });
  }

  return {
    main: notes,
    tier: tierTexts.map((text) => ({ kind: "warning", title: SHORT_TIER_CAVEAT, text, extra: [] })),
    extra: extra.map((text) => ({ kind: "warning", title: null, text, extra: [] })),
  };
}
