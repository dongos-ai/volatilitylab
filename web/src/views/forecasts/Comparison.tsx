/**
 * The holdout comparison (the primary test) and the development period (secondary, optimistic
 * when it was used for tuning). Each block reads: one summary at the top, one verdict card per
 * baseline (verdict, loss change, p-value, n, period), a callout only where it adds a caveat
 * (see holdoutNotes.ts), then the loss and comparison tables with every number. Negative and
 * inconclusive verdicts get the same prominence as favourable ones; every loss and p-value is the
 * pipeline's, formatted for display only.
 *
 * Simple mode keeps the holdout's callouts and verdict cards and says in one line why verdicts are
 * evidence rather than proof; the technical summary sentence and the tables are in Detailed mode.
 * Plain words come first, the technical term second ("forecast error score (QLIKE)").
 */
import type { ComparisonVerdict, ForecastsView, GjrHoldout, Message } from "../../api/types";
import { Callout, Detail, GlossaryTerm, Icon, MetricTable, Section, SimpleOnly, describeLossChange, useViewMode, type IconName } from "../../components";
import { fmtDate, fmtInt, fmtNumber, fmtPValue } from "../../lib/format";
import { EmptyNote } from "../common/blocks";
import { sentenceCase, splitTitle } from "../common/text";
import { FLIP_SHORT, FLIP_TITLE, splitHoldoutNotes, worseNote } from "./holdoutNotes";

const isModelRow = (row: Record<string, unknown>): boolean => row.model_key === "ml";

/** "2024-09-18 to 2026-09-22, n = 504 forecasts" from the verdicts, when the table title has no detail. */
function periodFromVerdicts(verdicts: ComparisonVerdict[]): string | null {
  const v = verdicts.find((x) => x.n > 0) ?? verdicts[0];
  if (!v) return null;
  return `${fmtDate(v.start)} to ${fmtDate(v.end)}, n = ${fmtInt(v.n)} forecasts`;
}

const VERDICT_STYLE: Record<string, { kind: "positive" | "negative"; icon: IconName; label: string }> = {
  better: { kind: "positive", icon: "check", label: "Better" },
  worse: { kind: "negative", icon: "cross", label: "Worse" },
};

function verdictStyle(verdict: string): { kind: "positive" | "negative" | "neutral"; icon: IconName; label: string } {
  const key = verdict.trim().toLowerCase();
  const known = VERDICT_STYLE[key];
  if (known) return known;
  return { kind: "neutral", icon: "flat", label: key === "no clear difference" || key === "" ? "No clear difference" : sentenceCase(verdict) };
}

/**
 * One model-vs-baseline verdict as a compact card: the verdict (icon + word, never colour alone),
 * the relative change of the model's mean QLIKE in words, the Diebold-Mariano p-value, the number
 * of forecasts and the period. The backend's full sentence is not repeated here: the section's
 * summary states it, and the loss table has both mean QLIKEs.
 */
function VerdictCard({ verdict }: { verdict: ComparisonVerdict }) {
  const style = verdictStyle(verdict.verdict);
  return (
    <div className={`verdict verdict--${style.kind} fc-verdict`}>
      <p className="verdict__head">
        <span className="verdict__badge">
          <Icon name={style.icon} size={14} />
          {style.label}
        </span>
        <span className="verdict__vs">against the simple {verdict.baseline_label} forecast (baseline)</span>
      </p>
      <dl className="verdict__stats fc-verdict__stats">
        <div>
          <dt>Model forecast error (QLIKE) vs baseline</dt>
          <dd>{describeLossChange(verdict.improvement_pct)}</dd>
        </div>
        <div>
          <dt>Test p-value (Diebold-Mariano)</dt>
          <dd>{fmtPValue(verdict.pvalue)}</dd>
        </div>
        <div>
          <dt>Forecasts compared</dt>
          <dd>{fmtInt(verdict.n)}</dd>
        </div>
        <div>
          <dt>Period tested</dt>
          <dd>
            {fmtDate(verdict.start)} to {fmtDate(verdict.end)}
          </dd>
        </div>
      </dl>
    </div>
  );
}

function VerdictList({ verdicts, title, label, secondary = false }: { verdicts: ComparisonVerdict[]; title: string; label: string; secondary?: boolean }) {
  return (
    <div className="vw-block">
      <h3 className="vw-subhead">{title}</h3>
      {verdicts.length > 0 ? (
        <ul className={["fc-verdicts", secondary ? "fc-verdicts--secondary" : ""].filter(Boolean).join(" ")} aria-label={label}>
          {verdicts.map((v) => (
            <li key={v.baseline}>
              <VerdictCard verdict={v} />
            </li>
          ))}
        </ul>
      ) : (
        <EmptyNote>No comparison with the simple forecasts was computed for this period.</EmptyNote>
      )}
    </div>
  );
}

function Terms() {
  return (
    <p className="vw-terms">
      Terms used here: <GlossaryTerm term="Holdout">final test period (holdout)</GlossaryTerm>,{" "}
      <GlossaryTerm term="QLIKE">forecast error score (QLIKE)</GlossaryTerm>, <GlossaryTerm term="MAE">average miss (MAE)</GlossaryTerm>,{" "}
      <GlossaryTerm term="RMSE">miss with large errors weighted more (RMSE)</GlossaryTerm>,{" "}
      <GlossaryTerm term="Diebold-Mariano test">statistical test (Diebold-Mariano, DM)</GlossaryTerm>,{" "}
      <GlossaryTerm term="EWMA">simple EWMA forecast</GlossaryTerm>.
    </p>
  );
}

function GjrComparison({ comparison: c }: { comparison: GjrHoldout | null }) {
  if (!c) return null;
  return (
    <section className="vw-block fc-gjr" aria-labelledby="fc-gjr-title">
      <h3 id="fc-gjr-title" className="vw-subhead">How does the model compare with GJR-GARCH?</h3>
      {c.reason ? <p>Comparison unavailable. {c.reason}</p> : (
        <>
          <p>GJR-GARCH lets a negative return affect risk differently from a positive return of the same size.
            It was scored on the same {fmtInt(c.n)} dates. Lower QLIKE is better.</p>
          <dl>
            <div><dt>Selected model</dt><dd>{fmtNumber(c.ml_qlike, 5)}</dd></div>
            <div><dt>GJR-GARCH</dt><dd>{fmtNumber(c.gjr_qlike, 5)}</dd></div>
            <div><dt>GJR minus model</dt><dd>{fmtNumber(c.delta, 5, true)}</dd></div>
            <div><dt>95% interval for difference</dt><dd>{c.lo === null || c.hi === null
              ? "Too few dates" : <>{fmtNumber(c.lo, 5, true)} to {fmtNumber(c.hi, 5, true)}</>}</dd></div>
          </dl>
          <p className="fc-gjr__note">A positive difference favours the selected model.{" "}
            {c.lo !== null && c.hi !== null && c.lo <= 0 && c.hi >= 0 ? "The interval includes zero. " : ""}
            This extra comparison does not change the fitted model or simulated positions.</p>
          <Detail label="GJR-GARCH comparison method">
            <p className="fc-gjr__note">Both forecasts used the same refit dates. GJR-GARCH used {fmtInt(c.refits)} fits with{" "}
              {c.min_returns === c.max_returns ? fmtInt(c.min_returns) : `${fmtInt(c.min_returns)} to ${fmtInt(c.max_returns)}`} daily returns per fit
              and updated its variance each day.{" "}
              {c.draws ? `The pointwise interval uses ${fmtInt(c.draws)} paired circular resamples in blocks of ${fmtInt(c.block)} sessions.`
                : "Intervals require at least four blocks of 63 sessions."} The GJR-GARCH CSV in Notes &amp; downloads lists every comparison date.</p>
          </Detail>
        </>
      )}
    </section>
  );
}

export interface HoldoutSectionProps {
  id: string;
  holdout: ForecastsView["holdout"];
  synthetic: boolean;
}

export function HoldoutSection({ id, holdout, synthetic }: HoldoutSectionProps) {
  const detail = splitTitle(holdout.losses.title).detail ?? periodFromVerdicts(holdout.verdicts);
  const { simple } = useViewMode();
  const split = splitHoldoutNotes(holdout.callout, holdout.verdicts);
  // Simple mode: the extra notes (the development / holdout flip) in one short, direction-neutral
  // callout; the "In short" evidence line above names the specifics. Detailed mode: every note in
  // full. The short-history caveat ("Less reliable: fewer test points") is shown in full in both.
  const notes: Message[] =
    simple && split.extra.length > 0
      ? [...split.main, ...split.tier, { kind: "warning", title: FLIP_TITLE, text: FLIP_SHORT, extra: [] }]
      : [...split.main, ...split.tier, ...split.extra];
  return (
    <Section
      id={id}
      className="fc-primary"
      title="Final test on unseen data (holdout): the main test"
      provenance="out_of_sample"
      synthetic={synthetic}
      subtitle={detail ? sentenceCase(detail) : undefined}
    >
      {holdout.summary ? (
        <Detail>
          <p className="vw-lead">{holdout.summary}</p>
        </Detail>
      ) : null}
      {notes.length > 0 ? (
        <div className="vw-stack">
          {notes.map((m, i) => (
            <Callout key={i} message={m} />
          ))}
        </div>
      ) : null}
      <VerdictList
        verdicts={holdout.verdicts}
        title="Verdict against each simple forecast (baseline)"
        label="Final-test verdicts against each simple forecast"
      />
      <SimpleOnly>
        <p className="vw-short">
          “Better” or “worse” needs a p-value below 0.05; otherwise the verdict is “no clear difference”. Verdicts are evidence,
          not proof: neighbouring forecasts overlap, so the test is only approximate.
        </p>
      </SimpleOnly>
      <GjrComparison comparison={holdout.gjr} />
      <Detail label="Error scores of every model">
        <MetricTable
          table={holdout.losses}
          caption="Average error of each model on the same final-test dates"
          synthetic={synthetic}
          highlightRow={isModelRow}
        />
        <MetricTable table={holdout.comparison} synthetic={synthetic} />
        <Terms />
      </Detail>
    </Section>
  );
}

export interface DevelopmentSectionProps {
  id: string;
  development: ForecastsView["development"];
  tuned: boolean;
  synthetic: boolean;
}

export function DevelopmentSection({ id, development, tuned, synthetic }: DevelopmentSectionProps) {
  const split = splitTitle(development.losses.title);
  const title = split.title || (tuned ? "Development period (optimistic: used for tuning)" : "Development period");
  const detail = split.detail ?? periodFromVerdicts(development.verdicts);
  const worse = worseNote(development.verdicts, "development");
  return (
    <Section
      id={id}
      title={title}
      provenance="out_of_sample"
      synthetic={synthetic}
      subtitle={detail ? sentenceCase(detail) : undefined}
    >
      {development.note || worse ? (
        <div className="vw-stack">
          {development.note ? <Callout kind={tuned ? "warning" : "info"}>{development.note}</Callout> : null}
          {worse ? <Callout message={worse} /> : null}
        </div>
      ) : null}
      <VerdictList
        verdicts={development.verdicts}
        title="Verdict against each simple forecast, development period"
        label="Development-period verdicts against each simple forecast"
        secondary
      />
      <MetricTable
        table={development.losses}
        caption="Average error of each model on the same development dates"
        synthetic={synthetic}
        highlightRow={isModelRow}
      />
      <MetricTable table={development.comparison} synthetic={synthetic} />
    </Section>
  );
}
