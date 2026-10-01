/**
 * "In short" for the Notes & downloads view: what this run was (the run header), how it was
 * tested, its main result, its limitations and how to reproduce it (the manifest's "Reproduce"
 * fact, with the configuration and bundle downloads).
 *
 * The main result is the run's evidence grade and sentence from the glance (the same source as
 * At a glance and Forecasts, so the grade and the development / holdout flip read the same
 * everywhere). Detailed mode adds the research notes' own first paragraph of "Did ML beat simple
 * baselines?". If the glance cannot be loaded, that paragraph is the main result instead.
 * Limitations: Simple mode names a few in plain words; Detailed mode lists every heading.
 *
 * Analysis tier: the tier callout comes first for a short-history or basic analysis. A basic
 * analysis has no model, so "what this run was" names the simple estimates (never a forecast),
 * there is no "how it was tested", and the main result is the glance's simple-estimate sentence
 * (which says it is not a forecast from a tested model); the tier callout says why.
 */
import type { ReactNode } from "react";
import type { Resource } from "../../api/cache";
import type { ExportFile, GlanceView, NotesView, RunHeader } from "../../api/types";
import { ExportLink, Markdown, NoWrapDates, Skeleton, useViewMode } from "../../components";
import { fmtDate } from "../../lib/format";
import { presetLabel } from "../../lib/presets";
import { providerName } from "../../lib/runLabel";
import { softenAllCaps } from "../../lib/synthetic";
import { tierOf } from "../../lib/tier";
import { EvidenceBadge, Lead, ViewSummary } from "../common/Summary";
import { boldTitles, factValue, firstParagraph, lowerFirst, shortLimitations } from "../common/summaryText";
import { runKindText } from "../common/tierText";

const MAIN_QUESTION = "did ml beat simple baselines?";
const LIMITS_QUESTION = "what are the limitations?";

/** The limitation headings of the research notes ("Single-stock selection bias", ...), or []. */
export function limitationTitles(notes: NotesView["research_notes"]): string[] {
  const q = notes.find((n) => n.question.trim().toLowerCase() === LIMITS_QUESTION);
  return q ? boldTitles(q.answer_md) : [];
}

/** First paragraph of the answer to the main research question, or null. */
export function mainResult(notes: NotesView["research_notes"]): string | null {
  const q = notes.find((n) => n.question.trim().toLowerCase() === MAIN_QUESTION);
  const text = q ? firstParagraph(q.answer_md) : "";
  return text === "" ? null : text;
}

export interface NotesSummaryProps {
  id: string;
  view: NotesView;
  header: RunHeader;
  config: ExportFile | undefined;
  /** The run's glance (its evidence grade and sentence are the main result). */
  glance: Resource<GlanceView>;
  /** The analysis-tier callout (common/tier.tsx ViewTierCallout); nothing for a full analysis. */
  callout?: ReactNode;
}

function MainResult({ glance, narrative }: { glance: Resource<GlanceView>; narrative: string | null }) {
  const g = glance.data;
  // A basic analysis has no tested model: its result is the simple estimate, in the glance's own
  // words ("Simple estimate (EWMA) of volatility: ... It is not a forecast from a tested model.").
  if (g && (g.tier === "basic" || g.outlook.source === "ewma")) {
    return (
      <Lead label="Main result:">
        <NoWrapDates text={g.outlook.sentence} />
      </Lead>
    );
  }
  if (g) {
    return (
      <Lead label="Main result:">
        <EvidenceBadge grade={g.evidence.grade} label={g.evidence.label} /> <NoWrapDates text={g.evidence.sentence} />
      </Lead>
    );
  }
  if (glance.status === "error" && narrative) {
    return (
      <Lead label="Main result:">
        <Markdown source={softenAllCaps(narrative)} inline />
      </Lead>
    );
  }
  if (glance.status === "error") return null;
  return <Skeleton lines={2} height={16} label="Loading the main result in plain words" />;
}

export function NotesSummary({ id, view, header, config, glance, callout }: NotesSummaryProps) {
  const { detailed } = useViewMode();
  const st = header.status;
  const tier = tierOf(header);
  const synthetic = header.is_synthetic;
  const narrative = mainResult(view.research_notes);
  const reproduce = factValue(view.manifest.facts, "Reproduce");
  const limits = limitationTitles(view.research_notes);
  const source = synthetic ? "synthetic demo data (simulated prices, not real market data)" : `market data from ${providerName(st.provider)}`;
  const showMain = glance.data !== undefined || glance.status !== "error" || narrative !== null;
  return (
    <ViewSummary
      id={id}
      synthetic={synthetic}
      callout={callout}
      points={[
        {
          kind: synthetic ? "simulated" : "observed",
          content: (
            <Lead label="What this run was:">
              {st.ticker}, {source}, daily closing prices from {fmtDate(st.first_session)} to {fmtDate(st.last_session)}. It{" "}
              {runKindText(tier, presetLabel(st.horizon).toLowerCase(), st.model_label)}.
            </Lead>
          ),
        },
        st.holdout_start
          ? {
              kind: "out_of_sample",
              content: (
                <Lead label="How it was tested:">
                  on data the model had not seen. The final test period (holdout) ran from {fmtDate(st.holdout_start)} to{" "}
                  {fmtDate(st.holdout_end)}.
                  {tier === "short" ? " The history is short, so there were fewer test points than in a full analysis." : null}
                </Lead>
              ),
            }
          : null,
        // A basic analysis's main result is a simple estimate from the observed prices (never "tested on unseen data").
        showMain
          ? { kind: tier === "basic" ? (synthetic ? "simulated" : "observed") : "out_of_sample", content: <MainResult glance={glance} narrative={narrative} /> }
          : null,
        // Detailed mode also quotes the research notes' own answer (the glance is the main result above).
        detailed && narrative && glance.data
          ? {
              kind: tier === "basic" ? null : "out_of_sample",
              content: (
                <Lead label="In the research notes:">
                  <Markdown source={softenAllCaps(narrative)} inline />
                </Lead>
              ),
            }
          : null,
        limits.length > 0
          ? {
              kind: "warning",
              content: (
                <Lead label="Limitations:">
                  {detailed
                    ? `${limits.map(lowerFirst).join("; ")}. Each is explained in the research notes.`
                    : shortLimitations(limits)}
                </Lead>
              ),
            }
          : null,
        {
          content: (
            <Lead label="To reproduce it:">
              {reproduce ? (
                <>
                  download the configuration file below and run <code className="nt-code">{reproduce}</code>.
                </>
              ) : (
                "download the configuration file and the bundle below."
              )}
            </Lead>
          ),
        },
      ]}
      modeNote={false}
    >
      <div className="nt-summary-links">
        <ExportLink file={view.bundle} />
        {config ? <ExportLink file={config} /> : null}
      </div>
      <p className="nt-summary-id">
        Run ID <code className="nt-hash">{st.run_id}</code>, configuration hash <code className="nt-hash">{st.config_hash}</code>
      </p>
    </ViewSummary>
  );
}
