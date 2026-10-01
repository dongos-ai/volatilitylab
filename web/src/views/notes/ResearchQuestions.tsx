/**
 * The eight research questions with their Markdown answers (assembled by src/reporting/narrative
 * from this run's measured results), and the measured findings kept visibly apart from the
 * untested hypotheses and future work.
 */
import type { NotesView } from "../../api/types";
import { Disclosure, Markdown, ProvenanceMark, Section } from "../../components";
import { softenAllCaps } from "../../lib/synthetic";
import { EmptyNote, LabelledText } from "../common/blocks";

/** The old research-notes tab opened this question by default; it stays open next to the first one. */
const KEY_QUESTION = "did ml beat simple baselines?";

export function ResearchQuestions({ notes, id, synthetic }: { notes: NotesView["research_notes"]; id: string; synthetic: boolean }) {
  return (
    <Section
      id={id}
      title="Research notes"
      // The answers quote observed, out-of-sample and backtest results; on a synthetic run all are simulated.
      provenance={synthetic ? "simulated" : null}
      subtitle="The eight research questions, answered from this run's measured results by fixed rules. No language model wrote these answers."
    >
      {notes.length === 0 ? (
        <EmptyNote>The server returned no research notes for this run.</EmptyNote>
      ) : (
        <div className="nt-questions">
          {notes.map((n, i) => (
            <Disclosure
              key={`${i}-${n.question}`}
              className="nt-question"
              leading={
                <span className="nt-question__num" aria-hidden="true">
                  {i + 1}
                </span>
              }
              summary={
                <>
                  <span className="visually-hidden">Question {i + 1}: </span>
                  {n.question}
                </>
              }
              defaultOpen={i === 0 || n.question.trim().toLowerCase() === KEY_QUESTION}
            >
              {/* The upper-case synthetic-data stamp inside an answer is shown in sentence case (words unchanged). */}
              <Markdown source={softenAllCaps(n.answer_md)} headingOffset={2} className="nt-answer" />
            </Disclosure>
          ))}
        </div>
      )}
    </Section>
  );
}

const PREFIX = /^(hypothesis|future work)\s*:\s*/i;

/** "Hypothesis: ..." -> ["Hypothesis", "..."]; the wording after the prefix is unchanged. */
export function splitHypothesis(text: string): { kind: "Hypothesis" | "Future work" | null; rest: string } {
  const m = PREFIX.exec(text);
  if (!m || m[1] === undefined) return { kind: null, rest: text };
  const kind = m[1].toLowerCase() === "hypothesis" ? "Hypothesis" : "Future work";
  return { kind, rest: text.slice(m[0].length) };
}

export function FindingsAndHypotheses({ findings, hypotheses, id, synthetic }: { findings: string[]; hypotheses: string[]; id: string; synthetic: boolean }) {
  return (
    <div className="nt-split vw-anchor" id={id}>
      <Section
        id={`${id}-measured`}
        title="Measured findings"
        provenance={synthetic ? "simulated" : null}
        subtitle="Numbers and dates measured in this run."
        className="nt-block nt-block--measured"
      >
        {findings.length > 0 ? (
          <ol className="nt-findings" role="list">
            {findings.map((f, i) => (
              <li key={i}>
                <LabelledText text={f} />
              </li>
            ))}
          </ol>
        ) : (
          <EmptyNote>No measured findings were produced for this run.</EmptyNote>
        )}
      </Section>
      <Section
        id={`${id}-untested`}
        title="Hypotheses and future work"
        provenance="warning"
        provenanceLabel="Untested"
        subtitle="Not established by this run: conjectures and ideas to test, not results."
        className="nt-block nt-block--untested"
      >
        {hypotheses.length > 0 ? (
          <ul className="nt-hypotheses" role="list">
            {hypotheses.map((h, i) => {
              const { kind, rest } = splitHypothesis(h);
              return (
                <li key={i}>
                  {kind ? (
                    <span className="nt-tag">
                      <ProvenanceMark kind="warning" glyphOnly label="Untested" />
                      <span>{kind}</span>
                    </span>
                  ) : null}
                  <span className="nt-hypotheses__text">{softenAllCaps(kind ? rest : h)}</span>
                </li>
              );
            })}
          </ul>
        ) : (
          <EmptyNote>No hypotheses or future work were listed for this run.</EmptyNote>
        )}
      </Section>
    </div>
  );
}
