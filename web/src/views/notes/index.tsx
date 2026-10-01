/**
 * Research notes and reproducibility: "In short" (what this run was, how it was tested, its main
 * result and how to reproduce it), the eight research questions, measured findings kept apart
 * from untested hypotheses, the experiment manifest, recent runs, every export, the documentation
 * files and the searchable glossary. Text and numbers are the API's, unchanged.
 *
 * Simple mode: the summary, recent runs, downloads and the glossary. Detailed mode adds the
 * research questions, findings and hypotheses, the manifest and the documentation files.
 *
 * Every analysis tier has this view (a basic analysis has only Overview and Notes): the research
 * notes answer the eight questions honestly for the tier ("Not tested: basic analysis ..."), the
 * downloads are exactly the files the tier has, with what is missing named and why, and the
 * manifest section shows the tier and listing the manifest records. The manifest JSON is read only
 * when needed: in Detailed mode, or for a short-history or basic analysis (the reasons for missing
 * files).
 */
import "./notes.css";
import { useEffect, useMemo, useRef } from "react";
import { useGlance, useView } from "../../api/hooks";
import { Detail, useViewMode } from "../../components";
import { tierOf } from "../../lib/tier";
import { ViewSkeleton } from "../../shell/StateViews";
import type { ViewProps } from "../../shell/viewTypes";
import { JumpList } from "../common/nav";
import { ViewError, ViewTierCallout } from "../common/tier";
import { Downloads } from "./Downloads";
import { Manifest, useManifestText } from "./Manifest";
import { parseManifest, tierFacts } from "./manifestFacts";
import { RecentRuns } from "./RecentRuns";
import { Docs, Glossary } from "./Reference";
import { FindingsAndHypotheses, ResearchQuestions } from "./ResearchQuestions";
import { NotesSummary } from "./Summary";

const SECTIONS = [
  { id: "nt-summary", label: "In short" },
  { id: "nt-questions", label: "Research questions" },
  { id: "nt-findings", label: "Findings and hypotheses" },
  { id: "nt-manifest", label: "Manifest" },
  { id: "nt-runs", label: "Recent runs" },
  { id: "nt-downloads", label: "Downloads" },
  { id: "nt-docs", label: "Documentation" },
  { id: "nt-glossary", label: "Glossary" },
] as const;

export default function NotesView({ runId, header }: ViewProps) {
  const view = useView(runId, "notes");
  // The main result in "In short" is the run's evidence grade (the same source as At a glance and Forecasts).
  const glance = useGlance(runId);
  const { detailed } = useViewMode();
  const tier = tierOf(header);
  // The manifest JSON (tier facts, reasons for missing files): Detailed mode, or a non-full tier.
  const manifestText = useManifestText(view.data?.manifest.json_url, detailed || tier !== "full");
  const facts = useMemo(
    () =>
      tierFacts(parseManifest(manifestText.data), {
        tier: header.tier,
        status: header.status,
        isSynthetic: header.is_synthetic,
      }),
    [manifestText.data, header.tier, header.status, header.is_synthetic],
  );
  // The recent-runs table is rebuilt by the server on every request; refresh it when the view is
  // shown again (the rest of the payload is identical for a run, and stays on screen meanwhile).
  const hadData = useRef(view.data !== undefined);
  const { reload } = view;
  useEffect(() => {
    if (hadData.current) reload();
  }, [reload]);

  if (view.status === "error" && !view.data) {
    return (
      <div className="view nt">
        <ViewError error={view.error} header={header} title="The research notes could not be loaded" what="Research notes" onRetry={view.reload} />
      </div>
    );
  }
  if (!view.data) return <ViewSkeleton label="Loading the research notes" />;
  const v = view.data;
  const manifestFile = v.exports.find((f) => f.name === "manifest");
  const configFile = v.exports.find((f) => f.name === "config");

  return (
    <div className="view nt">
      <NotesSummary
        id="nt-summary"
        view={v}
        header={header}
        config={configFile}
        glance={glance}
        callout={<ViewTierCallout header={header} id="nt-tier" />}
      />
      <JumpList items={[...SECTIONS]} />

      <Detail
        label="Research notes and manifest"
        id="nt-research"
        summary={
          <p className="vw-short">
            Simple view: the summary, recent runs, downloads and the glossary. The full evidence adds the eight research
            questions answered from this run, the measured findings kept apart from untested ideas, the experiment manifest and
            the list of project documents.
          </p>
        }
      >
        <ResearchQuestions id="nt-questions" notes={v.research_notes} synthetic={header.is_synthetic} />
        <FindingsAndHypotheses id="nt-findings" findings={v.findings} hypotheses={v.hypotheses} synthetic={header.is_synthetic} />
        <Manifest
          id="nt-manifest"
          manifest={v.manifest}
          file={manifestFile}
          synthetic={header.is_synthetic}
          tierFacts={facts}
          tierLoading={manifestText.status === "loading" || manifestText.status === "idle"}
        />
      </Detail>
      <RecentRuns id="nt-runs" runId={runId} table={v.recent_runs} />
      <Downloads
        id="nt-downloads"
        exports={v.exports}
        bundle={v.bundle}
        isSynthetic={header.is_synthetic}
        tier={tier}
        notIncluded={facts.notIncluded}
      />
      <Detail>
        <Docs id="nt-docs" docs={v.docs} />
      </Detail>
      <Glossary id="nt-glossary" entries={v.glossary} />
    </div>
  );
}
