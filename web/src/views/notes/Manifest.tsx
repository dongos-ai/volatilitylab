/**
 * Experiment manifest: reproducibility facts, the analysis tier and listing as the manifest records
 * them (tier, the settings the models used, what is not included and why, listing currency,
 * exchange and instrument type; manifestFacts.ts), dependency versions, the manifest JSON export
 * and (on request) the full manifest text exactly as the server exports it.
 *
 * The manifest JSON is read once per run and shared (useManifestText): by the tier facts here, by
 * the downloads list (what is not included and why) and by the full-manifest disclosure.
 */
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useResource, type Resource } from "../../api/cache";
import type { ExportFile, Fact, NotesView } from "../../api/types";
import { Disclosure, ErrorPanel, ExportLink, Markdown, MetricTable, ProvenanceMark, Section, Skeleton } from "../../components";
import type { TierFact, TierFacts } from "./manifestFacts";

/** Values of these facts are hashes (set in the code face, allowed to wrap anywhere). */
const HASH_LABEL = /hash|sha-256|code version/i;
const HEX = /\b[0-9a-f]{12,64}\b/gi;

function FactValue({ fact }: { fact: Fact }) {
  if (!HASH_LABEL.test(fact.label)) return <>{fact.value}</>;
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of fact.value.matchAll(HEX)) {
    const start = m.index ?? 0;
    if (start > last) out.push(fact.value.slice(last, start));
    out.push(
      <code key={start} className="nt-hash">
        {m[0]}
      </code>,
    );
    last = start + m[0].length;
  }
  if (last < fact.value.length) out.push(fact.value.slice(last));
  return <>{out}</>;
}

async function fetchText(url: string): Promise<string> {
  let response: Response;
  try {
    response = await fetch(url, { headers: { Accept: "application/json" } });
  } catch (cause) {
    throw new Error(`Could not reach the research server (${cause instanceof Error ? cause.message : String(cause)}).`);
  }
  if (!response.ok) throw new Error(`The manifest could not be downloaded: the server answered HTTP ${response.status}.`);
  return response.text();
}

/**
 * The manifest text (GET /api/runs/{id}/exports/manifest), cached per URL for the page lifetime.
 * `enabled` false: nothing is requested (a full analysis in Simple mode never needs it).
 */
export function useManifestText(url: string | null | undefined, enabled: boolean): Resource<string> {
  return useResource<string>(enabled && url ? `${url}#text` : null, () => fetchText(url ?? ""));
}

/** Loads the manifest text the first time its disclosure is opened (not on page load). */
function ManifestText({ url }: { url: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [wanted, setWanted] = useState(false);
  useEffect(() => {
    const details = ref.current?.closest("details");
    if (!details) {
      setWanted(true);
      return;
    }
    const onToggle = (): void => {
      if (details.open) setWanted(true);
    };
    onToggle();
    details.addEventListener("toggle", onToggle);
    return () => details.removeEventListener("toggle", onToggle);
  }, []);
  const text = useManifestText(url, wanted);
  return (
    <div ref={ref}>
      {text.status === "error" ? (
        <ErrorPanel error={text.error} title="The full manifest could not be shown" onRetry={text.reload} />
      ) : text.data !== undefined ? (
        <pre className="nt-json" tabIndex={0} aria-label="Full experiment manifest (JSON)">
          {text.data}
        </pre>
      ) : wanted ? (
        <Skeleton lines={6} height={14} label="Loading the full manifest" />
      ) : null}
    </div>
  );
}

/** A tier fact's value: hashes in the code face (allowed to wrap anywhere). */
function TierFactValue({ fact }: { fact: TierFact }) {
  return fact.hash ? <code className="nt-hash">{fact.value}</code> : <>{fact.value}</>;
}

/** The analysis tier and listing, as the manifest records them (or the run header when it cannot be read). */
function TierFactsList({ facts, loading }: { facts: TierFacts; loading: boolean }) {
  return (
    <div className="nt-manifest__tier">
      <h3 className="vw-subhead">Analysis tier and listing</h3>
      <dl className="nt-kv" aria-label="Analysis tier and listing">
        {facts.facts.map((f, i) => (
          <div key={`${f.label}-${i}`} className="nt-kv__row">
            <dt className="nt-kv__label">
              <span>{f.label}</span>
            </dt>
            <dd className="nt-kv__value">
              <TierFactValue fact={f} />
            </dd>
            {f.sub ? <dd className="nt-kv__sub">{f.markdown ? <Markdown source={f.sub} inline /> : f.sub}</dd> : null}
          </div>
        ))}
      </dl>
      <p className="nt-footnote">
        {facts.source === "manifest"
          ? "As recorded in this run’s manifest."
          : loading
            ? "From the run header while the manifest loads."
            : "From the run header: the manifest of this run records no analysis tier."}
      </p>
    </div>
  );
}

export interface ManifestProps {
  id: string;
  manifest: NotesView["manifest"];
  /** The manifest export (for its server file name); falls back to the manifest's json_url. */
  file: ExportFile | undefined;
  synthetic: boolean;
  /** The analysis tier and listing facts (manifestFacts.tierFacts). */
  tierFacts: TierFacts;
  /** The manifest JSON is still loading (the tier facts come from the header meanwhile). */
  tierLoading?: boolean;
}

export function Manifest({ id, manifest, file, synthetic, tierFacts, tierLoading = false }: ManifestProps) {
  const exportFile: ExportFile = file ?? {
    name: "manifest",
    label: "Experiment manifest (JSON)",
    filename: "manifest.json",
    media_type: "application/json",
    url: manifest.json_url,
    description: "The manifest as JSON: data provenance and snapshot hash, configuration, dates, metrics, dependency versions and code version.",
  };
  return (
    <Section id={id} title="Experiment manifest" subtitle="Everything needed to reproduce and audit this run.">
      <div className="nt-manifest">
        <div className="nt-manifest__facts">
          <dl className="nt-kv" aria-label="Reproducibility facts">
            {manifest.facts.map((f, i) => (
              <div key={`${f.label}-${i}`} className="nt-kv__row">
                <dt className="nt-kv__label">
                  <span>{f.label}</span>
                  {f.provenance ? <ProvenanceMark kind={f.provenance} synthetic={synthetic} glyphOnly /> : null}
                </dt>
                <dd className="nt-kv__value">
                  <FactValue fact={f} />
                </dd>
                {f.sub ? <dd className="nt-kv__sub">{f.sub}</dd> : null}
              </div>
            ))}
          </dl>
          <ExportLink file={exportFile} className="nt-manifest__export" />
          <TierFactsList facts={tierFacts} loading={tierLoading} />
        </div>
        <div className="nt-manifest__deps">
          <MetricTable
            table={manifest.dependencies}
            showTitle
            caption="Package versions recorded when this run was computed."
            dense
            emptyText="The manifest lists no dependency versions."
          />
        </div>
      </div>
      <Disclosure summary="Full manifest (JSON)" variant="inline">
        <ManifestText url={exportFile.url} />
      </Disclosure>
    </Section>
  );
}
