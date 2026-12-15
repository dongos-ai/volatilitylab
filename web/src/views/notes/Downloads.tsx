/**
 * Every export of the run as a download link (server file name, file type and the server's one
 * line on what it contains, ExportFile.description), with the ZIP bundle first. No file sizes:
 * the files are generated when requested.
 *
 * The list is exactly what this analysis has (the server's list equals the ZIP bundle): a basic
 * analysis has its simple-estimate and price files plus the configuration, manifest and report;
 * a short-history analysis may lack the backtest files. What is missing is named with the plain
 * reason (the manifest's `not_included`, else a built-in sentence), never silently left out.
 */
import type { AnalysisTier, ExportFile } from "../../api/types";
import { ExportLink, Icon, ProvenanceMark, Section, mediaTypeLabel } from "../../components";
import { missingExports } from "../common/tierText";

/** "Model metrics (CSV)" -> "Model metrics" when the link already shows the CSV type. */
function withoutTypeSuffix(file: ExportFile): ExportFile {
  const suffix = ` (${mediaTypeLabel(file.media_type)})`;
  return file.label.endsWith(suffix) ? { ...file, label: file.label.slice(0, -suffix.length) } : file;
}

interface Group {
  id: string;
  title: string;
  simulated: boolean;
  test: (name: string) => boolean;
}

const GROUPS: Group[] = [
  {
    id: "forecasts",
    title: "Forecasts and evaluation",
    simulated: false,
    test: (n) => n.startsWith("predictions_") || ["latest_forecast", "gjr_holdout", "metrics", "per_fold", "per_year"].includes(n),
  },
  {
    id: "basic",
    title: "Simple estimates and price history (basic analysis)",
    simulated: false,
    test: (n) => ["basic_analysis", "basic_summary", "price_summary"].includes(n),
  },
  { id: "backtest", title: "Backtest", simulated: true, test: (n) => n.startsWith("backtest_") },
  { id: "repro", title: "Configuration, manifest and report", simulated: false, test: (n) => ["config", "manifest", "report"].includes(n) },
];

export interface DownloadsProps {
  id: string;
  exports: ExportFile[];
  bundle: ExportFile;
  isSynthetic: boolean;
  /** The run's analysis tier (a full analysis has every file). */
  tier?: AnalysisTier;
  /** The manifest's `not_included` (component -> plain reason), when it was loaded. */
  notIncluded?: Readonly<Record<string, string>> | null;
}

export function Downloads({ id, exports, bundle, isSynthetic, tier = "full", notIncluded = null }: DownloadsProps) {
  const missing = missingExports(
    tier,
    exports.map((f) => f.name),
    notIncluded,
  );
  const grouped = GROUPS.map((g) => ({ ...g, files: exports.filter((f) => g.test(f.name)) }));
  const known = new Set(grouped.flatMap((g) => g.files.map((f) => f.name)));
  const other = exports.filter((f) => !known.has(f.name));
  const groups = [...grouped, { id: "other", title: "Other files", simulated: false, test: () => true, files: other }].filter(
    (g) => g.files.length > 0,
  );

  return (
    <Section id={id} title="Downloads" subtitle="Every export of this run. Each file is generated on the server when you download it.">
      {isSynthetic ? (
        <p className="nt-synthetic-note">
          <ProvenanceMark kind="simulated" />
          <span>
            This run uses synthetic demo data. Every file says so: file names start with <code>SYNTHETIC_DEMO_DATA_</code>, CSV files
            begin with a <code>SYNTHETIC DEMO DATA</code> line and JSON files carry the data mode <code>SYNTHETIC DEMO DATA</code>.
          </span>
        </p>
      ) : null}

      <div className="nt-bundle">
        <ExportLink file={bundle} />
      </div>

      <div className="nt-export-groups">
        {groups.map((g) => (
          <div key={g.id} className="nt-export-group">
            <h3 className="vw-subhead">
              {g.title}
              {g.simulated ? (
                <>
                  {" "}
                  <ProvenanceMark kind="simulated" />
                </>
              ) : null}
            </h3>
            <ul className="nt-exports" role="list">
              {g.files.map((f) => (
                <li key={f.name}>
                  <ExportLink file={withoutTypeSuffix(f)} />
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>

      {missing.length > 0 ? (
        <div className="nt-missing">
          <h3 className="vw-subhead">Not in this analysis</h3>
          <ul className="nt-missing__list" role="list">
            {missing.map((m) => (
              <li key={m.group} className="nt-missing__item">
                <Icon name="unavailable" size={16} className="nt-missing__icon" />
                <span>
                  <strong>{m.label}:</strong> {m.reason}
                </span>
              </li>
            ))}
          </ul>
          <p className="nt-footnote">The ZIP bundle’s README.txt also lists what is not included, and why.</p>
        </div>
      ) : null}
    </Section>
  );
}
