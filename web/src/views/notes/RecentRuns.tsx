/**
 * Recent runs: the results the server still holds in memory (a limited number, set on the server
 * with AQRT_MAX_CACHED_RESULTS; each can be opened) and the local SQLite experiment store (listed
 * for reference; older results cannot be opened). The store table's caption states the number.
 */
import { useMemo } from "react";
import type { CachedRun, Table } from "../../api/types";
import { Callout, Detail, Icon, MetricTable, ProvenanceMark, Section } from "../../components";
import { fmtDateTimeUtc, fmtInt } from "../../lib/format";
import { presetLabel } from "../../lib/presets";
import { softenAllCaps } from "../../lib/synthetic";
import { useAppState } from "../../state/AppState";
import { isNoModelLabel } from "../common/tierText";

function LoadedRun({ run, current, onOpen }: { run: CachedRun; current: boolean; onOpen: (id: string) => void }) {
  const synthetic = run.mode === "synthetic";
  return (
    <li className={`nt-loaded__item${current ? " is-current" : ""}`}>
      <div className="nt-loaded__main">
        <p className="nt-loaded__title">
          <strong>{run.ticker}</strong>
          <span>
            {isNoModelLabel(run.model_label)
              ? `simple estimates for the ${presetLabel(run.horizon).toLowerCase()} (basic analysis, no model)`
              : `forecasts for the ${presetLabel(run.horizon).toLowerCase()}, ${run.model_label}`}
          </span>
        </p>
        <p className="nt-loaded__meta">
          <ProvenanceMark kind={synthetic ? "simulated" : "observed"} label={synthetic ? "Synthetic demo data" : "Market data"} />
          <span>Computed {fmtDateTimeUtc(run.created_at)}</span>
        </p>
        <p className="nt-loaded__id">
          Run <code className="nt-hash">{run.run_id}</code>
        </p>
      </div>
      <div className="nt-loaded__action">
        {current ? (
          <span className="nt-loaded__current">
            <Icon name="check" />
            Shown in the views now
          </span>
        ) : (
          <button type="button" className="btn btn--secondary btn--sm" onClick={() => onOpen(run.run_id)}>
            Open this run
            <span className="visually-hidden">
              {" "}
              ({run.ticker}, {synthetic ? "synthetic demo data" : "market data"}, {presetLabel(run.horizon, true)})
            </span>
          </button>
        )}
      </div>
    </li>
  );
}

export interface RecentRunsProps {
  id: string;
  runId: string;
  table: Table;
}

/** The store's data-mode label ("SYNTHETIC DEMO DATA") in sentence case, as the views say it; values unchanged otherwise. */
function withReadableModes(table: Table): Table {
  if (!table.columns.some((c) => c.key === "data_mode")) return table;
  return {
    ...table,
    rows: table.rows.map((row) => (typeof row.data_mode === "string" ? { ...row, data_mode: softenAllCaps(row.data_mode) } : row)),
  };
}

export function RecentRuns({ id, runId, table }: RecentRunsProps) {
  const { runs, openRun } = useAppState();
  const history = useMemo(() => withReadableModes(table), [table]);
  const cached = runs.data?.cached ?? [];
  // Activates the run here and on the server (as a compare row does) and refreshes the run lists.
  const open = (next: string): void => {
    void openRun(next);
  };
  return (
    <Section
      id={id}
      title="Recent runs"
      provenance="out_of_sample"
      subtitle="Results still loaded on the server, then every run in the local experiment store, newest first. Final-test (holdout) scores were measured on data the model had not seen. The data mode column says whether a run used market or synthetic data."
    >
      <Callout kind="info" title="Only the most recent results stay loaded">
        The server keeps a limited number of recent results in memory. Only the runs under “Loaded on the server now” can be
        opened. Older runs stay listed in the experiment store (full evidence) for reference; their files stay in the artifacts
        directory, and running the same settings again recomputes them.
      </Callout>

      {cached.length > 0 ? (
        <div className="nt-loaded">
          <h3 className="vw-subhead">Loaded on the server now ({fmtInt(cached.length)}): these can be opened</h3>
          <ul className="nt-loaded__list" role="list">
            {cached.map((run) => (
              <LoadedRun key={run.run_id} run={run} current={run.run_id === runId} onOpen={open} />
            ))}
          </ul>
        </div>
      ) : null}

      <Detail label="Every run in the experiment store">
        <div className="nt-history">
          <h3 className="vw-subhead">Experiment store</h3>
          <MetricTable
            table={history}
            sortable
            dense
            maxHeight={440}
            highlightRow={(row) => row.run_id === runId}
            emptyText="No runs are recorded in the experiment store yet."
          />
          <p className="nt-footnote">
            The highlighted row is the run shown in the views now, <code className="nt-hash">{runId}</code>.
          </p>
        </div>
      </Detail>
    </Section>
  );
}
