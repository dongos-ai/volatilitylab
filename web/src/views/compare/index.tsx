/**
 * Compare tickers (#/compare): up to 10 tickers analysed with the same settings, one after
 * another, then compared side by side. Works without an active analysis.
 *
 * - Input: chips + the shared ticker search (any stock or ETF by name or symbol, built-in matches
 *   at once and online matches after a pause) + typed or pasted lists (checked with
 *   /api/tickers/validate, never rewritten, de-duplicated, at most 10), quick-add groups, the
 *   forecast period preset, the data source and "Compare". The rest of the settings come from the
 *   research setup (CompareViewProps.settings).
 * - Any stock or ETF: each row shows its analysis tier and its last close in the listing's own
 *   currency; a note above the results names the short-history and basic rows (a basic row has no
 *   model: simple estimates, no range, regime or evidence).
 * - Running: POST /api/watchlist, then the batch is followed over SSE (polling fallback) with an
 *   overall progress bar, per-row status and a polite live region.
 * - Results: sortable table (cards on narrow screens), each row opens its full analysis
 *   (openRun activates the run and shows Overview). Returning to the view shows the running or
 *   latest comparison (GET /api/watchlist); #/compare?batch=<id> shows a given one.
 *
 * Decision support only: sizes of moves, never direction or instructions. Synthetic rows are
 * labelled on every row because the run banner is not shown on this route.
 */
import { useEffect, useId, useMemo, useReducer, useRef, useState } from "react";
import { toMessage } from "../../api/client";
import type { FormInputs, Message } from "../../api/types";
import { invalidateWatchlistIndex, submitWatchlist, useWatchlistBatch, useWatchlistIndex, watchlistRequest } from "../../api/watchlist";
import { Callout, Detail, HelpTip, Icon, ProvenanceMark, Section, SegmentedControl, Skeleton, useViewMode } from "../../components";
import { fmtDateTimeUtc } from "../../lib/format";
import { HORIZON_PRESETS, TRADING_DAYS_NOTE, presetLabel, type PresetHorizon } from "../../lib/presets";
import { readStorage, writeStorage } from "../../lib/storage";
import { MAX_WATCHLIST, isBatchTerminal } from "../../lib/watchlist";
import type { CompareViewProps } from "../../shell/viewTypes";
import { BatchProgress, RecentBatches } from "./BatchStatus";
import { COLUMN_HELP, EMPTY_RESULTS, FRAMING, INTRO, LOST_TEXT, QUICK_ADD_NOTE, RESULT_CAVEATS, SOURCE_NOTES, TIER_NOTE_TITLE } from "./compareCopy";
import {
  COMPARE_DRAFT_KEY,
  EMPTY_DRAFT,
  QUICK_ADD_GROUPS,
  batchHeadline,
  batchMetaText,
  compareBlockReason,
  compareButtonLabel,
  dataSourceLabel,
  draftTickers,
  findBatch,
  groupIncluded,
  invalidTickers,
  knownBatches,
  liveStatusText,
  parseStoredDraft,
  pendingName,
  pickBatchId,
  sortOption,
  splitServerErrors,
  templateSummary,
  tickerDraftReducer,
  tierNote,
  type SortState,
  type TickerDraft,
  type TickerDraftAction,
} from "./compareModel";
import { Results } from "./Results";
import { TickerListInput } from "./TickerListInput";
import { useTickerChecks } from "./useTickerChecks";
import "./compare.css";

type Mode = FormInputs["mode"];

function initialDraft(): { draft: TickerDraft; horizon: PresetHorizon | null; mode: Mode | null } {
  const stored = parseStoredDraft(readStorage(COMPARE_DRAFT_KEY));
  return { draft: { ...EMPTY_DRAFT, tickers: stored.tickers }, horizon: stored.horizon, mode: stored.mode };
}

const reducer = (state: TickerDraft, action: TickerDraftAction): TickerDraft => tickerDraftReducer(state, action);

export default function CompareView({ meta, settings, activeRunId, params, navigate, openRun, busy }: CompareViewProps) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const ids = { tickers: `cmp-tickers-${uid}`, note: `cmp-note-${uid}`, results: `cmp-results-${uid}`, message: `cmp-tickers-${uid}-message` };
  const { detailed } = useViewMode();

  // ---- the form -----------------------------------------------------------------------
  const [initial] = useState(initialDraft);
  const [draft, dispatch] = useReducer(reducer, initial.draft);
  const [horizon, setHorizon] = useState<PresetHorizon>(initial.horizon ?? settings.horizon);
  const [mode, setMode] = useState<Mode>(initial.mode ?? settings.mode);
  const [submitting, setSubmitting] = useState(false);
  const [formMessage, setFormMessage] = useState<Message | null>(null);
  const [serverTickerErrors, setServerTickerErrors] = useState<{ symbol: string; text: string }[]>([]);
  const [sort, setSort] = useState<SortState>(null);
  const checks = useTickerChecks(draft.tickers, meta.options.tickers);
  const resultsHeading = useRef<HTMLDivElement>(null);
  const prefilled = useRef(initial.draft.tickers.length > 0);

  useEffect(() => {
    writeStorage(COMPARE_DRAFT_KEY, { tickers: draft.tickers, horizon, mode });
  }, [draft.tickers, horizon, mode]);

  // A server error about a symbol disappears once that symbol is removed.
  useEffect(() => {
    setServerTickerErrors((errors) => {
      const kept = errors.filter((e) => draft.tickers.includes(e.symbol));
      return kept.length === errors.length ? errors : kept;
    });
  }, [draft.tickers]);

  // ---- the comparison shown -----------------------------------------------------------
  const index = useWatchlistIndex();
  useEffect(() => {
    invalidateWatchlistIndex(); // returning to the view: ask again what ran meanwhile
  }, []);
  const requested = params.batch ?? null;
  const selectedId = pickBatchId(requested, index.data);
  const followed = useWatchlistBatch(selectedId);
  const indexActive = index.data?.active && !isBatchTerminal(index.data.active) ? index.data.active.batch_id : null;
  const other = useWatchlistBatch(indexActive !== null && indexActive !== selectedId ? indexActive : null);
  const batch = followed.batch ?? (followed.lost ? null : findBatch(index.data, selectedId));
  const selectedRunning = batch !== null && !isBatchTerminal(batch) && !followed.lost;
  const otherRunning = indexActive !== null && indexActive !== selectedId && !other.lost && (other.batch === null || !isBatchTerminal(other.batch));
  const batchRunning = selectedRunning || otherRunning;
  const batches = knownBatches(index.data);
  // Rows analysed as a short-history or basic analysis are named once above the results.
  const shorterNote = batch ? tierNote(batch.rows) : null;

  // First visit with an empty list: start from the comparison on screen (easy to rerun or edit).
  useEffect(() => {
    if (prefilled.current || !batch || draft.tickers.length > 0 || draft.text !== "") return;
    prefilled.current = true;
    dispatch({ type: "set", tickers: batch.rows.map((r) => r.ticker), silent: true });
    if (initial.horizon === null && (batch.horizon === 5 || batch.horizon === 20)) setHorizon(batch.horizon);
    if (initial.mode === null) setMode(batch.mode);
  }, [batch, draft.tickers.length, draft.text, initial.horizon, initial.mode]);

  // Simple mode hides the Detailed-only column: drop a sort on it.
  const effectiveSort: SortState = sort && !detailed && sortOption(sort.key).detailedOnly ? null : sort;

  // ---- starting a comparison ------------------------------------------------------------
  const pendingTickers = draftTickers(draft);
  const invalid = invalidTickers(pendingTickers, checks).map((x) => x.symbol);
  const lockReason = compareBlockReason({ tickers: 1, invalid: [], busy, batchRunning, submitting });
  const locked = lockReason !== null;

  const showBatch = (batchId: string): void => navigate("compare", { batch: batchId }, { replace: true });

  /** Focus the ticker input once the new message has rendered (its aria-describedby then includes it). */
  const focusTickersAfterRender = (): void => {
    setTimeout(() => document.getElementById(ids.tickers)?.focus(), 0);
  };

  const start = async (): Promise<void> => {
    if (locked) return;
    const tickers = draftTickers(draft);
    // Text that looks like a company name ("toyota motor") stays in the field: never split into symbols.
    const name = pendingName(draft);
    if (name === null) dispatch({ type: "commit" });
    const reason = compareBlockReason({
      tickers: tickers.length,
      invalid: invalidTickers(tickers, checks).map((x) => x.symbol),
      busy,
      batchRunning,
      submitting,
      pendingName: name,
    });
    if (reason) {
      setFormMessage({ kind: "warning", title: "Nothing was started", text: reason });
      focusTickersAfterRender();
      return;
    }
    setFormMessage(null);
    setServerTickerErrors([]);
    setSubmitting(true);
    try {
      const inputs: FormInputs = { ...settings, mode };
      const { body } = await submitWatchlist(watchlistRequest(tickers, inputs, horizon));
      if (body.status === "queued" && body.batch_id) {
        invalidateWatchlistIndex();
        showBatch(body.batch_id);
        setTimeout(() => resultsHeading.current?.focus(), 0);
      } else if (body.status === "busy") {
        invalidateWatchlistIndex();
        if (body.batch_id) showBatch(body.batch_id);
        setFormMessage({
          kind: "info",
          title: body.batch_id ? "Another comparison is already running" : "An analysis is already running",
          text:
            (body.errors ?? []).join(" ") ||
            "The server runs one analysis or comparison at a time. Nothing new was started; try again when it has finished.",
        });
      } else {
        const { byTicker, general } = splitServerErrors(body.errors ?? [], tickers);
        setServerTickerErrors(byTicker);
        setFormMessage({
          kind: "error",
          title: "Nothing was started: please check the list",
          text:
            byTicker.length > 0
              ? `${byTicker.length === 1 ? "One ticker is" : `${byTicker.length} tickers are`} not valid; see the list above.`
              : "The server did not accept these settings.",
          extra: general.length > 0 ? [...general, "Settings other than the tickers, period and data source come from the research setup (More settings)."] : [],
        });
        focusTickersAfterRender();
      }
    } catch (error) {
      setFormMessage(toMessage(error, "The comparison could not be started"));
    } finally {
      setSubmitting(false);
    }
  };

  const reuse = (): void => {
    if (!batch) return;
    dispatch({ type: "set", tickers: batch.rows.map((r) => r.ticker) });
    if (batch.horizon === 5 || batch.horizon === 20) setHorizon(batch.horizon);
    setMode(batch.mode);
    const input = document.getElementById(ids.tickers);
    input?.focus();
  };

  const modelLabel = useMemo(() => meta.options.models.find((m) => m.value === settings.model)?.label ?? null, [meta, settings.model]);
  const n = pendingTickers.length;
  const what = `${n === 0 ? "No tickers yet" : `${n} of ${MAX_WATCHLIST} tickers`} · ${presetLabel(horizon)} · ${dataSourceLabel(mode)}`;

  return (
    <div className="view cmp">
      <Section title="Compare tickers" subtitle={INTRO} className="cmp-setup">
        <p className="cmp-framing">
          <Icon name="info" size={16} />
          <span>{FRAMING}</span>
        </p>

        {busy ? (
          <Callout kind="info" title="An analysis is running">
            The server runs one analysis at a time. You can prepare the list now; Compare unlocks when the analysis in the research setup
            has finished.
          </Callout>
        ) : null}

        <div className="cmp-form">
          <TickerListInput
            id={ids.tickers}
            draft={draft}
            dispatch={dispatch}
            checks={checks}
            serverErrors={serverTickerErrors}
            messageId={formMessage ? ids.message : undefined}
            builtin={meta.options.tickers}
          />

          <div className="cmp-quick" role="group" aria-labelledby={`${ids.tickers}-quick`}>
            <span id={`${ids.tickers}-quick`} className="cmp-quick__label">
              Quick add
            </span>
            <ul className="cmp-quick__list">
              {QUICK_ADD_GROUPS.map((group) => {
                const included = groupIncluded(group, draft.tickers);
                return (
                  <li key={group.id}>
                    {/* aria-disabled (not disabled) keeps keyboard focus on the button once its group is in the list. */}
                    <button
                      type="button"
                      className="chip cmp-quick__chip"
                      aria-disabled={included || undefined}
                      onClick={() => {
                        if (!included) dispatch({ type: "add", symbols: group.tickers });
                      }}
                    >
                      <Icon name={included ? "check" : "chevron-right"} size={14} />
                      <span className="cmp-quick__name">{group.label}</span>
                      <span className="cmp-quick__symbols">{group.tickers.join(" ")}</span>
                      {included ? <span className="visually-hidden"> (already in the list)</span> : null}
                    </button>
                  </li>
                );
              })}
              {draft.tickers.length > 0 ? (
                <li>
                  <button
                    type="button"
                    className="btn btn--quiet btn--sm"
                    onClick={() => {
                      dispatch({ type: "clear" });
                      // This button unmounts with the list: keep focus in the form, on the ticker input.
                      document.getElementById(ids.tickers)?.focus();
                    }}
                  >
                    Clear the list
                  </button>
                </li>
              ) : null}
            </ul>
            <p className="field__hint">{QUICK_ADD_NOTE}</p>
          </div>

          <div className="cmp-choices">
            <SegmentedControl<PresetHorizon>
              label="Forecast period"
              labelAddon={<HelpTip text={TRADING_DAYS_NOTE} label="Forecast period" />}
              value={horizon}
              options={HORIZON_PRESETS.map((p) => ({ value: p.horizon, label: p.label }))}
              onChange={setHorizon}
              name={`cmp-horizon-${uid}`}
            />
            <SegmentedControl<Mode>
              label="Data source"
              value={mode}
              options={[
                { value: "market", label: "Market data" },
                { value: "synthetic", label: "Offline demo (synthetic)" },
              ]}
              onChange={setMode}
              name={`cmp-mode-${uid}`}
            />
          </div>
          <p className="quick__source cmp-source">
            <ProvenanceMark kind={mode === "synthetic" ? "simulated" : "observed"} label={mode === "synthetic" ? "Synthetic demo data" : "Market data"} />
            <span>{SOURCE_NOTES[mode]}</span>
          </p>

          <div className="cmp-actions">
            <button
              type="button"
              className="btn btn--primary btn--lg"
              disabled={locked}
              aria-describedby={ids.note}
              onClick={() => void start()}
            >
              <Icon name="play" />
              {submitting ? "Starting…" : compareButtonLabel(n)}
            </button>
            <div id={ids.note} className="cmp-actions__note">
              <p className="cmp-actions__what">{what}</p>
              <p>{templateSummary(settings, modelLabel)}</p>
              {lockReason && !submitting && !busy ? (
                <p className="cmp-actions__lock">
                  <Icon name="clock" size={14} />
                  <span>{lockReason}</span>
                </p>
              ) : null}
              {!locked && invalid.length > 0 ? (
                <p className="cmp-actions__lock cmp-actions__lock--error">
                  <Icon name="error" size={14} />
                  <span>{compareBlockReason({ tickers: n, invalid, busy: false, batchRunning: false, submitting: false })}</span>
                </p>
              ) : null}
            </div>
          </div>
          {/* Always mounted, so a refusal or error is announced; the ticker input also points at it. */}
          <div
            id={ids.message}
            role={formMessage?.kind === "error" ? "alert" : "status"}
            aria-live={formMessage?.kind === "error" ? "assertive" : "polite"}
            aria-atomic="true"
          >
            {formMessage ? <Callout message={formMessage} className="cmp-message" /> : null}
          </div>
        </div>
      </Section>

      <section className="section section--l2 cmp-results-section" aria-labelledby={`${ids.results}-title`}>
        <div className="section__head">
          <div className="section__titles" ref={resultsHeading} tabIndex={-1}>
            <h2 id={`${ids.results}-title`} className="section__title">
              Results
            </h2>
            {batch ? <p className="section__subtitle">{batchMetaText(batch)}</p> : null}
          </div>
          {batch && isBatchTerminal(batch) ? (
            <div className="section__actions">
              <button type="button" className="btn btn--secondary btn--sm" onClick={reuse}>
                Reuse this list
              </button>
            </div>
          ) : null}
        </div>
        <div className="section__body">
          {/* Always mounted, so changes are announced (running -> finished included). */}
          <p className="visually-hidden" aria-live="polite">
            {batch ? liveStatusText(batch) : ""}
          </p>

          {followed.lost ? (
            <Callout kind="warning" title="This comparison is no longer available">
              <p>{LOST_TEXT}</p>
              <button type="button" className="btn btn--secondary btn--sm" onClick={() => navigate("compare", {}, { replace: true })}>
                Show the latest comparison
              </button>
            </Callout>
          ) : null}

          {!batch && followed.error && !followed.lost ? (
            <Callout kind="warning" title="The comparison could not be loaded yet">
              The server cannot be reached right now. The page keeps trying; a comparison continues on the server meanwhile.
            </Callout>
          ) : null}

          {otherRunning && indexActive ? (
            <Callout kind="info" title="Another comparison is running">
              <p>
                {other.batch ? `${batchHeadline(other.batch)}.` : "A comparison started elsewhere is still running."}{" "}
                <button type="button" className="link-button" onClick={() => showBatch(indexActive)}>
                  Show it
                </button>
              </p>
            </Callout>
          ) : null}

          {batch ? (
            <>
              <BatchProgress batch={batch} transport={followed.transport} connectionError={Boolean(followed.error)} />
              {batch.mode === "synthetic" ? (
                <Callout kind="warning" title="Synthetic demo data">
                  Every row uses simulated prices. The numbers show how the tool works and say nothing about the real tickers.
                </Callout>
              ) : null}
              {shorterNote ? (
                <Callout kind="info" title={TIER_NOTE_TITLE}>
                  {shorterNote}
                </Callout>
              ) : null}
              <Results batch={batch} sort={effectiveSort} onSort={setSort} detailed={detailed} activeRunId={activeRunId} openRun={openRun} />
              <details className="disclosure disclosure--inline cmp-columns">
                <summary className="disclosure__summary">
                  <Icon name="chevron-right" className="disclosure__chevron" />
                  <span className="disclosure__label">What each column means</span>
                </summary>
                <dl className="disclosure__body cmp-columns__list">
                  <div>
                    <dt>Analysis tier (under each ticker)</dt>
                    <dd>{COLUMN_HELP.tier}</dd>
                  </div>
                  <div>
                    <dt>Forecast volatility</dt>
                    <dd>{COLUMN_HELP.forecast_vol}</dd>
                  </div>
                  <div>
                    <dt>Vs own history</dt>
                    <dd>{COLUMN_HELP.history}</dd>
                  </div>
                  <div>
                    <dt>Typical move</dt>
                    <dd>{COLUMN_HELP.move}</dd>
                  </div>
                  <div>
                    <dt>Market regime</dt>
                    <dd>{COLUMN_HELP.regime}</dd>
                  </div>
                  <div>
                    <dt>Evidence</dt>
                    <dd>{COLUMN_HELP.evidence}</dd>
                  </div>
                  <div>
                    <dt>Last close</dt>
                    <dd>{COLUMN_HELP.last_close}</dd>
                  </div>
                </dl>
              </details>
              <ul className="cmp-caveats" aria-label="Caveats">
                {RESULT_CAVEATS.map((c) => (
                  <li key={c}>
                    <Icon name="warning" size={14} />
                    <span>{c}</span>
                  </li>
                ))}
              </ul>
              <Detail label="Run details" summary="Detailed mode adds each ticker's volatility over the last 20 trading days and the run identifiers.">
                <div className="cmp-runs">
                  <h3 className="cmp-runs__title">Run details</h3>
                  <p className="cmp-runs__lead">
                    Comparison {batch.batch_id}, started {fmtDateTimeUtc(batch.created_at)}
                    {batch.finished_at ? `, finished ${fmtDateTimeUtc(batch.finished_at)}` : ""}. Server message: {batch.message}
                  </p>
                  <ul className="cmp-runs__list">
                    {batch.rows.map((row) => (
                      <li key={row.ticker}>
                        <strong>{row.ticker}</strong>: {row.run_id ? <code className="md-code">{row.run_id}</code> : "no run"}
                        {row.status === "failed" && row.error ? ` (failed: ${row.error.split("\n")[0]})` : ""}
                      </li>
                    ))}
                  </ul>
                </div>
              </Detail>
            </>
          ) : !followed.lost && (index.loading || selectedId !== null) ? (
            <Skeleton height={160} radius="md" label={selectedId !== null ? "Loading the comparison" : "Loading the latest comparison"} />
          ) : !followed.lost ? (
            <p className="cmp-empty">{EMPTY_RESULTS}</p>
          ) : null}

          {index.status === "error" && !batch ? (
            <Callout kind="warning" title="Earlier comparisons could not be loaded">
              You can still start a new comparison.
            </Callout>
          ) : null}

          <RecentBatches batches={batches} selectedId={selectedId} onSelect={showBatch} />
        </div>
      </section>
    </div>
  );
}
