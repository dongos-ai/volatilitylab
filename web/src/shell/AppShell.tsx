/**
 * Layout. Desktop (>= 768 px): a sticky, scrollable research-setup rail on the left and the main
 * column on the right. Phones: one column, the setup opens as a bottom sheet from a floating
 * "Research setup" button (the sheet opens on the quick block), and the view nav scrolls sideways.
 *
 * Main column order: disclaimers -> synthetic banner -> header (with the Simple / Detailed switch)
 * -> status strip -> progress and messages -> view nav -> view (depth crossfade between views) ->
 * footer. The synthetic banner and status strip describe the active run, so the compare view,
 * which spans many tickers and labels each row itself, does not show them.
 *
 * Routes: the six run views need an active run (without one, #/overview shows the quick start);
 * both fixed studies and #/compare work with or without one. A run view the analysis tier has no content for
 * (RunHeader.available_views, e.g. Forecasts in a basic analysis) is disabled in the nav, and a
 * direct link to it shows an explanatory panel (UnavailableView), never an error.
 */
import { Suspense, lazy, useEffect, useRef, useState, type ReactNode } from "react";
import { Callout, MessageList } from "../components/Callout";
import { Disclosure } from "../components/Disclosure";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { ErrorPanel } from "../components/ErrorPanel";
import { Icon } from "../components/Icon";
import { ProvenanceLegend } from "../components/ProvenanceMark";
import { DESKTOP_QUERY, useMediaQuery } from "../lib/useMediaQuery";
import { useRoute, type Navigate } from "../lib/useRoute";
import { isRunView, viewLabel, type RunViewId, type ViewId } from "../lib/routes";
import { runLabel } from "../lib/runLabel";
import { APP_NAME, documentTitle } from "../lib/brand";
import { isRunViewAvailable } from "../lib/tier";
import type { FieldName } from "../lib/validation";
import { ViewTransition } from "../motion";
import { useAppState } from "../state/AppState";
import { useResearchForm } from "../state/ResearchForm";
import type { DisplaySettings, FormInputs, Meta, RunHeader } from "../api/types";
import { ApiRequestError } from "../api/client";
import { AppHeader, DisclaimerBar, StatusStrip, SyntheticBanner } from "./Chrome";
import { BottomSheet } from "./BottomSheet";
import { ControlRail, DisplayPanel } from "./ControlRail";
import { EvidenceModeNotice } from "./EvidenceModeNotice";
import { PROGRESS_PANEL_ID, ProgressPanel, ViewSkeleton } from "./StateViews";
import { QuickStart } from "./QuickStart";
import { UnavailableView } from "./UnavailableView";
import { ViewNav } from "./ViewNav";
import { CompareView, VIEW_COMPONENTS } from "./viewRegistry";

const IntradayStudy = lazy(() => import("../views/intraday/index"));
const IndustryStudy = lazy(() => import("../views/industry/index"));
const Gallery = lazy(() => import("../dev/Gallery"));

interface OutletProps {
  viewId: RunViewId;
  runId: string;
  header: RunHeader;
  meta: Meta;
  display: DisplaySettings;
  params: Record<string, string>;
  navigate: Navigate;
}

function ViewOutlet({ viewId, runId, header, meta, display, params, navigate }: OutletProps) {
  const View = VIEW_COMPONENTS[viewId];
  const label = viewLabel(viewId);
  return (
    <div className="view-outlet">
      <p className="visually-hidden" aria-live="polite">
        {label} view
      </p>
      <ViewTransition viewKey={`${viewId}:${runId}`}>
        <ErrorBoundary
          resetKey={`${viewId}:${runId}`}
          fallback={(error, reset) => (
            <ErrorPanel error={error} title={`The ${label} view could not be shown`} onRetry={reset}>
              The other views are unaffected and the stored results were not changed.
            </ErrorPanel>
          )}
        >
          <Suspense fallback={<ViewSkeleton label={`Loading the ${label} view`} />}>
            <View runId={runId} header={header} meta={meta} display={display} params={params} navigate={navigate} viewId={viewId} />
          </Suspense>
        </ErrorBoundary>
      </ViewTransition>
    </div>
  );
}

interface CompareOutletProps {
  meta: Meta;
  settings: FormInputs;
  activeRunId: string | null;
  header: RunHeader | null;
  display: DisplaySettings;
  params: Record<string, string>;
  navigate: Navigate;
  openRun: (runId: string) => void;
  busy: boolean;
}

function CompareOutlet(props: CompareOutletProps) {
  const label = viewLabel("compare");
  return (
    <div className="view-outlet">
      <p className="visually-hidden" aria-live="polite">
        {label} view
      </p>
      <ViewTransition viewKey="compare">
        <ErrorBoundary
          resetKey="compare"
          fallback={(error, reset) => (
            <ErrorPanel error={error} title={`The ${label} view could not be shown`} onRetry={reset}>
              The other views are unaffected and the stored results were not changed.
            </ErrorPanel>
          )}
        >
          <Suspense fallback={<ViewSkeleton label={`Loading the ${label} view`} />}>
            <CompareView {...props} />
          </Suspense>
        </ErrorBoundary>
      </ViewTransition>
    </div>
  );
}

function ServerUnavailable({ error, onRetry }: { error: unknown; onRetry: () => void }) {
  return (
    <ErrorPanel error={error} title="The research server is not reachable" onRetry={onRetry} retryLabel="Try to connect again">
      <p>The research server is not answering. Try again in a minute.</p>
      <p>
        If you run {APP_NAME} yourself: start it from the project folder with <code className="md-code">python -m src.api</code>,
        then try again. In development, also run <code className="md-code">npm run dev</code> in <code className="md-code">web/</code>.
      </p>
    </ErrorPanel>
  );
}

/** Keyboard focus fell back to the page (the focused control was removed or nothing is focused). */
function focusLost(): boolean {
  const active = document.activeElement;
  return !active || active === document.body || !active.isConnected;
}

export function AppShell() {
  const app = useAppState();
  const form = useResearchForm();
  const [route, navigate] = useRoute();
  const desktop = useMediaQuery(DESKTOP_QUERY);
  const [sheetOpen, setSheetOpen] = useState(false);
  const setupButton = useRef<HTMLButtonElement>(null);
  const navAnchor = useRef<HTMLDivElement>(null);
  const firstRoute = useRef(true);

  const meta = app.meta.data;
  const header = app.header.data && app.header.data.run_id === app.activeRunId ? app.header.data : undefined;
  const viewId: ViewId = route.id === "gallery" ? "overview" : route.id;
  const onCompare = viewId === "compare";

  // Switching views: bring the nav to the top of the screen if the page was scrolled past it.
  useEffect(() => {
    if (firstRoute.current) {
      firstRoute.current = false;
      return;
    }
    const anchor = navAnchor.current;
    if (!anchor) return;
    const top = anchor.getBoundingClientRect().top + window.scrollY;
    if (window.scrollY > top) window.scrollTo({ top, behavior: "auto" });
  }, [route.id]);

  // Focus never falls back to the top of the page when the control that was used unmounts:
  // starting a run from the quick start (the quick start is replaced by the progress panel),
  // the end of that run (the panel is replaced by the results), and switching views or runs
  // (e.g. "Open full analysis" in Compare, "Open this run" in the notes).
  const wasRunning = useRef(app.running);
  useEffect(() => {
    const started = app.running && !wasRunning.current;
    const ended = !app.running && wasRunning.current;
    wasRunning.current = app.running;
    if (!started && !ended) return;
    const timer = setTimeout(() => {
      if (!focusLost()) return;
      if (started) document.getElementById(PROGRESS_PANEL_ID)?.focus();
      else document.getElementById("main")?.focus({ preventScroll: true });
    }, 0);
    return () => clearTimeout(timer);
  }, [app.running]);

  const shownRunId = header?.run_id ?? null;
  const lastShown = useRef<{ view: ViewId; run: string | null } | null>(null);
  useEffect(() => {
    const prev = lastShown.current;
    lastShown.current = { view: viewId, run: shownRunId };
    if (prev === null) return; // first render: nothing was used yet
    const switched = prev.view !== viewId || (prev.run !== null && shownRunId !== null && prev.run !== shownRunId);
    if (!switched) return;
    const timer = setTimeout(() => {
      if (focusLost()) document.getElementById("main")?.focus({ preventScroll: true });
    }, 0);
    return () => clearTimeout(timer);
  }, [viewId, shownRunId]);

  useEffect(() => {
    if (route.id === "gallery") document.title = documentTitle("Component gallery");
    else if (!isRunView(viewId)) document.title = documentTitle(viewLabel(viewId));
    else document.title = header ? documentTitle(viewLabel(viewId), header.status.ticker) : documentTitle();
  }, [header, viewId, route.id]);

  // This page reads only the bundled experiment. A ticker, API or network connection
  // is unnecessary, and a current run's labels must never appear beside these results.
  if (route.id === "industry" || route.id === "intraday") {
    const name = route.id;
    const Study = name === "industry" ? IndustryStudy : IntradayStudy;
    const studyStatus = (content: ReactNode) => (
      <main id="main" className="study-status" tabIndex={-1}>
        <header>
          <h1>{viewLabel(name)}</h1>
          <a href="#/overview">Return to the dashboard</a>
        </header>
        {content}
      </main>
    );
    return (
      <ErrorBoundary resetKey={name} fallback={(error, reset) => studyStatus(
        <ErrorPanel error={error} title={`The ${name} study could not be shown`} onRetry={reset} />,
      )}>
        <Suspense fallback={studyStatus(<ViewSkeleton label={`Loading the ${name} study`} />)}>
          <Study />
        </Suspense>
      </ErrorBoundary>
    );
  }

  if (route.id === "gallery") {
    return (
      <Suspense fallback={<ViewSkeleton label="Loading the component gallery" />}>
        <Gallery />
      </Suspense>
    );
  }

  const openSheet = (): void => setSheetOpen(true);

  // Full settings from the quick start: desktop opens "More settings" in the rail; phones open
  // the setup sheet with it open. A field request focuses that field once it is rendered.
  const openSettings = (field?: FieldName): void => {
    form.setMoreOpen(true);
    if (field) form.requestFocus({ kind: "field", field });
    if (!desktop) {
      openSheet();
      return;
    }
    if (!field) setTimeout(() => document.querySelector<HTMLElement>(".rail .rail-more > summary")?.focus(), 0);
  };

  // The pressed button unmounts with the compare view; the view-switch effect above then moves
  // focus to the main region, so it never falls back to the page.
  const openRun = (runId: string): void => {
    void app.openRun(runId);
    navigate("overview");
  };

  const nav = (hasRun: boolean) => (
    <>
      <div ref={navAnchor} className="view-nav-anchor" />
      <ViewNav
        current={hasRun || onCompare ? viewId : "overview"}
        synthetic={Boolean(header?.is_synthetic)}
        hasRun={hasRun}
        header={hasRun ? (header ?? null) : null}
      />
    </>
  );

  let content: ReactNode;
  if (app.meta.status === "error" && !meta) {
    content = <ServerUnavailable error={app.meta.error} onRetry={() => { app.meta.reload(); app.runs.reload(); }} />;
  } else if (!meta || (app.runs.loading && app.runs.data === undefined && app.activeRunId === null)) {
    content = <ViewSkeleton label="Connecting to the research server" />;
  } else if (onCompare) {
    content = (
      <>
        {nav(app.activeRunId !== null)}
        <CompareOutlet
          meta={meta}
          settings={form.values ?? meta.defaults}
          activeRunId={app.activeRunId}
          header={header ?? null}
          display={app.display}
          params={route.params}
          navigate={navigate}
          openRun={openRun}
          busy={app.running || app.submitting}
        />
      </>
    );
  } else if (app.activeRunId === null) {
    content = app.running ? null : (
      <>
        {nav(false)}
        <QuickStart onOpenSettings={openSettings} />
      </>
    );
  } else if (app.header.status === "error" && !header) {
    const gone = app.header.error instanceof ApiRequestError && app.header.error.status === 404;
    content = (
      <ErrorPanel
        error={app.header.error}
        title={
          gone
            ? `This analysis (${runLabel(app.activeRunId)}) is no longer stored on the server`
            : `This analysis (${runLabel(app.activeRunId)}) could not be loaded`
        }
        onRetry={app.header.reload}
      >
        {gone ? (
          <p>Press Analyse in the research setup with the same settings to compute it again; the numbers will be identical.</p>
        ) : null}
      </ErrorPanel>
    );
  } else if (!header) {
    content = <ViewSkeleton label="Loading the run" />;
  } else {
    const runView: RunViewId = isRunView(viewId) ? viewId : "overview";
    content = (
      <>
        {nav(true)}
        {isRunViewAvailable(header, runView) ? (
          <ViewOutlet
            viewId={runView}
            runId={header.run_id}
            header={header}
            meta={meta}
            display={app.display}
            params={route.params}
            navigate={navigate}
          />
        ) : (
          <div className="view-outlet">
            <UnavailableView viewId={runView} header={header} />
          </div>
        )}
      </>
    );
  }

  const rail = (
    <>
      <ControlRail
        hideHeading={!desktop}
        onSubmitted={(outcome) => {
          if (!desktop && outcome !== "invalid" && outcome !== "error" && outcome !== "blocked") setSheetOpen(false);
        }}
      />
      <DisplayPanel meta={meta} />
    </>
  );

  return (
    <div className={`app${desktop ? " app--desktop" : " app--phone"}`}>
      <a className="skip-link" href="#main">
        Skip to the results
      </a>
      {desktop ? (
        <aside className="rail" aria-label="Research setup and display settings">
          {rail}
        </aside>
      ) : null}
      <div className="main-col">
        <DisclaimerBar disclaimers={meta?.disclaimers} />
        {header && !onCompare ? <SyntheticBanner header={header} /> : null}
        <AppHeader name={meta?.app.name ?? APP_NAME} version={meta?.app.version} />
        {header && !onCompare ? <StatusStrip header={header} /> : null}
        <main id="main" tabIndex={-1} className="main">
          {app.running ? (
            <ProgressPanel
              job={app.job.job}
              action={app.lastAction}
              previousRunId={app.activeRunId}
              polling={app.job.transport === "poll"}
              connectionError={Boolean(app.job.error)}
            />
          ) : null}
          <MessageList messages={app.messages} onDismiss={app.dismissMessages} />
          {app.runs.status === "error" && meta && app.activeRunId === null ? (
            <Callout kind="warning" title="The list of stored analyses could not be loaded">
              You can still start a new analysis.
            </Callout>
          ) : null}
          {content}
          <EvidenceModeNotice />
        </main>
        <footer className="app-footer">
          <Disclosure summary="How values are labelled" variant="inline">
            <ProvenanceLegend />
          </Disclosure>
          <p className="app-footer__text">
            {meta?.app.name ?? APP_NAME}
            {meta?.app.version ? ` ${meta.app.version}` : ""}. Research and education only; not investment advice. End-of-day data,
            never live prices.
          </p>
        </footer>
      </div>
      {!desktop ? (
        <>
          <button ref={setupButton} type="button" className="setup-fab" onClick={openSheet} aria-haspopup="dialog">
            <Icon name="sliders" />
            Research setup
            {app.running ? (
              <>
                <span className="setup-fab__dot" aria-hidden="true" />
                <span className="visually-hidden"> (a run is in progress)</span>
              </>
            ) : null}
          </button>
          <BottomSheet open={sheetOpen} onClose={() => setSheetOpen(false)} title="Research setup" returnFocusRef={setupButton}>
            {rail}
          </BottomSheet>
        </>
      ) : null}
    </div>
  );
}
