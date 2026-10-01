/**
 * Chart: fetches a server-rendered Plotly figure for a ChartRef + display settings and renders it
 * with plotly.js (lazy-loaded once, own chunk, first drawn after the bundled fonts are ready).
 *
 * Title policy (no title is ever shown twice):
 * - the panel's HTML header is the title: the enclosing Section's heading (showHeader={false}, the
 *   usual case) or the Chart's own header (chart.title, chart.subtitle, provenance);
 * - the figure's own title and subtitle are moved into an HTML caption under that header, where
 *   long subtitles wrap, and blanked inside the plot (its top margin shrinks accordingly, except
 *   for the room a title-line badge annotation needs). Parts the header already shows are dropped.
 * - traces, axes, numbers and every annotation (the SYNTHETIC DEMO DATA watermark included) are
 *   untouched. Charts never animate: Plotly transitions are removed.
 *
 * The plot is a role="img" figure labelled with ChartRef.alt and described by the caption. Space is
 * reserved while loading. The mode bar is hidden on narrow panels (< 480 px) and reduced to
 * download / zoom / pan / reset elsewhere.
 */
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { chartUrl, type QueryParams } from "../api/client";
import { useChartFigure, type PlotlyFigure } from "../api/hooks";
import type { ChartRef, DisplaySettings } from "../api/types";
import { captionForPanel, prepareFigure as prepareFigureCore, type FigureCaption, type PreparedFigure } from "../lib/figure";
import { useDisplaySettings } from "../state/AppState";
import { chartTokens } from "../tokens";
import { ErrorPanel } from "./ErrorPanel";
import { ProvenanceMark } from "./ProvenanceMark";
import { Skeleton } from "./Skeleton";
import { NARROW_PANEL_PX, loadPlotly, plotlyConfigFor, type PlotlyApi } from "./plotly";

export interface ChartProps {
  runId: string;
  chart: ChartRef;
  /** Extra or overriding query parameters (e.g. { metric: "qlike" } from a selector). */
  params?: QueryParams;
  /** Display settings (default: the app's). Only the keys listed in chart.display are sent. */
  display?: DisplaySettings;
  /** Plot height in px (default: chart.height, then the figure's own height, then 380). */
  height?: number;
  headingLevel?: 3 | 4;
  /** Render the Chart's own HTML header: chart.title, chart.subtitle, provenance (default true). */
  showHeader?: boolean;
  /** Provenance label override (e.g. "Simulated" on synthetic runs). */
  provenanceLabel?: string;
  /** The chart shows synthetic demo data: the header's mark says so (see ProvenanceMark). */
  synthetic?: boolean;
  /** Controls at the right of the header (e.g. a metric selector). */
  actions?: ReactNode;
  /** Text under the plot (units, sampling, caveats). */
  note?: ReactNode;
  /**
   * Show the figure's own title/subtitle as an HTML caption under the panel header (default true).
   * false = the view explains the chart itself: the figure title is still removed from the plot,
   * and no caption is rendered.
   */
  showFigureCaption?: boolean;
  /**
   * The panel title shown above this chart when it is not the Chart's own header (e.g. the
   * Section title), so a figure title equal to it is not repeated. Default: read from the
   * enclosing <section>'s heading.
   */
  panelTitle?: string;
  /** Keep the Plotly title and subtitle inside the figure (no caption, no margin change). */
  keepFigureTitle?: boolean;
  /** Render this figure instead of fetching one (component gallery and tests only). */
  figure?: PlotlyFigure;
  className?: string;
}

/**
 * Copy of the figure prepared for a panel (sizing, no transitions, title moved to the caption
 * unless `keepTitle`). See lib/figure.ts.
 */
export function prepareFigure(figure: PlotlyFigure, height: number | null, keepTitle = false): PreparedFigure {
  return prepareFigureCore(figure, { height, defaultHeight: chartTokens.default_height, moveTitle: !keepTitle });
}

/** Text of a heading without its provenance mark (the mark's label is not part of the title). */
function headingText(heading: Element): string {
  let text = "";
  heading.childNodes.forEach((node) => {
    if (node.nodeType === Node.TEXT_NODE) text += node.textContent ?? "";
    else if (node instanceof Element && !node.classList.contains("prov") && !node.querySelector(".prov")) text += node.textContent ?? "";
  });
  return text.trim();
}

/** The title of the <section> that contains `el` (its aria-labelledby heading), if any. */
function enclosingSectionTitle(el: Element | null): string | null {
  const section = el?.closest("section[aria-labelledby]");
  const id = section?.getAttribute("aria-labelledby");
  if (!section || !id) return null;
  const heading = document.getElementById(id.split(" ")[0] ?? "");
  return heading ? headingText(heading) : null;
}

const EMPTY_CAPTION: FigureCaption = { title: null, lines: [] };

export function Chart({
  runId,
  chart,
  params,
  display,
  height,
  headingLevel = 3,
  showHeader = true,
  provenanceLabel,
  synthetic,
  actions,
  note,
  showFigureCaption = true,
  panelTitle,
  keepFigureTitle = false,
  figure: givenFigure,
  className,
}: ChartProps) {
  const appDisplay = useDisplaySettings();
  const url = chartUrl(runId, chart, display ?? appDisplay, params);
  const fetched = useChartFigure(givenFigure ? null : url);
  const figure = givenFigure
    ? { status: "success" as const, data: givenFigure, error: undefined, loading: false, reload: () => undefined }
    : fetched;
  const rootRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<HTMLDivElement>(null);
  const [plotly, setPlotly] = useState<PlotlyApi | null>(null);
  const [plotlyError, setPlotlyError] = useState<unknown>(null);
  const [plottedUrl, setPlottedUrl] = useState<string | null>(null);
  const [renderError, setRenderError] = useState<unknown>(null);
  const [narrow, setNarrow] = useState(false);
  const [sectionTitle, setSectionTitle] = useState<string | null>(null);
  const explicitHeight = height ?? chart.height ?? null;
  const reserved = explicitHeight ?? chartTokens.default_height;
  const Heading = headingLevel === 3 ? "h3" : "h4";
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const titleId = `chart-${chart.id}-${uid}`.replace(/[^a-zA-Z0-9_-]/g, "");
  const captionId = `${titleId}-caption`;

  const prepared = useMemo(
    () => (figure.data && figure.status === "success" ? prepareFigure(figure.data, explicitHeight, keepFigureTitle) : null),
    [figure.data, figure.status, explicitHeight, keepFigureTitle],
  );

  // Panel width and the enclosing section title, read synchronously before the first paint.
  useLayoutEffect(() => {
    const el = plotRef.current;
    if (el && el.clientWidth > 0) setNarrow(el.clientWidth < NARROW_PANEL_PX);
    if (panelTitle === undefined) setSectionTitle(enclosingSectionTitle(rootRef.current));
  }, [panelTitle, chart.id, url]);

  useEffect(() => {
    let alive = true;
    loadPlotly().then(
      (api) => alive && setPlotly(() => api),
      (error: unknown) => alive && setPlotlyError(error),
    );
    return () => {
      alive = false;
    };
  }, []);

  // Draw (Plotly.react diffs against the previous figure; no transitions are configured).
  useEffect(() => {
    const el = plotRef.current;
    if (!el || !plotly || !prepared) return;
    let cancelled = false;
    setRenderError(null);
    plotly
      .react(el, prepared.data, prepared.layout, plotlyConfigFor(narrow, `${chart.id}_${runId}`))
      .then(() => {
        if (!cancelled) setPlottedUrl(url);
      })
      .catch((error: unknown) => {
        if (!cancelled) setRenderError(error);
      });
    return () => {
      cancelled = true;
    };
  }, [plotly, prepared, url, chart.id, runId, narrow]);

  // Follow container size changes (rail toggles, window resizes, orientation changes).
  useEffect(() => {
    const el = plotRef.current;
    if (!el || !plotly || typeof ResizeObserver === "undefined") return;
    let frame = 0;
    let lastWidth = el.clientWidth;
    const ro = new ResizeObserver(() => {
      const width = el.clientWidth;
      if (width === lastWidth) return;
      lastWidth = width;
      if (width > 0) setNarrow(width < NARROW_PANEL_PX);
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        if (el.isConnected && el.childElementCount > 0) void plotly.Plots.resize(el);
      });
    });
    ro.observe(el);
    return () => {
      cancelAnimationFrame(frame);
      ro.disconnect();
    };
  }, [plotly]);

  useEffect(() => {
    const el = plotRef.current;
    return () => {
      if (el && plotly) plotly.purge(el);
    };
  }, [plotly]);

  const error = figure.status === "error" ? figure.error : (plotlyError ?? renderError);
  const nothingDrawn = plottedUrl === null;
  const updating = !nothingDrawn && plottedUrl !== url && !error;

  const caption =
    showFigureCaption && prepared
      ? captionForPanel(prepared.caption, {
          titles: showHeader ? [chart.title, panelTitle ?? sectionTitle] : [panelTitle ?? sectionTitle],
          subtitles: showHeader ? [chart.subtitle] : [],
        })
      : EMPTY_CAPTION;
  const hasCaption = caption.title !== null || caption.lines.length > 0;

  return (
    <div ref={rootRef} className={["chart", className].filter(Boolean).join(" ")} aria-busy={nothingDrawn && !error ? true : undefined}>
      {showHeader ? (
        <div className="chart__head">
          <div className="chart__titles">
            <Heading id={titleId} className="chart__title">
              {chart.title}
              {chart.provenance ? (
                <>
                  {" "}
                  <ProvenanceMark kind={chart.provenance} label={provenanceLabel} synthetic={synthetic} className="chart__prov" />
                </>
              ) : null}
            </Heading>
            {chart.subtitle ? <p className="chart__subtitle">{chart.subtitle}</p> : null}
          </div>
          {actions ? <div className="chart__actions">{actions}</div> : null}
        </div>
      ) : actions ? (
        <div className="chart__head chart__head--actions">
          <div className="chart__actions">{actions}</div>
        </div>
      ) : null}
      {hasCaption ? (
        <div id={captionId} className="chart__caption">
          {caption.title !== null ? <p className="chart__caption-title">{caption.title}</p> : null}
          {caption.lines.map((line, i) => (
            <p key={i} className="chart__caption-line">
              {line}
            </p>
          ))}
        </div>
      ) : null}
      {error ? (
        <ErrorPanel
          error={error}
          title={`The chart “${chart.title}” could not be shown`}
          onRetry={() => {
            setPlotlyError(null);
            setRenderError(null);
            if (plotlyError) {
              loadPlotly().then((api) => setPlotly(() => api), setPlotlyError);
            }
            figure.reload();
          }}
        />
      ) : null}
      <figure
        className="chart__figure"
        role="img"
        aria-label={chart.alt}
        aria-describedby={hasCaption ? captionId : undefined}
        style={{ minHeight: reserved }}
        hidden={Boolean(error)}
      >
        <div ref={plotRef} className="chart__plot" />
        {nothingDrawn && !error ? (
          <div className="chart__loading" aria-hidden="true">
            <Skeleton height="100%" radius="md" label={`Loading the chart ${chart.title}`} />
          </div>
        ) : null}
      </figure>
      {updating ? (
        <p className="chart__status" role="status">
          Updating the chart for the new display settings.
        </p>
      ) : null}
      {note ? <div className="chart__note">{note}</div> : null}
    </div>
  );
}
