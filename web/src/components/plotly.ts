/**
 * Lazy plotly.js loader: one shared dynamic import (its own ~4.6 MB chunk, never in the entry
 * bundle), resolved after the bundled Fira Sans faces are ready (document.fonts.ready plus the
 * faces Plotly measures), so legend and axis widths are measured with the right font on the first
 * render. A 1.5 s cap keeps a font problem from ever blocking the charts.
 */

export interface PlotlyConfig {
  displaylogo?: boolean;
  responsive?: boolean;
  modeBarButtonsToRemove?: string[];
  toImageButtonOptions?: Record<string, unknown>;
  displayModeBar?: boolean | "hover";
  scrollZoom?: boolean;
  /** plotly.js 4 defaults this to true: a "Share chart..." button that uploads to Plotly Cloud. */
  showSendToCloud?: boolean;
  showEditInChartStudio?: boolean;
  showLink?: boolean;
}

export interface PlotlyApi {
  react(root: HTMLElement, data: unknown[], layout: Record<string, unknown>, config?: PlotlyConfig): Promise<unknown>;
  purge(root: HTMLElement): void;
  Plots: { resize(root: HTMLElement): Promise<unknown> | void };
}

let loading: Promise<PlotlyApi> | null = null;

const FONT_WAIT_CAP_MS = 1500;

function fontsReady(): Promise<unknown> {
  if (typeof document === "undefined" || !("fonts" in document)) return Promise.resolve();
  const faces = ['400 12px "Fira Sans"', '500 12px "Fira Sans"', '600 15px "Fira Sans"'];
  const ready = Promise.all([document.fonts.ready, ...faces.map((f) => document.fonts.load(f))]).catch(() => undefined);
  return Promise.race([ready, new Promise((resolve) => setTimeout(resolve, FONT_WAIT_CAP_MS))]);
}

export function loadPlotly(): Promise<PlotlyApi> {
  if (loading === null) {
    loading = Promise.all([import("plotly.js-dist-min"), fontsReady()])
      .then(([mod]) => {
        const candidate = (mod as { default?: unknown }).default ?? mod;
        return candidate as PlotlyApi;
      })
      .catch((error: unknown) => {
        loading = null; // allow a retry
        throw error;
      });
  }
  return loading;
}

/** Panels narrower than this (px) get no mode bar (it would cover the legend and the data). */
export const NARROW_PANEL_PX = 480;

/**
 * Mode-bar buttons removed everywhere: only download (PNG), zoom, pan and reset axes remain on
 * cartesian charts (theme.py PLOTLY_CONFIG removed lasso/select/autoscale/spikelines already).
 * The cloud buttons are removed too: the app is offline and never uploads a chart.
 */
export const MODEBAR_REMOVE = [
  "sendChartToCloud",
  "sendDataToCloud",
  "editInChartStudio",
  "lasso2d",
  "select2d",
  "autoScale2d",
  "toggleSpikelines",
  "zoomIn2d",
  "zoomOut2d",
  "hoverClosestCartesian",
  "hoverCompareCartesian",
  "toggleHover",
  "resetViews",
  "hoverClosestGl2d",
  "hoverClosestPie",
  "zoom3d",
  "pan3d",
  "orbitRotation",
  "tableRotation",
  "resetCameraDefault3d",
  "resetCameraLastSave3d",
  "hoverClosest3d",
  "zoomInGeo",
  "zoomOutGeo",
  "resetGeo",
  "hoverClosestGeo",
];

/** Plotly client config (theme.py PLOTLY_CONFIG): no logo, no cloud links, responsive, reduced mode bar. */
export const PLOTLY_CONFIG: PlotlyConfig = {
  displaylogo: false,
  showSendToCloud: false,
  showEditInChartStudio: false,
  showLink: false,
  responsive: true,
  modeBarButtonsToRemove: MODEBAR_REMOVE,
  toImageButtonOptions: { format: "png", scale: 2 },
  scrollZoom: false,
};

/** Config for one panel: no mode bar when narrow; `filename` names the PNG download. */
export function plotlyConfigFor(narrow: boolean, filename: string): PlotlyConfig {
  return {
    ...PLOTLY_CONFIG,
    displayModeBar: narrow ? false : "hover",
    toImageButtonOptions: { format: "png", scale: 2, filename },
  };
}
