/**
 * Preparing a server-rendered Plotly figure for a chart panel (pure: no DOM, no React).
 *
 * Title policy: the panel's HTML header (a Section or the Chart's own header) is the title. The
 * figure's own title and subtitle are moved OUT of the plot into an HTML caption under the header
 * (where long subtitles wrap instead of being clipped), and blanked inside the figure. The top
 * margin keeps room for a badge annotation that sits on the title line above the plot. Nothing
 * else changes: traces, axes, numbers and every annotation (the SYNTHETIC DEMO DATA watermark
 * included) are passed through untouched.
 */
import { plotlyPlainText, plotlyTextLines, stripLeadingGlyph, textKey } from "./plotlyText.ts";

type Obj = Record<string, unknown>;

export interface FigureLike {
  data?: unknown[];
  layout?: Obj;
  frames?: unknown[];
}

export interface FigureCaption {
  /** The figure's title as plain text (null when it has none). */
  title: string | null;
  /** The figure's subtitle as plain text lines (Plotly <br> breaks become separate lines). */
  lines: string[];
}

export interface PreparedFigure {
  data: unknown[];
  layout: Obj;
  /** What was moved out of the plot (empty when the title was kept inside). */
  caption: FigureCaption;
}

export interface PrepareOptions {
  /** Explicit plot height in px; null = the figure's own height, else `defaultHeight`. */
  height: number | null;
  defaultHeight: number;
  /** Move the figure title/subtitle into the caption (true) or keep them in the plot (false). */
  moveTitle: boolean;
}

/** Room (px) kept above the plot for a title-line badge once the title is gone. */
export const TITLE_BADGE_MARGIN = 30;
/** Height (px) of the title band a figure with an explicit margin.t reserved for its title. */
const TITLE_BAND = 38;
const SUBTITLE_LINE = 18;
const MIN_TOP_MARGIN = 8;

const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);

/**
 * True when an annotation sits on the title line, above the plot area: paper-referenced y >= 1
 * that extends upwards (anchored at its bottom or middle, or shifted up). A label hanging DOWN
 * from the top edge (y = 1, yanchor "top", no upward shift) is inside the plot and needs no room.
 */
export function isTitleLineAnnotation(annotation: unknown): boolean {
  if (!isObj(annotation)) return false;
  const yref = typeof annotation.yref === "string" ? annotation.yref : "y";
  if (!yref.startsWith("paper")) return false;
  const y = annotation.y;
  if (typeof y !== "number" || !Number.isFinite(y) || y < 1) return false;
  const yshift = typeof annotation.yshift === "number" ? annotation.yshift : 0;
  const yanchor = typeof annotation.yanchor === "string" ? annotation.yanchor : "auto";
  if (y > 1) return true;
  return yshift > 0 || yanchor !== "top";
}

export function hasTitleLineAnnotation(annotations: unknown): boolean {
  return Array.isArray(annotations) && annotations.some(isTitleLineAnnotation);
}

/** The figure's title and subtitle as plain text (whatever shape layout.title has). */
export function figureTitleParts(layout: Obj | undefined): FigureCaption {
  const title = layout?.title;
  if (typeof title === "string" || typeof title === "number") {
    const text = plotlyPlainText(title);
    return { title: text === "" ? null : text, lines: [] };
  }
  if (!isObj(title)) return { title: null, lines: [] };
  const text = plotlyPlainText(title.text);
  const subtitle = isObj(title.subtitle) ? title.subtitle.text : undefined;
  return { title: text === "" ? null : text, lines: plotlyTextLines(subtitle).map(stripLeadingGlyph).filter((l) => l !== "") };
}

/** Copy of the figure prepared for the page: sizing, no transitions, title moved to the caption. */
export function prepareFigure(figure: FigureLike, options: PrepareOptions): PreparedFigure {
  const layout: Obj = { ...(figure.layout ?? {}) };
  delete layout.width;
  delete layout.transition;
  layout.autosize = true;
  if (options.height !== null) layout.height = options.height;
  else if (typeof layout.height !== "number") layout.height = options.defaultHeight;

  if (!options.moveTitle) return { data: figure.data ?? [], layout, caption: { title: null, lines: [] } };

  const caption = figureTitleParts(figure.layout);
  const hadTitle = caption.title !== null || caption.lines.length > 0;
  layout.title = { text: "" };

  const margin: Obj = isObj(layout.margin) ? { ...layout.margin } : {};
  const explicitTop = typeof margin.t === "number" && Number.isFinite(margin.t) ? margin.t : null;
  const badge = hasTitleLineAnnotation(layout.annotations);
  if (explicitTop !== null && hadTitle) {
    // The figure reserved a band for its own title: give that room back to the plot.
    const band = TITLE_BAND + caption.lines.length * SUBTITLE_LINE;
    margin.t = Math.max(explicitTop - band, badge ? TITLE_BADGE_MARGIN : MIN_TOP_MARGIN);
    layout.margin = margin;
  } else if (badge && (explicitTop ?? 0) < TITLE_BADGE_MARGIN) {
    // Without its title band (the template's automargin), keep enough room for the badge.
    margin.t = TITLE_BADGE_MARGIN;
    layout.margin = margin;
  }
  return { data: figure.data ?? [], layout, caption };
}

/**
 * The caption to show under a panel header: drops the parts the header already says (same title
 * as the panel or chart title, same subtitle), so no title is ever shown twice.
 */
export function captionForPanel(caption: FigureCaption, shown: { titles: (string | null | undefined)[]; subtitles: (string | null | undefined)[] }): FigureCaption {
  const titleKeys = new Set(shown.titles.map(textKey).filter((k) => k !== ""));
  const subtitleKeys = new Set(shown.subtitles.map(textKey).filter((k) => k !== ""));
  const title = caption.title !== null && !titleKeys.has(textKey(caption.title)) ? caption.title : null;
  const joined = textKey(caption.lines.join(" "));
  const lines = joined !== "" && subtitleKeys.has(joined) ? [] : caption.lines.filter((line) => !subtitleKeys.has(textKey(line)) && !titleKeys.has(textKey(line)));
  return { title, lines };
}
