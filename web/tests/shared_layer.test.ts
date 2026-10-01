// Shared-layer helpers: router fragments, cache freshness keys, Plotly text and the chart title policy.
import { test } from "node:test";
import assert from "node:assert/strict";
import { isRouteHash, parseHash } from "../src/lib/routes.ts";
import { isRunListKey } from "../src/lib/runKeys.ts";
import { decodeEntities, plotlyPlainText, plotlyTextLines, stripLeadingGlyph, textKey } from "../src/lib/plotlyText.ts";
import { TITLE_BADGE_MARGIN, captionForPanel, figureTitleParts, hasTitleLineAnnotation, isTitleLineAnnotation, prepareFigure } from "../src/lib/figure.ts";

test("the router ignores fragments that are not routes", () => {
  assert.equal(isRouteHash(""), true);
  assert.equal(isRouteHash("#"), true);
  assert.equal(isRouteHash("#/forecasts?h=5"), true);
  assert.equal(isRouteHash("#main"), false); // the skip link
  assert.equal(isRouteHash("#tbl-metrics-r1-fn-2"), false); // a table footnote
  assert.equal(isRouteHash("#forecasts"), false);
  // Route hashes still parse and canonicalise as before.
  assert.equal(parseHash("#/Regimes/").id, "regimes");
  assert.equal(parseHash("#/Regimes/").canonical, false);
});

test("job completion refreshes the runs index and every notes view, nothing else", () => {
  const base = "/api";
  assert.equal(isRunListKey("/api/runs", base), true);
  assert.equal(isRunListKey("/api/runs?limit=5", base), true);
  assert.equal(isRunListKey("/api/runs/abc/notes", base), true);
  assert.equal(isRunListKey("/api/runs/20260930T110713Z-SPY-h20-SYN-390847de/notes?x=1", base), true);
  assert.equal(isRunListKey("/api/runs/abc", base), false);
  assert.equal(isRunListKey("/api/runs/abc/overview", base), false);
  assert.equal(isRunListKey("/api/runs/abc/charts/notes", base), false);
  assert.equal(isRunListKey("/api/runs//notes", base), false);
  assert.equal(isRunListKey("/api/meta", base), false);
  assert.equal(isRunListKey("/other/runs", "/other/"), true);
});

test("Plotly rich text becomes plain text lines, safely", () => {
  assert.deepEqual(plotlyTextLines("Realised over t+1…t+20<br>The last 20 sessions have no outcome yet"), [
    "Realised over t+1…t+20",
    "The last 20 sessions have no outcome yet",
  ]);
  assert.deepEqual(plotlyTextLines("<b>Bold</b> and <i>it</i><BR/>x<sup>2</sup> &amp; y<br />"), ["Bold and it", "x2 & y"]);
  assert.deepEqual(plotlyTextLines("<span style='color:#2EC4B6'>◉</span> Out-of-sample (causal) states"), [
    "◉ Out-of-sample (causal) states",
  ]);
  assert.deepEqual(plotlyTextLines("p < 0.05 and x > 3"), ["p < 0.05 and x > 3"]);
  assert.deepEqual(plotlyTextLines("<script>alert(1)</script>"), ["alert(1)"]); // text only, never markup
  assert.deepEqual(plotlyTextLines(null), []);
  assert.deepEqual(plotlyTextLines(""), []);
  assert.equal(decodeEntities("&#39;a&#x2013;b&nbsp;&bogus;"), "'a–b &bogus;");
  assert.equal(plotlyPlainText("A<br>B"), "A B");
  assert.equal(stripLeadingGlyph("■ Simulated, not live trading"), "Simulated, not live trading");
  assert.equal(textKey("Price history"), textKey("price  HISTORY."));
});

const WATERMARK = { name: "aqrt_synthetic_watermark", text: "SYNTHETIC DEMO DATA", xref: "paper", yref: "paper", x: 0.5, y: 0.5 };

test("the figure title moves to the caption; numbers and the watermark are untouched", () => {
  const data = [{ type: "scatter", x: ["2026-01-02"], y: [0.1834] }];
  const figure = {
    data,
    layout: {
      title: { text: "20-session volatility forecasts", subtitle: { text: "Realised over t+1…t+20<br>● Observed" } },
      height: 420,
      width: 800,
      transition: { duration: 500 },
      annotations: [WATERMARK],
      yaxis: { range: [0, 0.5] },
    },
  };
  const out = prepareFigure(figure, { height: null, defaultHeight: 380, moveTitle: true });
  assert.equal(out.data, data); // same traces (same numbers), not a copy that could drift
  assert.deepEqual(out.layout.title, { text: "" });
  assert.equal(out.layout.height, 420);
  assert.equal("width" in out.layout, false);
  assert.equal("transition" in out.layout, false);
  assert.deepEqual(out.layout.annotations, [WATERMARK]);
  assert.deepEqual(out.layout.yaxis, { range: [0, 0.5] });
  assert.equal("margin" in out.layout, false); // automargin template: the band goes with the title
  assert.deepEqual(out.caption, { title: "20-session volatility forecasts", lines: ["Realised over t+1…t+20", "Observed"] });
  // The input is not mutated.
  assert.equal((figure.layout.title as { text: string }).text, "20-session volatility forecasts");
});

test("keepFigureTitle leaves the figure's title alone", () => {
  const figure = { data: [], layout: { title: { text: "T" } } };
  const out = prepareFigure(figure, { height: 300, defaultHeight: 380, moveTitle: false });
  assert.deepEqual(out.layout.title, { text: "T" });
  assert.equal(out.layout.height, 300);
  assert.deepEqual(out.caption, { title: null, lines: [] });
});

test("an explicit title band shrinks, but a title-line badge keeps its room", () => {
  const withBand = prepareFigure({ data: [], layout: { title: { text: "T", subtitle: { text: "S" } }, margin: { t: 90, l: 40 } } }, { height: null, defaultHeight: 380, moveTitle: true });
  assert.deepEqual(withBand.layout.margin, { t: 34, l: 40 });
  const badge = { text: "Holdout", xref: "paper", yref: "paper", x: 1, y: 1.02, yanchor: "bottom" };
  const withBadge = prepareFigure({ data: [], layout: { title: { text: "T" }, annotations: [badge] } }, { height: null, defaultHeight: 380, moveTitle: true });
  assert.deepEqual(withBadge.layout.margin, { t: TITLE_BADGE_MARGIN });
  const bandAndBadge = prepareFigure({ data: [], layout: { title: { text: "T" }, margin: { t: 60 }, annotations: [badge] } }, { height: null, defaultHeight: 380, moveTitle: true });
  assert.deepEqual(bandAndBadge.layout.margin, { t: TITLE_BADGE_MARGIN });
});

test("title-line annotations are told apart from labels hanging inside the plot", () => {
  assert.equal(isTitleLineAnnotation({ yref: "paper", y: 1.05 }), true);
  assert.equal(isTitleLineAnnotation({ yref: "paper", y: 1, yanchor: "bottom" }), true);
  assert.equal(isTitleLineAnnotation({ yref: "paper", y: 1, yanchor: "top", yshift: 12 }), true);
  assert.equal(isTitleLineAnnotation({ yref: "paper", y: 1, yanchor: "top" }), false); // vline label inside
  assert.equal(isTitleLineAnnotation({ yref: "y", y: 3 }), false);
  assert.equal(isTitleLineAnnotation(WATERMARK), false);
  assert.equal(hasTitleLineAnnotation([WATERMARK, { yref: "paper", y: 1.1 }]), true);
  assert.equal(hasTitleLineAnnotation(undefined), false);
});

test("figure titles of any shape are read", () => {
  assert.deepEqual(figureTitleParts({ title: "Plain <b>title</b>" }), { title: "Plain title", lines: [] });
  assert.deepEqual(figureTitleParts({ title: { text: "" } }), { title: null, lines: [] });
  assert.deepEqual(figureTitleParts(undefined), { title: null, lines: [] });
});

test("the caption never repeats what the panel header already says", () => {
  const caption = { title: "Price history", lines: ["Split- and dividend-adjusted close, end-of-day", "Simulated"] };
  assert.deepEqual(
    captionForPanel(caption, { titles: ["Price history"], subtitles: ["split- and dividend-adjusted close, end-of-day"] }),
    { title: null, lines: ["Simulated"] },
  );
  assert.deepEqual(captionForPanel(caption, { titles: ["Something else"], subtitles: [] }), caption);
  assert.deepEqual(
    captionForPanel({ title: "A", lines: ["one", "two"] }, { titles: [null], subtitles: ["One two"] }),
    { title: "A", lines: [] },
  );
});

test("the synthetic banner says it once, in sentence case", async () => {
  const { SYNTHETIC_TITLE, softenAllCaps, splitSentences, syntheticBannerDetail } = await import("../src/lib/synthetic.ts");
  const server =
    "SYNTHETIC DEMO DATA — simulated prices, not real market data. Every number, chart and export of this run comes from a simulator seeded with 7; the label 'SPY' does not refer to the real security.";
  assert.equal(SYNTHETIC_TITLE, "Synthetic demo data: simulated prices, not real market data.");
  assert.equal(
    syntheticBannerDetail(server),
    "Every number, chart and export of this run comes from a simulator seeded with 7; the label 'SPY' does not refer to the real security.",
  );
  // A banner that only repeats the title adds nothing.
  assert.equal(syntheticBannerDetail("SYNTHETIC DEMO DATA — simulated prices, not real market data"), null);
  assert.equal(syntheticBannerDetail("SYNTHETIC DEMO DATA"), null);
  assert.equal(syntheticBannerDetail(null), null);
  assert.equal(syntheticBannerDetail(""), null);
  // ALL-CAPS phrases are softened; tickers stay upper case.
  assert.equal(softenAllCaps("Exports are labelled SYNTHETIC DEMO DATA for SPY."), "Exports are labelled synthetic demo data for SPY.");
  assert.equal(softenAllCaps("SYNTHETIC DEMO DATA everywhere"), "Synthetic demo data everywhere");
  assert.equal(syntheticBannerDetail("Seeded with 3. Every export is labelled SYNTHETIC DEMO DATA."), "Seeded with 3. Every export is labelled synthetic demo data.");
  for (const s of splitSentences(server)) assert.equal(/[A-Z]{3,}\s+[A-Z]{3,}/.test(softenAllCaps(s)), false);
});

test("stale-build chunk errors are recognised (reload instead of retry)", async () => {
  const { isStaleChunkError } = await import("../src/lib/staleBuild.ts");
  assert.equal(isStaleChunkError(new TypeError("Failed to fetch dynamically imported module: http://localhost:8000/assets/backtest-CkOD2fwp.js")), true);
  assert.equal(isStaleChunkError(new TypeError("error loading dynamically imported module")), true);
  assert.equal(isStaleChunkError(new TypeError("Importing a module script failed.")), true);
  assert.equal(isStaleChunkError(new Error("Request failed with status 500")), false);
  assert.equal(isStaleChunkError(null), false);
});

test("watchlist parsing never rewrites non-ASCII symbols", async () => {
  const { parseTickerList, asciiUpper } = await import("../src/lib/watchlist.ts");
  assert.deepEqual(parseTickerList("spy, qqq aapl;NVDA spy"), ["SPY", "QQQ", "AAPL", "NVDA"]);
  assert.equal(asciiUpper("straße"), "STRAßE"); // not "STRASSE"
  assert.equal(asciiUpper("spı"), "SPı"); // dotless i stays; the server rejects it
});
