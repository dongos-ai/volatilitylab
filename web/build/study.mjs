/** Make the same React study portable as one network-free HTML file.
 * Uses Vite library mode to inline font data, without the dashboard or API client.
 */
import { createHash } from "node:crypto";
import { build } from "vite";
import react from "@vitejs/plugin-react";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import intradayData from "./intradayData.mjs";
import tokens from "./tokensPlugin.ts";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..");
const intraday = process.argv[2] === "--intraday";
const study = intraday ? "intraday" : "industry";
const title = intraday ? "Intraday volatility study" : "Industry study";
const out = resolve(root, process.argv[intraday ? 3 : 2] ?? `../artifacts/${study}-study.html`);
const bundles = await build({
  root, configFile: false, publicDir: false, plugins: [tokens(), ...(intraday ? [intradayData()] : []), react()],
  define: { "process.env.NODE_ENV": JSON.stringify("production") },
  build: {
    lib: { entry: resolve(root, `src/views/${study}/standalone.tsx`), formats: ["iife"], name: intraday ? "IntradayStudy" : "IndustryStudy" },
    write: false, cssCodeSplit: false, sourcemap: false, minify: true,
  },
});
const outputs = [bundles].flat().flatMap((bundle) => bundle.output);
const chunks = outputs.filter((f) => f.type === "chunk");
const css = outputs.filter((f) => f.type === "asset" && f.fileName.endsWith(".css"));
if (chunks.length !== 1 || css.length !== 1 || outputs.length !== 2) {
  throw new Error("Expected one self-contained script and one stylesheet");
}
const packages = ["react", "react-dom", "scheduler", "@fontsource/fira-sans", "@fontsource/fira-code"];
const notices = (await Promise.all(packages.map(async (name) =>
  name + "\n" + await readFile(resolve(root, "node_modules", name, "LICENSE"), "utf8")
))).join("\n\n");
const head = intraday ? `
<meta name="description" content="Explore one- and six-hour volatility forecasts, the AVAX shock, displayed liquidity, costs and a public forecast record.">
<meta name="theme-color" content="#121417">
<meta property="og:type" content="website">
<meta property="og:title" content="Does a fast reversal predict calmer trading? | VolatilityLab">
<meta property="og:description" content="Inspect the evidence behind a failed forecast, from minute returns to an entire week of errors.">
<meta property="og:image" content="https://dongos-ai.github.io/volatilitylab/preview.png">
<meta property="og:image:alt" content="The cumulative loss comparison and a confidence interval crossing zero.">
<link rel="icon" href="data:image/svg+xml;base64,${(await readFile(resolve(root, "public/favicon.svg"))).toString("base64")}">` : "";
const license = intraday ? "VolatilityLab\n" + await readFile(resolve(root, "../LICENSE"), "utf8") + "\n" : "";
const script = chunks[0].code.replace(/<\/script/gi, "<\\/script");
const scriptHash = createHash("sha256").update(script).digest("base64");
// React replaces this ordinary HTML when it mounts. Keep the primary comparisons and
// sources available if the browser cannot execute the bundle. No requests on open.
async function readingCopy() {
  const { results, signed, labels, sources, host } = await import("../src/views/intraday/study.ts");
  const { panels, days } = results.periods.primary;
  const rows = ["controls", "jump"].map(model => {
    const values = ["1", "6"].map(h => {
      const v = panels[h].contrasts[model];
      if (!Number.isFinite(v.pct) || !(v.lo < 0 && 0 < v.hi)) throw new Error("Check the static summary");
      return `<td>${signed(v.pct)}%</td>`;
    });
    return `<tr><th scope="row">${labels[model]}</th>${values.join("")}</tr>`;
  });
  return `<div id="reading-copy" class="vl-study">
<header class="vl-top"><div class="vl-wrap vl-between" style="max-width:48rem">
  <span class="vl-wordmark">VolatilityLab <small>Intraday study</small></span>
  <div class="vl-actions"><a class="vl-paper" href="${host}paper.pdf">Paper online <span>PDF</span></a></div>
</div></header>
<main class="vl-wrap" style="max-width:48rem">
  <div class="vl-intro">
    <div class="vl-kicker"><i aria-hidden="true"></i>Forecast evaluation · 2023–25</div>
    <h1>Does a fast reversal predict calmer trading?</h1>
    <p><strong>We found no reliable gain.</strong> We asked whether matching trading pressure to its own five-minute reversal helps predict volatility over one or six hours. All four 95% intervals for the loss difference included zero.</p>
  </div>
  <section class="vl-slab">
    <h2 id="change">Reduction in variance loss</h2>
    <p>Positive values favour Reversal. Negative values favour the benchmark.</p>
    <div class="vl-table" role="region" aria-labelledby="change" tabindex="0">
      <table aria-labelledby="change">
        <thead><tr><th scope="col">Benchmark</th><th scope="col">1 hour</th><th scope="col">6 hours</th></tr></thead>
        <tbody>${rows.join("")}</tbody>
      </table>
    </div>
    <p>Controls includes pressure and reversal separately. Jump uses volatility history and jump measures. We scored variance forecasts with QLIKE on ${days.toLocaleString("en-US")} complete dates for BTC, ETH, SOL and XRP. Each target started one hour after the last input.</p>
    <p class="vl-note">The intervals use 14-day blocks of dates shared across all models. Six-hour targets overlap. No orders were placed.</p>
  </section>
  <footer class="vl-foot">
    <div><a href="${sources}README.md">Evidence and code ↗</a><a href="${sources}protocol.md">Research design ↗</a></div>
    <p>Interactive charts need JavaScript. In the offline download, open <b>VolatilityLab-Intraday.pdf</b> for the full study.</p>
  </footer>
</main>
</div>`;
}

const opening = intraday ? `<div id="root">${await readingCopy()}</div>` : `<div id="root"></div>
<noscript>Open this study in a browser with JavaScript enabled. No internet connection is required.</noscript>`;
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-${scriptHash}'; font-src data:; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>${title} | VolatilityLab</title>${head}
<style>${css[0].source}</style>
</head><body>${opening}
<script>${script}</script>
<template id="third-party-licenses">${(license + notices).replaceAll("&", "&amp;").replaceAll("<", "&lt;")}</template>
</body></html>
`;
await mkdir(dirname(out), { recursive: true });
await writeFile(out, html);
console.log("Wrote", out);
