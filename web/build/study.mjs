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
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-${scriptHash}'; font-src data:; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>${title} | VolatilityLab</title>${head}
<style>${css[0].source}</style>
</head><body><div id="root"></div>
<noscript>Open this study in a browser with JavaScript enabled. No internet connection is required.</noscript>
<script>${script}</script>
<template id="third-party-licenses">${(license + notices).replaceAll("&", "&amp;").replaceAll("<", "&lt;")}</template>
</body></html>
`;
await mkdir(dirname(out), { recursive: true });
await writeFile(out, html);
console.log("Wrote", out);
