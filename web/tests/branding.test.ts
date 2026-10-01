import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { runtimeTokens } from "../build/tokensPlugin.ts";
import { APP_NAME, documentTitle, wordmarkParts } from "../src/lib/brand.ts";
import { viewLabel } from "../src/lib/routes.ts";

const WEB = join(dirname(fileURLToPath(import.meta.url)), "..");
const OLD_NAME = /AI Quant|Research Terminal/i;

test("the product name and browser-tab titles", () => {
  assert.equal(APP_NAME, "VolatilityLab");
  assert.equal(documentTitle(viewLabel("overview"), "SPY"), "Overview: SPY | VolatilityLab");
  assert.equal(documentTitle(viewLabel("backtest"), "VOD.L"), "Backtest & risk: VOD.L | VolatilityLab");
  assert.equal(documentTitle(viewLabel("compare")), "Compare tickers | VolatilityLab");
  assert.equal(documentTitle("Component gallery"), "Component gallery | VolatilityLab");
  assert.equal(documentTitle(), "VolatilityLab");
  assert.equal(documentTitle("  ", "SPY"), "VolatilityLab");
  assert.equal(documentTitle("Overview", " "), "Overview | VolatilityLab");
});

test("the wordmark puts only the Lab suffix in the accent", () => {
  assert.deepEqual(wordmarkParts("VolatilityLab"), ["Volatility", "Lab"]);
  assert.deepEqual(wordmarkParts("Lab"), ["Lab", ""]);
  assert.deepEqual(wordmarkParts("Something else"), ["Something else", ""]);
  assert.equal(wordmarkParts(APP_NAME).join(""), APP_NAME);
});

test("index.html: title, favicon link and no-JavaScript text carry the new name", () => {
  const html = readFileSync(join(WEB, "index.html"), "utf8");
  assert.match(html, /<title>VolatilityLab<\/title>/);
  assert.match(html, /<link rel="icon" type="image\/svg\+xml" href="\/favicon\.svg" \/>/);
  assert.match(html, /<noscript>\s*VolatilityLab needs JavaScript\. Research and education only; not investment advice\./);
  assert.doesNotMatch(html, OLD_NAME);
});

test("favicon.svg is a self-contained original mark in the design tokens' teal on the canvas", () => {
  const svg = readFileSync(join(WEB, "public", "favicon.svg"), "utf8");
  const tokens = JSON.parse(readFileSync(join(WEB, "..", "design", "tokens.json"), "utf8")) as {
    color: Record<string, string>;
  };
  assert.match(svg, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg" viewBox="0 0 32 32"/);
  const colours = new Set([...svg.matchAll(/#[0-9A-Fa-f]{6}\b/g)].map((m) => m[0].toUpperCase()));
  assert.deepEqual([...colours].sort(), [tokens.color.bg, tokens.color.teal].map((c) => c.toUpperCase()).sort());
  // Nothing external or executable: no links, images, scripts, styles or fonts.
  assert.doesNotMatch(svg, /href|<image|<script|<style|@import|url\(|<foreignObject|on[a-z]+=/i);
  assert.ok(svg.length < 2048, "the favicon stays tiny");
});

test("the design tokens bundled for the browser carry no developer notes and no old name", () => {
  const raw = readFileSync(join(WEB, "..", "design", "tokens.json"), "utf8");
  assert.doesNotMatch(raw, OLD_NAME);
  const source = JSON.parse(raw) as Record<string, unknown>;
  const shipped = runtimeTokens(source) as Record<string, unknown>;
  const text = JSON.stringify(shipped);
  assert.doesNotMatch(text, /"\$[A-Za-z]/, "no $-prefixed documentation keys in the bundle");
  assert.doesNotMatch(text, OLD_NAME);
  // Only the notes are dropped: every token value is unchanged.
  assert.deepEqual(Object.keys(shipped), Object.keys(source).filter((k) => !k.startsWith("$")));
  assert.deepEqual(shipped.color, source.color);
  assert.deepEqual(shipped.regime, source.regime);
  assert.deepEqual(shipped.text_roles, { allowed: (source.text_roles as { allowed: string[] }).allowed });
  assert.deepEqual(runtimeTokens(), shipped, "the plugin's own copy of tokens.json is the same file");
});

test("no user-facing frontend source still shows the old product name", () => {
  const offenders: string[] = [];
  const walk = (dir: string): void => {
    for (const name of readdirSync(dir)) {
      const path = join(dir, name);
      if (statSync(path).isDirectory()) walk(path);
      else if (/\.(tsx?|css|html|md)$/.test(name) && OLD_NAME.test(readFileSync(path, "utf8"))) offenders.push(path);
    }
  };
  walk(join(WEB, "src"));
  assert.deepEqual(offenders, []);
  const pkg = JSON.parse(readFileSync(join(WEB, "package.json"), "utf8")) as { name: string; description: string };
  assert.equal(pkg.name, "aqrt-web"); // internal identifier, unchanged on purpose
  assert.match(pkg.description, /VolatilityLab/);
});
