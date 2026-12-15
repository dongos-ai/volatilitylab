/** Exercise the shipped HTML with the browser offline, including the actual downloaded bytes. */
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { AxeBuilder } from "@axe-core/playwright";
import { chromium, firefox, webkit } from "playwright";
import { scaleCsv, scalePanels } from "../src/views/industry/scale.ts";
import { csvResults, panels } from "../src/views/industry/study.ts";

const file = pathToFileURL(resolve(process.argv[2] ?? "../artifacts/industry-study.html")).href;
const engine = process.env.STUDY_BROWSER ?? "chromium";
const browsers = { chromium, firefox, webkit };
assert.ok(Object.hasOwn(browsers, engine), "Unsupported STUDY_BROWSER");
const browser = await browsers[engine].launch();

async function checkWidth(page) {
  const width = await page.evaluate(() => document.documentElement.scrollWidth);
  assert.ok(width <= page.viewportSize().width, `Page extends to ${width}px`);
}

async function checkContrast(page) {
  // Automated audits can skip color-mix(). Measure the actual two sRGB colours in each cell.
  const minimum = await page.locator(".is-matrix button").evaluateAll((buttons) => {
    const ctx = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    const luminance = (color) => {
      ctx.fillStyle = color;
      ctx.fillRect(0, 0, 1, 1);
      const [r, g, b] = Array.from(ctx.getImageData(0, 0, 1, 1).data, (x) => {
        const v = x / 255;
        return v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4;
      });
      return .2126 * r + .7152 * g + .0722 * b;
    };
    return Math.min(...buttons.map((button) => {
      const style = getComputedStyle(button);
      const a = luminance(style.color);
      const b = luminance(style.backgroundColor);
      return (Math.max(a, b) + .05) / (Math.min(a, b) + .05);
    }));
  });
  assert.ok(minimum >= 4.5, `Heatmap text contrast ${minimum}`);
}

async function inspect(width) {
  const context = await browser.newContext({ viewport: { width, height: 930 }, offline: true, acceptDownloads: true });
  const page = await context.newPage();
  const issues = [];
  page.setDefaultTimeout(12_000);
  page.on("pageerror", (e) => issues.push(e.message.slice(0, 200)));
  page.on("console", (m) => { if (m.type() === "error") issues.push(m.text().slice(0, 200)); });
  page.on("request", (r) => { if (/^https?:/.test(r.url())) issues.push(r.url()); });
  const button = (name) => page.getByRole("button", { name, exact: true });
  await page.goto(file);
  await page.getByRole("heading", { level: 1 }).waitFor();
  await page.evaluate(() => document.fonts.ready);
  assert.ok(await page.evaluate(() => [...document.fonts].filter((f) => f.status === "loaded").length >= 4));
  assert.equal(await page.locator(".is-matrix button").count(), 200);
  assert.equal(await page.locator(".is-rank tbody tr").count(), 9);
  await checkWidth(page);
  const slider = page.getByRole("slider");
  await slider.press("Home");
  assert.match(await slider.getAttribute("aria-valuetext"), /^Jan 2005,/);
  await slider.press("ArrowRight");
  assert.match(await slider.getAttribute("aria-valuetext"), /^Feb 2005,/);
  await slider.press("End");
  assert.match(await slider.getAttribute("aria-valuetext"), /^Dec 2024,/);
  const first = page.locator('[data-pos="0-0"]');
  await first.focus();
  for (const [key, pos] of [["ArrowRight", "0-1"], ["ArrowDown", "1-1"], ["End", "1-19"], ["Home", "1-0"]]) {
    await page.keyboard.press(key);
    const cell = page.locator(`[data-pos="${pos}"][aria-pressed="true"]`);
    await cell.waitFor();
    assert.ok(await cell.evaluate((el) => {
      const rect = el.getBoundingClientRect();
      const region = el.closest(".is-scroll").getBoundingClientRect();
      const header = el.closest("tr").querySelector("th").getBoundingClientRect();
      return rect.left >= header.right - 1 && rect.right <= region.right + 1;
    }), `Cell ${pos} is covered or offscreen at ${width}px`);
  }
  for (const panel of panels) {
    await button(panel.horizon + " days").click();
    await button(panel.weighting === "equal" ? "Equal" : "Value").click();
    for (const vs of ["gjr", "own"]) {
      await button(vs === "own" ? "Own history" : "GJR-GARCH").click();
      const expected = Math.abs(panel.contrasts[vs].pct).toFixed(2) + "%";
      await page.locator(".is-effect span").filter({ hasText: expected }).waitFor();
      const url = new URL(page.url());
      const params = new URLSearchParams(url.hash.split("?")[1]);
      assert.equal(params.get("vs"), vs);
      assert.equal(params.get("w"), panel.weighting);
      assert.equal(params.get("h"), String(panel.horizon));
      assert.equal(await page.locator(".is-effect span").textContent(), expected);
      assert.equal(await page.locator(".is-offsets li").count(), panel.horizon);
      await checkWidth(page);
      await checkContrast(page);
    }
  }
  await page.reload();
  await button("Equal").waitFor();
  assert.equal(await button("Equal").getAttribute("aria-pressed"), "true");
  await page.locator(".is-jump").first().click();
  await page.locator("#is-filters:focus").waitFor();
  assert.equal(await button("Value").getAttribute("aria-pressed"), "true");
  const [download] = await Promise.all([page.waitForEvent("download"), button("Export CSV").click()]);
  assert.equal(download.suggestedFilename(), "volatilitylab-industry-scores.csv");
  assert.equal(await readFile(await download.path(), "utf8"), csvResults());
  await button("See the follow-up test ↓").click();
  await page.locator("#is-calibration:focus").waitFor();
  for (const { title, results: panel } of scalePanels) {
    await button(title + " · " + panel.horizon + " days").click();
    await page.locator("#is-scale-result:focus").waitFor();
    assert.equal(await page.locator(".is-scale-bar strong").first().textContent(), panel.metrics.har_ridge.qlike.toFixed(4));
    await checkWidth(page);
  }
  const [followUp] = await Promise.all([page.waitForEvent("download"), button("Export follow-up CSV").click()]);
  assert.equal(await readFile(await followUp.path(), "utf8"), scaleCsv());
  const results = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]).analyze();
  assert.deepEqual(results.violations.map((v) => [v.id, v.nodes[0]?.target, v.nodes[0]?.failureSummary]), []);
  assert.deepEqual(issues, []);
  console.log(`${engine} ${width}px passed. Both studies, keyboard, CSV, offline and automated accessibility checks.`);
  await context.close();
}

try {
  for (const width of [320, 375, 768, 1024, 1440]) await inspect(width);
} finally {
  await browser.close();
}
