/** Smoke-test the real API and the production build. Run against a local synthetic-mode server. */
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { AxeBuilder } from "@axe-core/playwright";
import { chromium } from "playwright";

const base = new URL(process.argv[2] ?? "http://127.0.0.1:8000/");
assert.ok(["127.0.0.1", "localhost"].includes(base.hostname));
const browser = await chromium.launch();
const issues = [];
try {
  // Isolate the failed import from the main run. React caches rejected lazy modules.
  const blocked = await browser.newContext({ viewport: { width: 320, height: 700 }, reducedMotion: "reduce" });
  const recovery = await blocked.newPage();
  await recovery.route(/\/assets\/intraday-[^/]+\.js$/i, route => route.abort());
  await recovery.goto(new URL("#/intraday", base).href);
  await recovery.getByRole("button", { name: "Reload the page" }).waitFor();
  assert.equal(await recovery.getByRole("link", { name: "Return to the dashboard" }).count(), 1);
  assert.match(await recovery.getByRole("alert").innerText(), /Check your connection/);
  assert.equal(await recovery.evaluate(() => document.documentElement.scrollWidth), 320);
  const warning = await new AxeBuilder({ page: recovery }).analyze();
  assert.deepEqual(warning.violations.map(v => v.id), []);
  await recovery.getByRole("link", { name: "Return to the dashboard" }).press("Enter");
  await recovery.locator('nav a[href="#/intraday"]').waitFor();
  // Still on the same page after navigating back. A reload should recover the rejected import.
  await recovery.unrouteAll({ behavior: "wait" });
  await recovery.goBack();
  await recovery.getByRole("button", { name: "Reload the page" }).click();
  await recovery.locator(".vl-big").filter({ hasText: "+0.185%" }).waitFor();
  await blocked.close();

  const context = await browser.newContext({
    viewport: { width: 1440, height: 940 }, reducedMotion: "reduce", acceptDownloads: true,
  });
  const page = await context.newPage();
  page.setDefaultTimeout(25_000);
  page.on("pageerror", (e) => issues.push(e.message.slice(0, 160)));
  page.on("request", (r) => {
    if (/^https?:/.test(r.url()) && new URL(r.url()).origin !== base.origin) issues.push(r.url());
  });
  page.on("response", (r) => { if (r.status() >= 400) issues.push(r.status() + " " + r.url()); });
  await page.goto(base.href);
  await page.locator(".rail-more > summary").click();
  assert.ok(await page.locator("#rf-mode-synthetic").isChecked(), "Start with AQRT_DEFAULT_MODE=synthetic");
  await page.locator("#rf-model").selectOption("har_qlike");
  await page.locator("#rf-start").fill("2016-01-04");
  await page.locator("#rf-end").fill("2025-12-31");
  await page.locator('.rail-form label[for="rf-horizon-5"]').click();
  await page.locator(".rail-form").getByRole("button", { name: "Analyse", exact: true }).click();
  const forecasts = page.locator('nav a[href="#/forecasts"]');
  await forecasts.waitFor({ timeout: 120_000 });
  const response = page.waitForResponse((r) => /\/forecasts\?horizon=5$/.test(r.url()));
  await forecasts.click();
  const payload = await (await response).json();
  const test = payload.holdout.gjr;
  assert.equal(test.reason, null);
  assert.equal(test.n, 477);
  const summary = page.locator(".fc-gjr");
  await summary.waitFor();
  assert.ok((await summary.textContent()).includes(test.gjr_qlike.toFixed(5)));
  const scan = await new AxeBuilder({ page }).include(".fc-gjr")
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]).analyze();
  assert.deepEqual(scan.violations.map((v) => v.id), []);
  await page.locator('nav a[href="#/intraday"]').click();
  await page.locator(".vl-big").filter({hasText: "+0.185%"}).waitFor();
  assert.equal(await page.locator(".rail-form").count(), 0);
  await page.getByRole("link", { name: "Weekly slope", exact: true }).click();
  await page.locator(".vl-big").filter({hasText: "+0.143%"}).waitFor();
  await page.getByRole("link", { name: "Selection", exact: true }).click();
  await page.locator(".vl-big").filter({hasText: "−0.0303%"}).waitFor();
  await page.getByRole("link", { name: "Dashboard", exact: true }).click();
  await page.locator('nav a[href="#/industry"]').click();
  await page.locator("#is-filters").waitFor();
  assert.equal(await page.locator(".rail-form").count(), 0);
  await page.getByRole("link", { name: "Dashboard", exact: true }).click();
  await page.locator('nav a[href="#/notes"]').click();
  const [download] = await Promise.all([
    page.waitForEvent("download"), page.locator('a[href$="/exports/gjr_holdout"]').first().click(),
  ]);
  const contents = await readFile(await download.path(), "utf8");
  assert.ok(contents.startsWith("# SYNTHETIC DEMO DATA"));
  const [header, ...rows] = contents.trim().split(/\r?\n/).filter((row) => !row.startsWith("#"));
  const columns = header.split(",");
  assert.equal(rows.length, 477 + 463);
  let total = 0;
  for (const row of rows) {
    const values = row.split(",");
    const get = (key) => Number(values[columns.indexOf(key)]);
    const score = (prediction) => {
      const ratio = Math.max(get("y_true") ** 2, 1e-12) / Math.max(get(prediction) ** 2, 1e-12);
      return ratio - 1 - Math.log(ratio);
    };
    const diff = score("pred_gjr") - score("pred_ml");
    assert.ok(Math.abs(get("difference") - diff) < 1e-10);
    if (get("horizon") === 5) total += diff;
  }
  assert.ok(Math.abs(total / test.n - test.delta) < 1e-10);
  await forecasts.click();
  for (const width of [375, 768, 1440]) {
    await page.setViewportSize({ width, height: 920 });
    await summary.scrollIntoViewIfNeeded();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
  }
  assert.deepEqual(issues, []);
  console.log("Dashboard, model, study navigation and all 940 exported synthetic scores passed.");
} finally {
  await browser.close();
}
