/** Capture the release preview from the portable file in a network-disabled browser. */
import { chromium } from "playwright";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const source = resolve(root, process.argv[2] ?? "artifacts/intraday-study.html");
const target = resolve(root, process.argv[3] ?? "artifacts/intraday-study.png");
const browser = await chromium.launch();
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 954 }, deviceScaleFactor: 1, offline: true, reducedMotion: "reduce",
  });
  const issues = [];
  page.on("pageerror", err => issues.push(err.message));
  page.on("request", req => { if (/^https?:/.test(req.url())) issues.push(req.url()); });
  await page.goto(pathToFileURL(source).href);
  await page.locator(".vl-big").filter({ hasText: "+0.185%" }).waitFor();
  await page.evaluate(async () => {
    await document.fonts.ready;
    await new Promise(finish => requestAnimationFrame(() => requestAnimationFrame(finish)));
  });
  if (issues.length) throw new Error(issues.join("\n"));
  await page.screenshot({ path: target });
} finally {
  await browser.close();
}
