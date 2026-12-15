/** Print the default comparison and capture the README screenshot from the same offline file. */
import { chromium } from "playwright";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const source = resolve(root, "artifacts/industry-study.html");
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 940 }, offline: true });
  await page.goto(pathToFileURL(source).href);
  await page.locator(".is-lab").waitFor();
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: resolve(root, "artifacts/industry-study.png") });
  await page.pdf({
    path: resolve(root, "artifacts/industry-study.pdf"), format: "A4", preferCSSPageSize: true,
    printBackground: true, tagged: true, outline: true,
  });
} finally {
  await browser.close();
}
