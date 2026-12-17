/** Exercise the actual portable study with networking disabled, or a published URL supplied by the caller. */
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { AxeBuilder } from "@axe-core/playwright";
import { chromium, firefox, webkit } from "playwright";
import pairing from "../../research/intraday/pairing/summary.json" with {type:"json"};
import observations from "../../research/intraday/schedule.json" with {type:"json"};
import venue from "../../research/intraday/venue/summary.json" with {type:"json"};
import { readExperiment } from "../build/intradayData.mjs";
import {
  account, dailyCSV, history, labels, pct, pilot, pilotCSV, references, results, sections, selection, signed,
} from "../src/views/intraday/study.ts";

const input = process.argv[2] ?? "../artifacts/intraday-study.html";
const online = /^https?:\/\//.test(input);
const url = online ? input : pathToFileURL(resolve(input)).href;
const engines = { chromium, firefox, webkit };
const engine = process.env.STUDY_BROWSER ?? "chromium";
assert.ok(Object.hasOwn(engines, engine));
const packet = readExperiment();
const browser = await engines[engine].launch();

async function checkReadingCopy() {
  const context = await browser.newContext({ javaScriptEnabled: false, offline: !online });
  try {
    const page = await context.newPage();
    const unexpected = [];
    page.on("request", request => {
      if (/^https?:/.test(request.url()) && (!online || request.resourceType() !== "document")) unexpected.push(request.url());
    });
    await page.goto(url);
    const copy = page.locator("#reading-copy");
    assert.equal(await copy.count(), 1, "the research summary needs to work without scripting");
    assert.match(await copy.locator("h1").textContent(), /fast reversal/);
    const panels = results.periods.primary.panels;
    assert.deepEqual(await copy.locator("tbody td").allTextContents(),
      ["controls", "jump"].flatMap(model => ["1","6"].map(h => signed(panels[h].contrasts[model].pct) + "%")));
    assert.equal(await copy.locator('a[href$="/paper.pdf"]').count(), 1);
    assert.equal(await copy.locator('a[href$="/research/intraday/README.md"]').count(), 1);
    assert.match(await copy.innerText(), /VolatilityLab-Intraday\.pdf/);
    for (const width of [320, 1440]) {
      await page.setViewportSize({ width, height: 760 });
      assert.ok(await copy.evaluate(el => el.scrollWidth <= innerWidth &&
        [...el.querySelectorAll("table, th, td")].every(cell => cell.getBoundingClientRect().right <= innerWidth)));
    }
    assert.deepEqual(unexpected, []);
    console.log(engine, "static results match the four comparisons without JavaScript");
  } finally {
    await context.close();
  }
}

async function run(width) {
  const touch = width === 320 && engine !== "firefox";
  const context = await browser.newContext({
    hasTouch: touch,
    // Calendar labels and CSV exports must stay on UTC even when the host date differs.
    locale: width === 320 ? "fr-FR" : "en-US",
    timezoneId: width === 320 ? "Pacific/Kiritimati" : "America/New_York",
    viewport: { width, height: 900 }, reducedMotion: "reduce", offline: !online, acceptDownloads: true,
  });
  const page = await context.newPage();
  page.setDefaultTimeout(10_000);
  const issues = [];
  page.on("pageerror", e => issues.push(e.message.slice(0, 180)));
  page.on("console", msg => { if (msg.type() === "error") issues.push(msg.text().slice(0, 180)); });
  page.on("request", r => {
    if (/^https?:/.test(r.url()) && (!online || r.resourceType() !== "document")) issues.push(r.url());
  });
  const button = name => page.getByRole("button", { name, exact:true });
  const select = name => page.getByRole("combobox", { name, exact:true });
  const open = async section => {
    if (width > 930) await page.getByRole("link", { name: sections[section], exact:true }).click();
    else await page.locator(".vl-nav select").selectOption(section);
    await page.waitForFunction(key => document.querySelector(".vl-nav select")?.value === key, section);
    await page.evaluate(() => document.fonts.ready);
  };
  const visible = async (selector, text) => {
    await page.locator(selector).filter({hasText: text}).first().waitFor();
  };
  const csv = async () => {
    const [file] = await Promise.all([page.waitForEvent("download"), button("Export CSV").click()]);
    return await readFile(await file.path(), "utf8");
  };
  const audit = async () => {
    const label = await page.locator("h1").textContent();
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), label + " overflow");
    assert.ok(await page.evaluate(() => Array.from(document.querySelectorAll(".vl-table"))
      .every(t => t.scrollWidth <= t.clientWidth + 1 || (t.tabIndex === 0 && t.getAttribute("aria-label")))), "table cannot be reached");
    assert.doesNotMatch(await page.locator("body").innerText(), /\b(NaN|Infinity|undefined)\b/);
    const a11y = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"]).analyze();
    assert.deepEqual(a11y.violations.map(r => [r.id, r.nodes[0]?.target, r.nodes[0]?.failureSummary]), [], label);
  };
  try {
    await page.goto(url);
    await visible(".vl-study .vl-nav + .vl-intro h1", "fast reversal");
    assert.equal(await page.locator("#reading-copy").count(), 0);
    await page.evaluate(() => document.fonts.ready);
    assert.ok(await page.evaluate(() => [...document.fonts].filter(f => f.status === "loaded").length >= 4));
    // The local build, extracted download and published site have distinct companion filenames.
    const generated = url.endsWith("/intraday-study.html");
    const zipped = url.endsWith("/VolatilityLab-Intraday.html");
    const pdf = generated ? "intraday-study.pdf" : zipped ? "VolatilityLab-Intraday.pdf" : "paper.pdf";
    const archive = generated ? "industry-study.html" : "industry.html";
    const paperLink = await page.locator("a.vl-paper").evaluate(el => el.href);
    const previousLink = await page.getByRole("link", {name:"Industry study", exact:true}).evaluate(el => el.href);
    assert.equal(paperLink, new URL(pdf, url).href);
    assert.equal(previousLink, new URL(archive, url).href);
    const slider = page.getByRole("slider");
    const lastDay = await slider.getAttribute("aria-valuenow");
    const reset = page.getByRole("link", {name:"Reset study",exact:true});
    const checkReset = async () => {
      await visible(".vl-big","+0.185%");
      assert.equal(new URL(page.url()).hash, "#/intraday");
      assert.equal(await page.evaluate(() => window.scrollY), 0, "reset leaves the study at the top");
      assert.ok(await page.locator("h1").evaluate(el => el === document.activeElement), "reset focuses the question");
      assert.equal(await slider.getAttribute("aria-valuenow"), lastDay, "reset clears date inspection");
    };
    await slider.press("Home");
    assert.match(await slider.getAttribute("aria-valuetext"), /1 Jan 2023/);
    // An unchanged route still has transient chart state to clear.
    await reset.focus();
    await reset.press("Enter");
    await checkReset();
    await slider.press("Home");
    await slider.press("ArrowRight");
    assert.match(await slider.getAttribute("aria-valuetext"), /2 Jan 2023/);
    await slider.press("End");
    assert.match(await slider.getAttribute("aria-valuetext"), /Excluded/);
    await slider.press("ArrowLeft");
    assert.match(await slider.getAttribute("aria-valuetext"), /30 Dec 2025/);
    await audit();
    // The narrow plot has fewer screen pixels than dates. The buttons reach every date,
    // including excluded dates, without dragging or connecting a physical keyboard.
    const previous = button("Previous point");
    const next = button("Next point");
    const readout = page.locator(".vl-inspect");
    await slider.press("Home");
    assert.equal(await previous.getAttribute("aria-disabled"), "true");
    await next.press("Enter");
    assert.equal(await slider.getAttribute("aria-valuenow"), "1");
    assert.match(await readout.textContent(), /2 Jan 2023/);
    await previous.press("Space");
    assert.equal(await slider.getAttribute("aria-valuenow"), "0");
    await previous.press("Enter");
    assert.equal(await slider.getAttribute("aria-valuenow"), "0");
    await slider.press("End");
    assert.equal(await next.getAttribute("aria-disabled"), "true");
    const step = control => touch ? control.tap() : control.click();
    await step(previous);
    assert.match(await slider.getAttribute("aria-valuetext"), /30 Dec 2025/);
    await step(next);
    assert.match(await slider.getAttribute("aria-valuetext"), /31 Dec 2025, Excluded/);
    assert.match(await readout.textContent(), /Excluded/);
    const announcement = page.locator(".vl-trace [role=status]");
    assert.equal(await announcement.textContent(), await slider.getAttribute("aria-valuetext"));
    await step(previous);
    const ranking = page.getByRole("table", { name: "Loss ranking" });
    assert.deepEqual(await ranking.locator("thead th").allTextContents(), ["Model", "QLIKE", "Direct MAE", "Median MAE"]);
    assert.deepEqual(await ranking.locator("tbody tr").first().locator("td").allTextContents(), ["0.44470", "21.366", "17.331"]);
    assert.equal(await page.locator('a[href$="/point-loss.md"]').count(), 1);
    const bootstrap = page.locator("p.vl-note").filter({ hasText: "Why pair the dates?" });
    assert.equal(await bootstrap.locator('a[href$="/bootstrap.md"]').count(), 1);
    assert.deepEqual(await bootstrap.locator("strong").allTextContents(), ["0.000969516", "0.000982334", "0.036599534", "37.75×"]);
    await ranking.getByRole("button", { name: "Jump" }).click();
    await visible(".vl-readout", "Relative loss reduction vs Jump");
    await ranking.getByRole("button", { name: "Controls" }).click();
    await visible(".vl-readout", "Relative loss reduction vs Controls");
    const pairingScores = page.getByRole("table", { name: "Loss reduction after separating the two terms" });
    await visible(".vl-stat", "+0.072");
    await button("Swap unwinds").click();
    await visible(".vl-stat", "−0.072");
    await visible(".vl-stat", "0.078");
    assert.equal(await page.locator(".vl-match").getAttribute("aria-label"), "Pressure 0.9 pairs with 20% unwind. Pressure 0.1 pairs with 80% unwind.");
    await page.reload();
    await visible(".vl-stat", "−0.072");
    for (const [period, title] of [["primary", "2023–25"], ["transport", "Jan–Nov 2026"]]) {
      await button(title).click();
      for (const h of ["1", "6"]) {
        await button(h === "1" ? "1 hour" : "6 hours").click();
        const panel = results.periods[period].panels[h];
        const ranked = Object.keys(panel.means).sort((a, b) => panel.means[a] - panel.means[b]);
        assert.equal(ranked.length, 6);
        const cells = ranked.flatMap(k => [
          labels[k], panel.means[k].toFixed(5), panel.mae_pp[k].toFixed(3),
          (panel.distributions[k].pinball.q50 / 0.5).toFixed(3),
        ]);
        assert.deepEqual(await ranking.locator("tbody :is(th, td)").allTextContents(), cells, period + " " + h + "h");
        if (period === "primary" && h === "6") {
          assert.deepEqual(await bootstrap.locator("strong").allTextContents(), ["0.000140731", "0.000139341", "0.049501053", "351.74×"]);
        }
        const m = pairing.periods[period][h];
        const all = [m,...Object.values(m.markets)];
        const values = all.flatMap(r => [r.product_vs_reversal,r.split_vs_product].map(v => signed(v,4)+"%"));
        assert.deepEqual(await pairingScores.locator("td").allTextContents(), values);
      }
    }
    await button("Original").click();
    await button("Omit one").click();
    await visible(".vl-bar","Excl. XRP");
    await button("Jan–Nov 2026").click();
    await button("6 hours").click();
    for (const vs of references) {
      await select("Compare Reversal with").selectOption(vs);
      const result = results.periods.transport.panels["6"].contrasts[vs];
      await visible(".vl-big", signed(result.pct) + "%");
    }
    const settings = selection({period:"transport", h:"6", vs:"trailing"});
    assert.match(await bootstrap.innerText(), /Trailing 24h minus Reversal/);
    assert.deepEqual(await bootstrap.locator("strong").allTextContents(), ["0.026257453", "0.026389689", "0.050798096", "1.93×"]);
    assert.equal(await csv(),dailyCSV(history(packet.csv, settings),settings));
    await page.reload();
    await visible(".vl-drawing","Trailing 24h");
    await visible(".vl-bar", "Excl. XRP");
    await open("liquidity");
    await button("Also require later quotes").click();
    await button("Spaced events").click();
    await button("0.5 seconds").click();
    await visible("tbody","455");
    await audit();
    await open("holdout");
    await button("ADA").click();
    await visible("h2","without ADA");
    await button("Omit shock").click();
    await visible(".vl-callout","0.280");
    await button("Omit placebo").click();
    await visible(".vl-callout","135.553");
    await visible(".vl-callout","17.109%");
    await visible(".vl-callout","0.220%");
    await button("Levels").click();
    await visible(".vl-callout","16.569%");
    await visible("tbody","3,801 / 7,659");
    await visible("p","0 of the final 26");
    assert.match(page.url(),/warning=levels/);
    await button("Gap").click();
    await visible("tbody","666 / 1,188");
    await visible("p","2 of 8 improved");
    await visible("tbody", "+16.7926%");
    await visible(".vl-callout", "costs 0.0896");
    await button("Shock").click();
    await visible(".vl-callout", "saves 0.8437");
    await visible("p", "to 2.0000");
    await button("Missing").click();
    await visible(".vl-callout", "charge stands");
    await visible("p", "unchanged at 1.0000");
    await button("Skip shock week").click();
    await visible("tbody", "+0.0102%");
    await button("2022 sensitivity").click();
    await visible("tbody", "−0.0061%");
    await visible("p", "70,040 six-hour scores");
    assert.match(page.url(), /reserveSample=earlier/);
    assert.match(page.url(), /outcome=missing/);
    await button("2023–Nov 2026").click();
    await button("Quiet").click();
    await visible(".vl-callout","117.052 to 45.089");
    await visible("p","0.79%");
    await button("5 minutes").click();
    await visible("p","0.00119%");
    const phases = page.getByRole("slider", { name: "Realised variance by offset percentile" });
    await phases.press("Home");
    assert.match(await phases.getAttribute("aria-valuetext"), /0\.07867/);
    await phases.press("End");
    assert.match(await phases.getAttribute("aria-valuetext"), /1\.46222/);
    const [curve] = await Promise.all([page.waitForEvent("download"), button("Export percentiles").click()]);
    const values = (await readFile(await curve.path(),"utf8")).trimEnd().split("\n");
    assert.equal(values.length,102);
    assert.ok(values[51].startsWith("300,50,0.3925244"));
    await select("Six-hour model").selectOption("restricted");
    await visible(".vl-callout","0.630 to 0.556");
    const selected = page.url();
    assert.ok(selected.includes("refit=restricted") && selected.includes("spacing=300"));
    const skip = page.getByRole("link", { name: "Skip to results" });
    await skip.focus();
    await skip.press("Enter");
    assert.equal(await page.evaluate(() => document.activeElement.id), "vl-content");
    assert.equal(page.url(), selected, "skip link changed the shared study URL");
    await audit();
    await open("venue");
    await visible(".vl-big","103.543");
    await audit();
    await button("1 min").click();
    await visible("h2","One-minute comparison unresolved");
    assert.equal(await button("Export CSV").count(), 0);
    await audit();
    await button("View the five-minute comparison →").click();
    await page.getByRole("button", { name:/Binance fit, Bybit inputs/ }).click();
    await visible(".vl-big","47.744");
    await button("Bybit").click();
    await visible(".vl-big","48.310");
    await page.getByRole("button", { name:/Bybit fit, Bybit inputs/ }).press("Enter");
    await visible(".vl-big","32.051");
    await visible(".vl-callout","0.2978");
    for (const grid of ["5","15"]) {
      await button(grid + " min").click();
      for (const tie of ["last","first"]) {
        await select("Final timestamp tie on Bybit").selectOption(tie);
        for (const [k,caption] of [["full","Full week"],["exposed","First 142"],["after","Final 26"]]) {
          await button(caption).click();
          const section = venue.grids[grid][tie].periods[k];
          for (const [code,label] of [["B","Binance"],["Y","Bybit"]]) {
            await button(label).click();
            const values = ["BB","BY","YB","YY"].map(key => section.losses[key+code].toFixed(3));
            await visible(".vl-big", values[3]);
            assert.deepEqual(await page.locator(".vl-matrix button").allTextContents(),values);
          }
        }
      }
    }
    const cells = (await csv()).trim().split("\n");
    assert.equal(cells.length, 9);
    assert.ok(cells[8].startsWith("15,first,after,26,Bybit,Bybit,Bybit,"));
    assert.equal(+cells[8].split(",")[7], venue.grids["15"].first.periods.after.losses.YYY);
    await audit();
    await open("constraint");
    await visible(".vl-big", "+0.143%");
    await button("HAR").click();
    await visible(".vl-big", "−0.664%");
    await button("Stress & aftermath").click();
    await visible(".vl-big", "+9.523%");
    assert.equal((await csv()).trim().split("\n").length, 427);
    await button("Controls").click();
    await visible(".vl-callout", "104.1%");
    await audit();
    await open("universe");
    await visible(".vl-big", "−0.0303%");
    await visible(".vl-readout", "362,088");
    await audit();
    await button("At end").click();
    await visible(".vl-big", "−0.0258%");
    await button("Ended early").click();
    await visible(".vl-big", "−0.1484%");
    const coverage = page.getByRole("slider", { name:"Inspect the market selection results by date" });
    await coverage.press("End");
    assert.match(await coverage.getAttribute("aria-valuetext"), /No complete market-days/);
    const output = (await csv()).trimEnd().split("\n");
    assert.equal(output.length, 1431);
    assert.equal(output.at(-1), "2026-11-30,6,other,reversal_vs_controls,0,,,,");
    assert.equal(output.slice(1).reduce((n,r) => n + Number(r.split(",")[4]), 0), 949);
    await select("Six-hour comparison").selectOption("restricted_vs_har");
    await visible(".vl-big", "−1.5109%");
    await button("Show All 12").click();
    await visible(".vl-big", "+2.9921%");
    assert.equal(await page.locator("svg.vl-coverage").count(), 12);
    await audit();
    await open("intervals");
    await select("State at cutoff").selectOption("high");
    await button("90%").click();
    await select("Model").selectOption("jump");
    const dist = results.periods.transport.panels["6"].by_state.high.jump;
    await visible(".vl-figures",pct(dist.coverage["90"].rate));
    await visible("tbody", "77.09%");
    await visible(".vl-slab", "The two historical samples are identical");
    await audit();
    await open("costs");
    await select("Model").selectOption("reversal");
    await button("2023–25").click();
    await button("10").click();
    await visible(".vl-big","−50.46%");
    await button("Show 5 pp band path at 5 bp").click();
    const alt = account(selection({band:"on"})).selected;
    await visible(".vl-big",signed(alt.mean.return_pct,2)+"%");
    const reports = (await csv()).trim().split("\n");
    assert.equal(reports.length, 25);
    assert.ok(reports.at(-1).startsWith("primary,reversal,5,5,XRPUSDT,"));
    await audit();
    await button("1,000,000").click();
    await visible("p", "47.78%");
    await select("Quote dates").selectOption("transport");
    await visible("p", "43.45%");
    await select("Quote dates").selectOption("all");
    await button("10,000").click();
    await visible("p", "97.74%");
    await open("record");
    await select("Market").selectOption("SOLUSDT");
    await select("Model").selectOption("har");
    await button("1 hour").click();
    const expected = pilot(packet, selection({asset:"SOLUSDT", model:"har"}));
    await visible("p", labels.har + "’s variance");
    for (const [i, r] of expected.entries()) {
      const tr = page.locator("tbody tr").nth(i);
      assert.ok((await tr.innerText()).includes(pct(r.point)));
      assert.ok((await tr.innerText()).includes(r.actual ? pct(Math.sqrt(r.actual.variance)) : "Pending"));
      if (r.receipt) assert.ok(await tr.locator('a[href*="actions/runs/' + r.receipt.run + '"]').count());
    }
    if (width === 320) {
      // Moving to the next row can put a focused link entirely behind the sticky first column.
      const region = page.getByRole("region", { name: "Publications and outcomes, horizontally scrollable" });
      for (const narrow of [500, width]) {
        await page.setViewportSize({ width:narrow, height:900 });
        await region.focus();
        const links = region.getByRole("link");
        const n = Math.min(6, await links.count());
        assert.ok(n >= 4);
        // macOS WebKit uses Option-Tab to include links in its focus order.
        const forward = engine === "webkit" && process.platform === "darwin" ? "Alt+Tab" : "Tab";
        for (const key of [forward, "Shift+" + forward]) {
          const order = Array.from({length:n}, (_,i) => i);
          for (const i of key === forward ? order : order.reverse().slice(1)) {
            await page.keyboard.press(key);
            assert.ok(await links.nth(i).evaluate(a => {
              const cell = a.getBoundingClientRect();
              const left = a.closest("tr").firstElementChild.getBoundingClientRect().right;
              const right = a.closest(".vl-table").getBoundingClientRect().right;
              return a === document.activeElement && cell.left >= left && cell.right <= right;
            }), `${narrow}px: ${key} obscured link ${i}`);
          }
        }
      }
    }
    await visible("p","19 distinct hours");
    assert.ok(await page.locator('a[href$="/pilot-results.md"]').count());
    const lines = (await csv()).trim().split("\n");
    assert.equal(lines.length, expected.length + 1);
    assert.ok(lines.at(-1).endsWith(expected.at(-1).issue.hash));
    await visible("p","288 model scores across 48 cases");
    await visible(".vl-window", "38m 38s");
    assert.equal(await page.locator(".vl-window[role=img]").count(), 6);
    await button("6 hours").click();
    await visible("p","share five");
    const windows = page.locator(".vl-window[role=img]");
    assert.match(await windows.nth(4).getAttribute("aria-label"), /^18:00 to 00:00 next day UTC/);
    assert.match(await windows.nth(5).getAttribute("aria-label"), /^19:00 to 01:00 next day UTC/);
    const [file] = await Promise.all([page.waitForEvent("download"), button("Export all forecasts").click()]);
    assert.equal(await readFile(await file.path(),"utf8"),pilotCSV(packet,selection({}),true));
    await audit();
    await open("methods");
    await page.locator("summary").filter({hasText:"Individual offline checks"}).press("Enter");
    await visible("pre","scripts/audit_intraday.py");
    await visible("pre","scripts/point_loss.py");
    await visible("pre","scripts/observation_schedule.py");
    for (const doc of ["point-loss.md", "schedule.md"]) {
      assert.equal(await page.locator(`.vl-links a[href$="/${doc}"]`).count(), 1);
    }
    await open("record");
    const tryShifts = button("Try all 24 shifts on historical dates →");
    const clock = page.getByRole("region", { name: "Can six starts represent a full day?" });
    const verifyClock = async (period, h, shift) => {
      const sample = observations.periods[period][h];
      const difference = sample.sum[shift] / sample.days;
      const gap = sample.mean + difference;
      const hours = observations.hours.map(t => String((t + shift) % 24).padStart(2, "0")).sort();
      await clock.getByRole("status").getByText(signed(gap, 7), { exact:true }).waitFor();
      assert.deepEqual(await clock.locator(".vl-stat b").allTextContents(), [sample.mean, gap, difference].map(v => signed(v, 7)));
      assert.equal((await clock.locator(".vl-callout").innerText()).includes("ranking reverses"), sample.mean * gap < 0);
      assert.equal(await clock.locator(".vl-hours span").count(), 24);
      assert.deepEqual(await clock.locator('[data-selected="true"]').allTextContents(), hours);
      const label = "Selected starts in UTC. " + hours.map(t => t + ":00").join(", ");
      assert.equal(await clock.getByRole("img").getAttribute("aria-label"), label);
      assert.equal(await select("Shift UTC starts by").inputValue(), String(shift));
    };
    const checkLanding = async () => {
      await clock.waitFor();
      assert.ok(await page.locator("#vl-content").evaluate(el => el === document.activeElement));
      assert.ok(await clock.evaluate(el => {
        const top = el.getBoundingClientRect().top;
        return top >= -1 && top < 40;
      }), "the clock opens at the top of the viewport");
    };
    await tryShifts.click();
    await checkLanding();
    await verifyClock("primary", "6", 0);
    await select("Shift UTC starts by").selectOption("22");
    await open("record");
    assert.match(page.url(), /shift=22/);
    await button("1 hour").click();
    await tryShifts.press("Enter");
    await checkLanding();
    await verifyClock("primary", "1", 0);
    await button("−1 h, shift one hour earlier").press("Enter");
    await verifyClock("primary", "1", 23);
    await button("+1 h, shift one hour later").press("Space");
    await verifyClock("primary", "1", 0);
    for (const [period, title, h, shift, errors] of [
      ["primary", "2023–25", "1", 1, ["0.0013141", "0.0017648", "0.0017664"]],
      ["primary", "2023–25", "6", 2, ["0.0003663", "0.0003057", "0.0003064"]],
      ["transport", "Jan–Nov 2026", "1", 2, ["0.0004575", "0.0004344", "0.0004292"]],
      ["transport", "Jan–Nov 2026", "6", 5, ["0.0001611", "0.0001949", "0.0001946"]],
    ]) {
      await button(title).click();
      await button(h === "1" ? "1 hour" : "6 hours").click();
      await select("Shift UTC starts by").selectOption(String(shift));
      await verifyClock(period, h, shift);
      assert.deepEqual(await clock.getByRole("cell").allTextContents(), errors);
    }
    assert.match(page.url(), /shift=5/);
    await page.reload();
    await verifyClock("transport", "6", 5);
    assert.equal(await page.getByRole("link", { name:"Offline study ZIP" }).count(), online ? 1 : 0);
    await button("4").click();
    await visible("tbody","17.11×");
    await visible("strong","6.97% less time");
    await audit();
    await page.goBack();
    await page.getByRole("button", {name:"1", exact:true, pressed:true}).waitFor();
    assert.equal(await button("1").getAttribute("aria-pressed"), "true");
    await reset.click();
    await checkReset();
    await slider.press("Home");
    await page.locator(".vl-wordmark").click();
    await checkReset();
    assert.deepEqual(issues,[]);
    console.log(engine, width, "passed all sections, history, keyboard, downloads, layout and accessibility");
  } catch (error) {
    console.error(engine, width, page.url().split("#").at(-1).slice(-140), issues);
    throw error;
  } finally {
    await context.close();
  }
}

try {
  await checkReadingCopy();
  for (const width of [320, 1440]) await run(width);
} finally {
  await browser.close();
}
