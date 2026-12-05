// Run against an isolated local web server; only synthetic API actions are used.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const { chromium } = require("playwright-core");

(async () => {
  const base = process.env.ARL_V1_BASE_URL || "http://127.0.0.1:8876";
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route => new URL(route.request().url()).origin === new URL(base).origin
      ? route.continue() : (errors.push("Unexpected external request"), route.abort()));
    await page.goto(base);
    await page.locator('[data-page="backtest"]').click();
    await page.locator("#v1Run").click();
    await page.locator("#v1Results").waitFor({ state: "visible", timeout: 60000 });
    assert.equal(await page.locator("#v1FactorRows tr").count(), 5);
    assert.equal(await page.locator("#v1PortfolioRows tr").count(), 2);
    const report = await (await page.request.get(`${base}/api/v1/report`)).json();
    assert.equal(report.scope, "synthetic_only");
    assert.equal(report.execution.kill_switch, true);
    assert.ok(Math.abs(report.execution.backtest_nav_difference) < 1e-7);
    await page.locator("#v1Run").click();
    await page.locator("#v1Results").waitFor({ state: "visible", timeout: 60000 });
    assert.equal((await (await page.request.get(`${base}/api/v1/report`)).json()).execution.fills, report.execution.fills);
    await page.locator("#language").selectOption("en");
    assert.match(await page.locator("#v1Status").innerText(), /No live broker validation/);
    const output = process.env.ARL_UI_SCREENSHOTS;
    if (output) {
      await fs.mkdir(output, { recursive: true });
      await page.screenshot({ path: `${output}/v1-desktop.png`, fullPage: true });
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await page.locator("#language").selectOption("zh-CN");
    await page.locator('[data-mode="dark"]').first().click();
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    if (output) await page.screenshot({ path: `${output}/v1-mobile.png`, fullPage: true });
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ status: "passed", fills: report.execution.fills,
      ledger_difference: report.execution.backtest_nav_difference, viewports: [1440, 390], locales: ["en", "zh-CN"] }));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
