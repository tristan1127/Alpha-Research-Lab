// Run with Playwright Core and Chrome, or set ARL_UI_ENGINE=webkit.
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs/promises");
const { chromium, webkit } = require("playwright-core");

const staticDir = path.resolve(__dirname, "../../web/static");
const base = "http://alpha-ui.test";
const dataFile = "/fixture/TEST_D1 <archive>.parquet";
const dataset = {
  data_file: dataFile, filename: "TEST_D1 <archive>.parquet", symbol: "TEST",
  timeframe: "D1", bars: 2200, years_h1: 8, valid: true,
};
const strategy = {
  strategy_file: "/fixture/best_TEST.json", filename: "best_TEST.json", symbol: "TEST",
  timeframe: "D1", best_score: 1.25, data_file: dataFile, data_file_exists: true,
  formula_decoded: "CLOSE → <img src=x onerror=alert(1)>", vocab_version: "test-only", valid: true,
};
const progress = {
  symbol: "TEST", status: "completed", current_step: 20, train_steps: 20,
  has_strategy: true, has_checkpoint: true, val_score: .12, best_score: 1.25, history_total_seconds: 120,
};
const sampleEquity = {
  labels: ["2025-01-21 00:00", "2025-03-21 00:00", "2025-07-21 00:00", "2025-09-21 00:00", "2025-11-21 00:00"],
  symbols: { TEST: { equity: [1, 1.1, .89, 1.03, 1.02], rolling_sharpe: [null, null, 1.05, 0.9, 0.8] } },
  initial_equity: 1, rolling_window: 3, accounting_version: "fixture",
};
const stats = { total_return: .02, sharpe: .8, n_trades: 2, win_rate: .5, max_drawdown: -.19, cost_rate: .0004 };
const sampleReport = {
  focus_symbol: "TEST", accounting_version: "fixture", evaluation_role: "exploratory_in_sample_not_final_holdout",
  symbols: { TEST: stats }, portfolio: stats,
};

async function fixture(browser, populated, options = {}) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 980 }, ...options });
  const failures = [];
  const writes = [];
  const reads = [];
  const initialJob = { state: "completed", symbol: dataset.symbol, timeframe: dataset.timeframe,
    data_file: dataFile, started_at: "2025-11-21T10:00:00Z", finished_at: "2025-11-21T10:01:00Z",
    artifact_dir: "/fixture/web/run_test", log_path: "/fixture/training.log" };
  const sampleWatch = { id: "mt5:TEST:1h:best_TEST", source: "mt5", symbol: "TEST", timeframe: "1h",
    state: "pending", strategy_name: "best_TEST" };
  let chosen = populated ? dataset : null;
  let picked = populated ? strategy : null;
  let training = populated ? initialJob : null;
  let backtest = null;
  let running = false;
  let watches = populated ? [sampleWatch] : [];
  let cancelPicker = false;
  let legacyEquity = false;
  let unavailable = null;

  await context.route("**/*", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin !== base) {
      failures.push(`Unexpected outbound request: ${url.origin}`);
      return route.abort();
    }
    const endpoint = url.pathname;
    if (endpoint === "/") return route.fulfill({ path: path.join(staticDir, "index.html") });
    if (endpoint.startsWith("/static/")) return route.fulfill({ path: path.join(staticDir, endpoint.slice(8)) });
    if (endpoint === "/favicon.ico") return route.fulfill({ path: path.join(staticDir, "favicon.ico") });
    if (endpoint === unavailable) return route.fulfill({ status: 503, json: { detail: "Fixture unavailable" } });

    const method = request.method();
    const trainingStatus = { active: training?.state === "running", job: training, log_tail: training ? ["Fixture training log"] : [] };
    if (method !== "GET") writes.push([method, endpoint, request.postData()]);
    else reads.push(url.pathname + url.search);
    if (method === "POST") {
      switch (endpoint) {
        case "/api/data-file/browse":
          if (cancelPicker) return route.fulfill({ json: { ok: false, cancelled: true } });
          chosen = dataset;
          return route.fulfill({ json: { ok: true, ...chosen } });
        case "/api/strategy-file/browse":
        case "/api/strategy-file/sync-best":
          picked = strategy;
          return route.fulfill({ json: { ok: true, ...strategy } });
        case "/api/training/start":
          training = { ...initialJob, state: "running", finished_at: null };
          return route.fulfill({ json: { ok: true, job: training, data_file: dataset } });
        case "/api/training/stop":
          training = { ...training, state: "stopped", finished_at: "2025-11-21T10:01:00Z" };
          return route.fulfill({ json: { ok: true, training: { active: false, job: training }, strategy_file: strategy } });
        case "/api/training/import":
          return route.fulfill({ json: { ok: true, symbol: "TEST" } });
        case "/api/backtest/start":
          backtest = { symbol: "TEST", state: "running", started_at: "2025-11-21T10:00:00Z" };
          return route.fulfill({ json: { ok: true, job: backtest, strategy_file: strategy } });
        case "/api/backtest/stop":
          backtest = { ...backtest, state: "stopped" };
          return route.fulfill({ json: { ok: true } });
        case "/api/ai/analyze-training":
          return route.fulfill({ contentType: "text/event-stream", body: [
            { type: "meta", provider: "fixture", symbol: "TEST", prior_count: 2 },
            { type: "delta", text: "Local fixture text" },
            { type: "done", answer: "Local fixture text" },
          ].map((event) => `data: ${JSON.stringify(event)}\n\n`).join("") });
        case "/api/realtime/tradingview/probe":
          return route.fulfill({ json: { ok: false, message: "TV_CONNECTIVITY_BLOCKED" } });
        case "/api/realtime/start":
          running = true;
          return route.fulfill({ json: { ok: true } });
        case "/api/realtime/stop":
          running = false;
          return route.fulfill({ json: { ok: true } });
        case "/api/realtime/watch":
          running = true;
          watches = [sampleWatch];
          return route.fulfill({ json: { ok: true } });
        case "/api/realtime/unwatch":
          watches = [];
          return route.fulfill({ json: { ok: true } });
        case "/api/realtime/feishu/test":
          return route.fulfill({ json: { ok: true } });
      }
    }
    const entries = {
      "/api/config?redact=true": { train_steps: 20, batch_size: 8, device: "cpu", bt_commission_pct: .02,
        bt_slippage_pct: .01, data_file: chosen, strategy_file: picked, has_ai_api_key: populated },
      "/api/overview": { data_file: chosen, progress: populated ? progress : null, training: trainingStatus },
      "/api/strategies": { strategies: populated ? [{ ...strategy, file: "best_TEST.json" }] : [] },
      "/api/training/status": trainingStatus,
      "/api/symbols/TEST": { symbol: "TEST", history: { step: [1, 10, 20], best_score: [.1, .5, 1.25], val_score: [.02, .06, .12] },
        formula_decoded: strategy.formula_decoded },
      "/api/v1/report": { status: "not_run", scope: "synthetic_only" },
      "/api/backtest/status": { active: backtest?.state === "running", job: backtest, phase: "compute", phase_index: 4, phase_total: 7 },
      "/api/backtest/report": { available: populated, report: populated ? sampleReport : null, charts: [] },
      "/api/backtest/equity": { available: populated, focus_symbol: "TEST",
        data: populated ? (legacyEquity ? { ...sampleEquity, labels: null } : sampleEquity) : null },
      "/api/debug/logs": { error_log: "/fixture/errors.log", server_log: "/fixture/server.log",
        error_tail: ["[2026-11-20 04:02:00 UTC] GET /favicon.ico → HTTP 404"],
        server_tail: ["2026-11-21 21:05:00,000 [INFO] GET /api/overview → HTTP 200"] },
      "/api/settings?redact=true": { ok: true, debug_mode: true },
      "/api/ai/providers": { providers: [{ id: "openclaw", available: true, gateway_reachable: false }] },
      "/api/realtime/status": { running, count: watches.length, watches, server_time: Date.now() / 1000 },
      "/api/realtime/sources": { min_exposure: .05, sources: [
        { id: "mt5", label: "MT5", available: true, timeframes: ["1h", "4h"], presets: ["TEST"] },
        { id: "tradingview", label: "TradingView", available: true, timeframes: ["1h"], presets: ["TEST"] },
      ] },
      "/api/realtime/strategies": { strategies: [strategy] },
      "/api/realtime/feishu?redact=true": { enabled: false },
    };
    const entry = endpoint === "/api/config" || endpoint === "/api/settings" || endpoint === "/api/realtime/feishu"
      ? endpoint + url.search : endpoint;
    if (entry in entries) return route.fulfill({ json: entries[entry] });
    if (endpoint.endsWith("/export")) {
      return route.fulfill({ headers: { "Content-Disposition": 'attachment; filename="fixture.export"' }, body: "test-only" });
    }
    failures.push(`Unhandled request: ${method} ${endpoint}`);
    return route.fulfill({ status: 404, json: { detail: "Unhandled fixture route" } });
  });

  const page = await context.newPage();
  page.on("pageerror", (err) => failures.push(err.message));
  page.on("console", (message) => {
    if (message.type() === "error" && !unavailable) failures.push(message.text());
  });
  page.on("dialog", (dialog) => {
    if (dialog.type() === "confirm") return dialog.accept();
    failures.push(`Unexpected browser dialog: ${dialog.message()}`);
    return dialog.dismiss();
  });
  await page.goto(base + "/");
  return {
    page, context, failures, writes, reads,
    cancelPicker: (next) => { cancelPicker = next; },
    legacyEquity: () => { legacyEquity = true; },
    unavailable: (next) => { unavailable = next; },
  };
}

async function until(page, selector, expected) {
  await page.waitForFunction(({ selector, expected }) => document.querySelector(selector)?.textContent.includes(expected), { selector, expected });
}

async function jump(page, pageId) {
  await page.locator(`[data-page="${pageId}"]`).click();
  await page.locator(`#page-${pageId}.active`).waitFor();
}

async function checkReadability(page) {
  const failures = await page.evaluate(() => {
    const rgba = (color) => color.match(/[\d.]+/g).map(Number);
    const blend = (fg, bg) => fg.slice(0, 3).map((c, i) => c * (fg[3] ?? 1) + bg[i] * (1 - (fg[3] ?? 1)));
    const luminance = (color) => color.slice(0, 3).map((c) => {
      c /= 255;
      return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4;
    }).reduce((total, c, i) => total + c * [.2126, .7152, .0722][i], 0);
    const failures = [];
    for (const el of document.querySelectorAll("body *")) {
      if (!el.checkVisibility() || el.closest(":disabled, svg, .icon-library")) continue;
      const text = [...el.childNodes].some((node) => node.nodeType === Node.TEXT_NODE && node.textContent.trim());
      if (!text && !el.matches("input[placeholder]")) continue;
      const ancestry = [];
      for (let parent = el; parent; parent = parent.parentElement) ancestry.unshift(parent);
      const bg = ancestry.reduce((bg, node) => blend(rgba(getComputedStyle(node).backgroundColor), bg), [255, 255, 255]);
      const style = getComputedStyle(el, el.matches("input[placeholder]") ? "::placeholder" : null);
      const fg = blend(rgba(style.color), bg);
      const light = [luminance(fg), luminance(bg)].sort((a, b) => b - a);
      const contrast = (light[0] + .05) / (light[1] + .05);
      const large = parseFloat(style.fontSize) >= 24 || parseFloat(style.fontSize) >= 18.66 && Number(style.fontWeight) >= 700;
      if (contrast < (large ? 3 : 4.5)) failures.push(`${el.id || el.className || el.tagName}: ${contrast.toFixed(2)} (${style.color} on ${bg.join(", ")})`);
    }
    return failures;
  });
  assert.deepEqual(failures, [], "Text contrast");
}

async function takeScreenshots(page) {
  const out = process.env.ARL_UI_SCREENSHOTS;
  if (!out) return;
  await fs.mkdir(out, { recursive: true });
  const capture = (name) => page.screenshot({ path: path.join(out, `${name}.png`), fullPage: true, animations: "disabled" });
  await capture("overview-light-zh");
  await page.locator("#language").selectOption("en");
  await capture("overview-light-en");
  await page.locator(".top-actions [data-mode=dark]").click();
  await capture("overview-dark-en");
  await page.locator(".top-actions [data-mode=light]").click();
  await page.locator("#language").selectOption("zh-CN");
  await page.setViewportSize({ width: 390, height: 844 });
  await jump(page, "train");
  await capture("experiments-mobile-zh");
  await jump(page, "overview");
  await capture("overview-mobile-zh");
}

async function emptyWorkspace(browser) {
  const fixtureState = await fixture(browser, false, { reducedMotion: "reduce", colorScheme: "dark" });
  const { page, context, failures, reads, writes } = fixtureState;
  await until(page, "#overviewChartEmpty", "本地报告");
  assert.equal(await page.locator("html").getAttribute("lang"), "zh-CN");
  assert.equal(await page.locator("html").getAttribute("data-theme"), "light");
  assert.deepEqual(writes, []);
  assert.equal(await page.locator("#overviewSteps").textContent(), "—");
  assert.equal(await page.locator("#overviewFactors").textContent(), "0");
  assert.equal(await page.locator("#overviewValidation").textContent(), "—");
  assert.equal(await page.locator("[data-dialog=appearance]").count(), 1);
  assert.equal(await page.locator(".stat .icon, #today, .brand small").count(), 0);
  assert.equal(await page.locator("#overviewReportSource").isVisible(), false);
  assert.equal(await page.locator("#overviewTrainingNote").isVisible(), false);
  assert.equal(await page.locator("#overviewDatasetNote").isVisible(), false);
  assert.equal(await page.locator("html").getAttribute("data-accent"), "clay");
  assert.ok((await page.locator(".status-strip").boundingBox()).height < 50);
  assert.ok(reads.includes("/api/config?redact=true"));
  assert.ok(reads.every((url) => !url.includes("holdout") && !url.includes("/realtime/") && !url.includes("/ai/")));
  await takeScreenshots(page);
  await jump(page, "overview");
  const pages = {
    overview: ["你的研究", "Your research"], train: ["实验管理", "Experiments"],
    factors: ["因子", "Factor"], backtest: ["回测", "Backtest"],
    datasets: ["数据来源", "Data, with"], audit: ["研究证据", "Evidence and"],
  };
  for (const width of [1440, 1024, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 900 });
    for (const [id, [zh, en]] of Object.entries(pages)) {
      await jump(page, id);
      await page.locator("#language").selectOption("zh-CN");
      await until(page, ".page.active h1", zh);
      await page.locator("#language").selectOption("en");
      await until(page, ".page.active h1", en);
      assert.equal(await page.locator(".page.active").getAttribute("id"), `page-${id}`);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `Unexpected overflow: ${id} at ${width}`);
      for (const theme of ["dark", "light"]) {
        await page.locator(`.top-actions [data-mode=${theme}]`).click();
        await checkReadability(page);
      }
    }
  }
  await jump(page, "backtest");
  assert.equal(await page.locator("#btChartsHint").isVisible(), false);
  assert.equal(await page.locator("#btPortfolioHint").isVisible(), false);
  assert.equal(await page.locator("#btTableHint").isVisible(), false);
  await page.setViewportSize({ width: 1440, height: 450 });
  await page.evaluate(() => window.scrollTo(0, 500));
  assert.equal(Math.round((await page.locator(".rail").boundingBox()).y), 24);
  assert.equal(Math.round((await page.locator(".topbar").boundingBox()).y), 24);
  await page.locator(".rail").evaluate((el) => { el.scrollTop = el.scrollHeight; });
  const railStatus = await page.locator(".rail-status").boundingBox();
  assert.ok(railStatus.y >= 24 && railStatus.y + railStatus.height <= 427, "Short-window sidebar remains scrollable");
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => matchMedia("(prefers-reduced-motion: reduce)").matches), true);
  const glass = await page.locator(".topbar").evaluate((el) => ({
    color: getComputedStyle(el).backgroundColor, blur: getComputedStyle(el).backdropFilter,
  }));
  assert.match(glass.color, /rgba/);
  assert.match(glass.blur, /blur/);
  if (browser.browserType().name() === "chromium") {
    const session = await context.newCDPSession(page);
    await session.send("Emulation.setEmulatedMedia", {
      features: [{ name: "prefers-reduced-transparency", value: "reduce" }],
    });
    await page.waitForFunction(() => matchMedia("(prefers-reduced-transparency: reduce)").matches);
    await page.waitForFunction(() => getComputedStyle(document.querySelector(".topbar")).backdropFilter === "none");
    await session.send("Emulation.setEmulatedMedia", { features: [] });
    await session.detach();
    await page.emulateMedia({ colorScheme: "dark", reducedMotion: "reduce" });
  }
  await page.locator(".top-actions [data-mode=system]").click();
  assert.equal(await page.locator("html").getAttribute("data-theme"), "dark");
  await page.emulateMedia({ colorScheme: "light" });
  await page.waitForFunction(() => document.documentElement.dataset.theme === "light");
  await page.locator(".top-actions [data-dialog=appearance]").click();
  await page.locator("#appearance").waitFor();
  for (const accent of ["azure", "sage", "graphite", "clay"]) {
    await page.locator(`[data-accent-choice="${accent}"]`).click();
    assert.equal(await page.locator("html").getAttribute("data-accent"), accent);
    for (const theme of ["dark", "light"]) {
      await page.locator(`#appearance [data-mode=${theme}]`).click();
      await checkReadability(page);
    }
  }
  for (const finish of ["soft", "crystal", "solid"]) {
    await page.locator(`[data-material-choice="${finish}"]`).click();
    assert.equal(await page.locator("html").getAttribute("data-material"), finish);
    await checkReadability(page);
  }
  await page.waitForFunction(() => getComputedStyle(document.querySelector(".topbar")).backdropFilter === "none");
  assert.doesNotMatch(await page.locator(".topbar").evaluate((el) => getComputedStyle(el).backgroundColor), /rgba/);
  await page.keyboard.press("Escape");
  assert.equal(await page.locator("#appearance").isVisible(), false);
  await page.keyboard.press("Control+k");
  await page.locator("#commandQuery").fill("factor");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await page.locator("#page-factors.active").waitFor();
  await page.reload();
  await page.locator("[data-page=factors][aria-current=page]").waitFor();
  assert.equal(await page.locator("html").getAttribute("lang"), "en");
  assert.equal(await page.locator("html").getAttribute("data-material"), "solid");
  assert.equal(await page.locator("html").getAttribute("data-accent"), "clay");
  assert.deepEqual(writes, []);
  assert.deepEqual(failures, []);
  await context.close();
  console.log("PASS: empty states, 6 pages × 5 widths × 2 locales, light/dark contrast, short-window sticky/scroll, appearance, keyboard and persistence");
}

async function populatedWorkspace(browser) {
  const f = await fixture(browser, true);
  const { page, context, failures, writes, reads } = f;
  await until(page, "#overviewReportSource", "0.04%");
  await page.locator("#overviewRange").selectOption("3");
  assert.equal(await page.evaluate(() => activeCharts.get("overviewChart").chart.data.labels.length), 2);
  assert.deepEqual(writes, []);
  await jump(page, "train");
  await page.locator("#runSearch").fill("archive");
  await page.locator("#runFilter").selectOption("completed");
  await page.locator("[data-run=job]").click();
  await page.locator("#language").selectOption("en");
  assert.equal(await page.locator("#runSearch").inputValue(), "archive");
  assert.equal(await page.locator("#runFilter").inputValue(), "completed");
  assert.equal(await page.locator("[data-run=job]").getAttribute("aria-pressed"), "true");
  await until(page, "#runDetail", dataFile);
  await until(page, "#chartTitle", "Training curve for TEST");
  await page.locator("#runFilter").selectOption("failed");
  await until(page, "#experimentRows", "No training records match");
  await page.locator("#runFilter").selectOption("all");
  for (const id of ["exportBtn", "exportTrainingBtn"]) {
    const download = page.waitForEvent("download");
    await page.locator(`#${id}`).click();
    assert.equal((await download).suggestedFilename(), "fixture.export");
  }
  await page.locator("#importTrainingFile").setInputFiles({ name: "fixture.zip", mimeType: "application/zip", buffer: Buffer.from("fixture") });
  await until(page, "#trainingNotice", "Training file imported");
  await page.locator("#startBtn").click();
  await page.waitForFunction(() => !document.querySelector("#stopBtn").disabled);
  await page.locator("#stopBtn").click();
  await until(page, "#jobPill", "Stopped");
  await page.locator("#retrainBtn").click();
  await page.waitForFunction(() => !document.querySelector("#stopBtn").disabled);
  assert.ok(writes.some(([method, endpoint, body]) => method === "POST" && endpoint.endsWith("/training/start") && JSON.parse(body).from_scratch));
  await page.locator("#stopBtn").click();
  await until(page, "#jobPill", "Stopped");
  await page.locator("#aiAnalyzeBtn").click();
  await until(page, "#aiAnswerView", "Includes 2 prior");
  await page.locator("#language").selectOption("zh-CN");
  await until(page, "#aiAnswerView", "已纳入前 2 次");
  await until(page, "#aiAnswerView", "Local fixture text");
  assert.equal(JSON.parse(writes.find(([, endpoint]) => endpoint === "/api/ai/analyze-training")[2]).api_key, null);
  await page.locator("#aiApiKeyInput").fill("openclaw");
  await page.locator("#aiProviderCheck").click();
  await until(page, "#aiChannelHint", "当前无法连接其网关");

  await jump(page, "factors");
  await page.locator("[data-factor]").click();
  await until(page, "#factorDetail code", strategy.formula_decoded);
  assert.equal(await page.locator("#factorDetail img").count(), 0);
  await jump(page, "datasets");
  await until(page, "#dataFileCard", dataFile);
  f.cancelPicker(true);
  await page.locator("#browseBtn").click();
  await page.waitForFunction(() => !document.querySelector("#browseBtn").disabled);
  await until(page, "#dataFileCard", dataFile);
  f.cancelPicker(false);
  await page.locator("#browseBtn").click();
  await page.waitForFunction(() => !document.querySelector("#browseBtn").disabled);
  assert.equal(writes.filter(([, endpoint]) => endpoint === "/api/data-file/browse").length, 2);

  const writesBeforeBacktests = writes.length;
  await jump(page, "backtest");
  assert.equal(writes.length, writesBeforeBacktests);
  await page.locator("[data-chart=drawdown]").click();
  assert.equal(await page.locator("#btEquityChart").getAttribute("aria-label"), "回撤");
  assert.ok(await page.evaluate(() => activeCharts.get("btEquityChart").chart.data.datasets[0].data[2] < -.18));
  await page.locator("#btCommissionInput").fill("0.04");
  await page.locator("#btSlippageInput").fill("0.015");
  await page.locator("#language").selectOption("en");
  assert.equal(await page.locator("#btCommissionInput").inputValue(), "0.04");
  await until(page, "#btChartsHint", "Drawdown from sampled equity");
  await until(page, "#btCostSumHint", "0.055%");
  await page.locator("#btBrowseStrategyBtn").click();
  await page.waitForFunction(() => !document.querySelector("#btBrowseStrategyBtn").disabled);
  await page.locator("#btSyncBtn").click();
  await page.waitForFunction(() => !document.querySelector("#btSyncBtn").disabled);
  await page.locator("#btStartBtn").click();
  await until(page, "#btPhaseLabel", "Computing backtest");
  assert.deepEqual(JSON.parse(writes.find(([, endpoint]) => endpoint === "/api/backtest/start")[2]), {
    strategy_file: strategy.strategy_file, commission_pct: .04, slippage_pct: .015,
  });
  f.legacyEquity();
  await page.locator("#btStopBtn").click();
  await until(page, "#btPhaseLabel", "Stopped");
  assert.deepEqual(await page.evaluate(() => activeCharts.get("btEquityChart").chart.data.labels), ["0", "1", "2", "3", "4"]);

  await jump(page, "audit");
  await until(page, "#debugView", "GET /favicon.ico → HTTP 404");
  await until(page, "#auditConnection", "Local service connected");
  assert.equal(await page.locator('link[rel="icon"]').getAttribute("href"), "/favicon.ico");
  await page.evaluate(() => showError("errors.title", new Error("fixture-private-browser-detail")));
  await page.locator("#errorModal").getByRole("button", { name: "Close" }).click();
  await until(page, "#debugView", "Errors from this page session");
  assert.doesNotMatch(await page.locator("#debugView").textContent(), /fixture-private-browser-detail/);
  f.unavailable("/api/debug/logs");
  await page.locator("#refreshLogs").click();
  await until(page, "#auditLogStatus", "Showing the last loaded logs");
  await until(page, "#auditConnection", "Local service connected");
  f.unavailable(null);
  await page.locator("#debugModeCheck").check();
  await until(page, "#debugView", "GET /api/overview → HTTP 200");
  let before = writes.length;
  await page.locator("#page-audit [data-jump=realtime]").click();
  await until(page, "#rtStatusHint", "Paused");
  await page.locator("#rtSourceSelect").selectOption("tradingview");
  await page.locator("#rtStrategySelect").selectOption(strategy.strategy_file);
  const symbol = await page.locator("#rtSymbolInput").inputValue();
  await page.locator("#language").selectOption("zh-CN");
  assert.equal(await page.locator("#rtSourceSelect").inputValue(), "tradingview");
  assert.equal(await page.locator("#rtStrategySelect").inputValue(), strategy.strategy_file);
  assert.equal(await page.locator("#rtSymbolInput").inputValue(), symbol);
  assert.equal(writes.length, before);
  await page.locator("#rtAddBtn").click();
  await page.locator("#tvBlockedModal").waitFor();
  await page.locator("#tvBlockedMt5Btn").click();
  assert.equal(await page.locator("#rtSourceSelect").inputValue(), "mt5");
  await page.locator("#rtResumeBtn").click();
  await until(page, "#rtStatusHint", "运行中");
  await page.locator("#rtPauseBtn").click();
  await until(page, "#rtStatusHint", "已暂停");
  await page.locator("#rtAddBtn").click();
  await until(page, "#rtStatusHint", "运行中");
  await page.locator("[data-remove]").click();
  await until(page, "#rtGrid", "暂无监控项");
  await page.locator("#rtFeishuEnabled").check();
  await page.locator("#rtFeishuSaveBtn").click();
  await until(page, "#rtFeishuHint", "设置已保存");
  await page.locator("#rtFeishuTestBtn").click();
  await until(page, "#rtFeishuHint", "测试消息已发送");
  await page.locator("#rtFeishuClearBtn").click();
  await until(page, "#rtFeishuHint", "已清除保存的飞书凭据");
  assert.ok(reads.includes("/api/realtime/feishu?redact=true"));
  assert.deepEqual(failures, []);
  await context.close();
  console.log("PASS: mocked pickers, training/import/export, local history, factor text safety, report/costs/plots, AI, debug, live watches and Feishu");
}

async function unavailableAndPrivate(browser) {
  const contextOptions = { reducedMotion: "reduce" };
  const f = await fixture(browser, false, contextOptions);
  await until(f.page, "#overviewChartEmpty", "本地报告");
  await f.page.addInitScript(() => {
    Object.defineProperty(window, "localStorage", { get: () => { throw new Error("Storage disabled"); } });
  });
  f.unavailable("/api/overview");
  await f.page.reload();
  await until(f.page, "#connection", "服务暂不可用");
  await f.page.locator("#language").selectOption("en");
  await until(f.page, "#connection", "Service unavailable");
  await f.page.locator(".top-actions [data-mode=dark]").click();
  assert.equal(await f.page.locator("html").getAttribute("data-theme"), "dark");
  assert.deepEqual(f.writes, []);
  assert.deepEqual(f.failures, []);
  await f.context.close();
  console.log("PASS: localized API failure and unavailable localStorage fallback");
}

(async () => {
  const browser = process.env.ARL_UI_ENGINE === "webkit" ? await webkit.launch() : await chromium.launch({ channel: process.env.ARL_UI_CHANNEL || "chrome" });
  try {
    console.log(`Browser ${browser.browserType().name()} ${browser.version()}`);
    await emptyWorkspace(browser);
    await populatedWorkspace(browser);
    await unavailableAndPrivate(browser);
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(error); process.exitCode = 1; });
