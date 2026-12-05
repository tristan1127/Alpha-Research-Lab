const state = {
  strategies: [],
  pending: new Set(),
  clientErrors: [],
  dataEpoch: 0,
  strategyEpoch: 0,
};

const jsonBody = (method, payload) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(payload),
});
const post = (payload) => payload === undefined ? { method: "POST" } : jsonBody("POST", payload);
const selectedSymbol = () => state.dataset?.valid !== false ? state.dataset?.symbol : null;
const exportSymbol = () => selectedSymbol() || state.progress?.symbol;

class RequestError extends Error {
  constructor(status, detail, path) {
    super(typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : `HTTP ${status} · ${path}`);
    this.status = status;
  }
}

async function response(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch (_) {
    const error = new Error();
    error.copy = ["errors.network", { path }];
    throw error;
  }
  if (!res.ok) {
    const error = await res.json().catch(() => ({}));
    throw new RequestError(res.status, error.detail, path);
  }
  return res;
}

async function json(path, options) {
  return (await response(path, options ?? { signal: AbortSignal.timeout(10000) })).json();
}

function showError(key, error) {
  state.error = { key, copy: error?.copy, detail: error?.copy ? "" : error?.message };
  state.clientErrors.push({ key, time: new Date() });
  if (state.clientErrors.length > 80) state.clientErrors.shift();
  renderError();
  renderDebug();
  openDialog("errorModal");
}

function renderError() {
  if (!state.error) return;
  setCopy($("errorModalTitle"), state.error.key);
  if (state.error.copy) setCopy($("errorModalDetail"), ...state.error.copy);
  else setData($("errorModalDetail"), state.error.detail || "");
}

async function action(id, run, errorKey = "errors.title") {
  const button = $(id);
  if (button.disabled || state.pending.has(id)) return;
  state.pending.add(id);
  button.disabled = true;
  renderTrainingControls();
  renderBacktest();
  updateMonitoringButtons();
  try {
    await run();
  } catch (error) {
    showError(errorKey, error);
  } finally {
    state.pending.delete(id);
    button.disabled = false;
    renderTrainingControls();
    renderBacktest();
    updateMonitoringButtons();
  }
}

function bindAction(id, run, errorKey) {
  $(id).addEventListener("click", () => action(id, run, errorKey));
}

let coreRequest;
async function refreshCore() {
  if (coreRequest) return coreRequest;
  const epoch = state.dataEpoch;
  coreRequest = (async () => {
    const [overview, strategies, training] = await Promise.allSettled([
      json("/api/overview"), json("/api/strategies"), json("/api/training/status"),
    ]);
    if (epoch !== state.dataEpoch) return;
    state.overviewLoaded = true;
    state.overviewError = overview.status === "rejected";
    if (overview.status === "fulfilled") {
      state.dataset = overview.value.data_file;
      state.progress = overview.value.progress;
      state.training = overview.value.training;
    }
    if (training.status === "fulfilled") state.training = training.value;
    state.strategiesLoaded = true;
    state.strategiesError = strategies.status === "rejected";
    if (!state.strategiesError) state.strategies = strategies.value.strategies || [];
    renderWorkspace();
    const symbol = state.progress?.symbol || selectedSymbol() || state.training?.job?.symbol;
    const history = symbol
      ? await json(`/api/symbols/${encodeURIComponent(symbol)}`).catch(() => null)
      : null;
    if (epoch !== state.dataEpoch) return;
    state.history = history;
    state.historyError = Boolean(symbol && !history);
    renderTrainingChart();
  })().finally(() => { coreRequest = null; });
  return coreRequest;
}

async function loadConfig() {
  const epoch = state.dataEpoch;
  const strategyEpoch = state.strategyEpoch;
  try {
    const cfg = await json("/api/config?redact=true");
    state.config = cfg;
    if (epoch === state.dataEpoch && !state.overviewLoaded) state.dataset = cfg.data_file;
    if (strategyEpoch === state.strategyEpoch) state.strategy = cfg.strategy_file;
    $("debugModeCheck").checked = Boolean(cfg.debug_mode);
    $("aiBaseUrlInput").value = cfg.ai_base_url ?? "https://api.deepseek.com";
    $("aiModelInput").value = cfg.ai_model || "deepseek-v4-flash";
    if (["openclaw", "openclaw_wb"].includes(cfg.ai_provider)) $("aiApiKeyInput").value = cfg.ai_provider;
    $("btCommissionInput").value = cfg.bt_commission_pct ?? 0.02;
    $("btSlippageInput").value = cfg.bt_slippage_pct ?? 0.01;
    state.configError = false;
  } catch (_) {
    state.configError = true;
  }
  renderWorkspace();
  renderAnalysis();
}

function duration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return null;
  const counts = [Math.floor(seconds / 3600), Math.floor((seconds % 3600) / 60), Math.floor(seconds % 60)];
  return counts.map((value, i) => value || (i === 2 && counts.every((part) => part === 0))
    ? `${value}${t(["duration.hour", "duration.minute", "duration.second"][i])}` : "").filter(Boolean).join(" ");
}

function renderTrainingControls() {
  const { dataset, progress, training } = state;
  const symbol = selectedSymbol();
  const hasData = Boolean(symbol && dataset?.data_file);
  const job = training?.job;
  const active = Boolean(training?.active);
  const matched = progress?.symbol === symbol ? progress : null;
  const logs = (training?.log_tail || []).join("\n");
  const busy = ["browseBtn", "startBtn", "retrainBtn", "stopBtn", "importTrainingBtn"].some((id) => state.pending.has(id));
  $("startBtn").disabled = !hasData || active || busy || state.overviewError;
  $("retrainBtn").disabled = $("startBtn").disabled;
  $("stopBtn").disabled = !active || busy;
  $("exportBtn").disabled = state.pending.has("exportBtn") || !exportSymbol()
    || !(matched?.has_strategy || state.strategies.some((row) => row.symbol === exportSymbol())
      || (progress?.symbol === exportSymbol() && progress?.has_strategy));
  $("exportTrainingBtn").disabled = !exportSymbol() || active || state.pending.has("exportTrainingBtn")
    || !(progress?.symbol === exportSymbol() && progress?.has_checkpoint);
  $("exportTrainingBtn").title = t(!exportSymbol() ? "experiments.selectData" : active ? "experiments.stopToExport"
    : progress?.has_checkpoint ? "experiments.exportHint" : "experiments.noCheckpoint");
  $("importTrainingBtn").disabled = !hasData || active || busy;
  $("importTrainingBtn").title = t(active ? "experiments.stopToImport" : "experiments.importHint");
  $("btSyncBtn").disabled = state.pending.has("btSyncBtn") || !exportSymbol() || state.backtest?.active;
  if (dataset?.data_file) setData($("trainSelection"), dataset.data_file);
  else setCopy($("trainSelection"), state.overviewLoaded ? "datasets.empty" : "status.loading");
  const view = $("logView");
  if (logs) renderLog(view, logs);
  else setCopy(view, "status.waitingOutput");
  setData($("logHint"), job?.log_path);

  const el = $("dataFileCard");
  if (hasData) {
    const elapsed = job?.symbol === symbol && job.started_at
      ? duration(((job.finished_at ? Date.parse(job.finished_at) : Date.now()) - Date.parse(job.started_at)) / 1000) : null;
    renderDetails(el, [
      ["fields.path", dataset.data_file], ["fields.symbol", dataset.symbol], ["fields.timeframe", dataset.timeframe],
      ["fields.bars", dataset.bars?.toLocaleString(locale)],
      ["fields.span", dataset.years_h1 == null ? null : t("datasets.years", { value: dataset.years_h1 })],
      ["fields.progress", matched ? progressText(matched) : null],
      ["fields.elapsed", elapsed], ["fields.totalElapsed", duration(matched?.history_total_seconds)],
      ["fields.bestScore", matched?.best_score == null ? null : formatNumber(matched.best_score)],
      ["fields.validationScore", matched?.val_score == null ? null : formatNumber(matched.val_score)],
    ], "datasets.empty");
  } else if (dataset?.valid === false) {
    updateHtml(el, `<p class="bad">${t("errors.invalidFile")}</p><p class="hint">${escapeHtml(dataset.data_file)}</p><p class="hint">${escapeHtml(dataset.message)}</p>`);
  } else {
    updateHtml(el, `<p class="hint">${t(state.overviewError ? "status.unavailable" : state.overviewLoaded ? "datasets.empty" : "status.loading")}</p>`);
  }
}

function renderLog(el, text) {
  if (el.textContent === text) return;
  const follow = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  setData(el, text);
  if (follow) el.scrollTop = el.scrollHeight;
}

async function changeData() {
  const file = await json("/api/data-file/browse", post());
  if (file.cancelled || !file.ok) return;
  state.dataEpoch += 1;
  state.dataset = file;
  state.progress = null;
  state.history = null;
  renderWorkspace();
  await coreRequest;
  await refreshCore();
}

async function train(fromScratch) {
  if (!selectedSymbol()) return;
  if (fromScratch && !confirm(t("experiments.confirmRetrain", { symbol: selectedSymbol() }))) return;
  const result = await json("/api/training/start", post({ data_file: state.dataset.data_file, from_scratch: fromScratch }));
  state.dataEpoch += 1;
  state.dataset = result.data_file;
  state.training = { active: true, job: result.job };
  renderWorkspace();
  await coreRequest;
  await refreshCore();
}

async function stopTraining() {
  const result = await json("/api/training/stop", post());
  if (result.strategy_file) {
    state.strategy = result.strategy_file;
    state.strategyEpoch += 1;
  }
  state.training = result.training;
  state.dataEpoch += 1;
  await coreRequest;
  await refreshCore();
}

async function download(kind) {
  const symbol = exportSymbol();
  if (!symbol) return;
  const file = await response(`/api/${kind}/${encodeURIComponent(symbol)}/export`);
  const disposition = file.headers.get("Content-Disposition") || "";
  const extended = /filename\*=UTF-8''([^;]+)/i.exec(disposition);
  const fallback = kind === "training" ? "training.zip" : "strategy.json";
  const name = extended ? decodeURIComponent(extended[1]) : /filename="([^"]+)"/i.exec(disposition)?.[1] || fallback;
  const url = URL.createObjectURL(await file.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function importTraining(event) {
  const input = event.target;
  const file = input.files[0];
  const symbol = selectedSymbol();
  input.value = "";
  if (!file || !symbol || !confirm(t("experiments.confirmImport", { symbol, file: file.name }))) return;
  await action("importTrainingBtn", async () => {
    const body = new FormData();
    body.append("file", file);
    await json(`/api/training/import?symbol=${encodeURIComponent(symbol)}`, { method: "POST", body });
    await coreRequest;
    await refreshCore();
    setCopy($("trainingNotice"), "experiments.imported");
  }, "errors.importTraining");
}

function renderBacktest() {
  const { strategy, backtest, report } = state;
  const job = backtest?.job;
  const valid = Boolean(strategy?.strategy_file && strategy.valid !== false);
  const inFlight = ["btBrowseStrategyBtn", "btSyncBtn", "btStartBtn", "btStopBtn"].some((id) => state.pending.has(id));
  $("btStartBtn").disabled = !valid || inFlight || backtest?.active || state.backtestStatusError;
  $("btStopBtn").disabled = !backtest?.active || inFlight;
  for (const id of ["btCommissionInput", "btSlippageInput"]) $(id).disabled = Boolean(backtest?.active || inFlight && state.pending.has("btStartBtn"));
  updateCostHint();
  const card = $("btStrategyCard");
  if (valid) {
    renderDetails(card, [
      ["fields.strategy", strategy.strategy_file], ["fields.symbol", strategy.symbol], ["fields.timeframe", strategy.timeframe],
      ["fields.dataset", strategy.data_file ? (strategy.data_file_exists === false
        ? t("errors.fileMissing", { path: strategy.data_file }) : strategy.data_file) : t("backtest.chooseData")],
      ["fields.bestScore", formatNumber(strategy.best_score)], ["fields.vocabulary", strategy.vocab_version],
      ["fields.formulaLength", strategy.formula_decoded?.split("→").length],
    ], "backtest.noStrategy");
  } else if (strategy?.valid === false) {
    updateHtml(card, `<p class="bad">${t("errors.invalidFile")}</p><p class="hint">${escapeHtml(strategy.strategy_file)}</p><p class="hint">${escapeHtml(strategy.message)}</p>`);
  } else {
    updateHtml(card, `<p class="hint">${t(state.configError ? "status.unavailable" : "backtest.noStrategy")}</p>`);
  }

  const logs = (backtest?.log_tail || []).join("\n");
  if (logs) renderLog($("btLogView"), logs);
  else setCopy($("btLogView"), "status.waiting");
  setData($("btLogHint"), job?.log_path);
  const phase = ["init", "cost", "strategy", "data", "compute", "chart", "done"].includes(backtest?.phase)
    ? `phase.${backtest.phase}` : "backtest.running";
  if (backtest?.active) setCopy($("btPhaseLabel"), phase);
  else if (state.backtestStatusError) setCopy($("btPhaseLabel"), "status.unavailable");
  else setData($("btPhaseLabel"), statusText(job?.state ?? "idle"));
  const pct = job?.state === "completed" ? 100 : backtest?.active
    ? Math.min(96, 100 * (1 + (backtest.phase_index || 0)) / (backtest.phase_total || 7)) : 0;
  $("btPhaseFill").style.width = pct + "%";

  const saved = report?.report;
  const symbolCount = Object.keys(saved?.symbols || {}).length;
  const unavailable = state.reportError ? "status.unavailable" : state.reportLoaded ? "backtest.noReport"
    : backtest?.active ? "backtest.running" : "status.loading";
  if (saved?.focus_symbol) setCopy($("btPortfolioHint"), "backtest.symbolPerformance", { symbol: saved.focus_symbol });
  else setCopy($("btPortfolioHint"), saved ? "backtest.localReport" : unavailable);
  $("btPortfolioHint").hidden = !saved;
  $("overviewReportSource").hidden = !saved;
  const rates = [...new Set(Object.keys(saved?.symbols || {}).map((symbol) =>
    saved.symbols[symbol].cost_rate ?? saved.cost_rates?.[symbol]).filter(Number.isFinite))];
  const costs = rates.length === 1
    ? t("backtest.costSum", { fee: Number((rates[0] * 100).toFixed(4)) })
    : t(rates.length ? "backtest.costBySymbol" : "backtest.costMissing");
  setData($("overviewReportSource"), saved ? `${t("backtest.localReport")} · ${costs}` : t(unavailable));
  renderDetails($("reportDetails"), saved ? [
    ["fields.stage", saved.evaluation_role === "exploratory_in_sample_not_final_holdout"
      ? t("backtest.exploratory") : saved.evaluation_role],
    ["fields.accounting", saved.accounting_version],
    ["fields.costs", rates.length > 1 ? Object.entries(saved.symbols).map(([symbol, row]) => (
      `${symbol}: ${percentText(row.cost_rate ?? saved.cost_rates?.[symbol], 4)}`
    )).join(" · ") : costs],
  ] : [], unavailable);
  setData($("btTableHint"), symbolCount ? t("backtest.symbolCount", { count: symbolCount }) : "—");
  $("btTableHint").hidden = !symbolCount;
  const portfolio = saved?.portfolio || (symbolCount === 1 ? Object.values(saved.symbols)[0] : null);
  const metrics = portfolio ? metricRows(portfolio).filter(([, value]) => value !== "—") : [];
  updateHtml($("btPortfolioGrid"), metrics.map(([key, value]) => `<div class="metric-card"><div>${t(key)}</div><strong>${escapeHtml(value)}</strong></div>`).join("")
    || `<p class="metric-empty">${t(saved ? "backtest.noMetrics" : unavailable)}</p>`);
  updateHtml($("btTableBody"), Object.entries(saved?.symbols || {}).map(([symbol, row]) => `<tr>
    <td>${escapeHtml(symbol)}</td><td>${percentText(row.total_return)}</td><td>${formatNumber(row.sharpe)}</td>
    <td>${formatNumber(row.sortino)}</td><td>${formatNumber(row.profit_loss_ratio)}</td>
    <td>${escapeHtml(row.n_trades)}</td><td>${percentText(row.win_rate, 1)}</td>
  </tr>`).join("") || emptyRow(7, unavailable));
  const charts = (report?.charts || []).filter((chart) => /^[^/\\]+\.png$/i.test(chart.name));
  $("btImageSection").hidden = !charts.length;
  updateHtml($("btImages"), charts.map(({ name }) => {
    const url = `/api/backtest/chart/${encodeURIComponent(name)}`;
    return `<a href="${url}" target="_blank" rel="noopener"><img loading="lazy" src="${url}" alt="${escapeHtml(t("chart.savedImage", { name }))}"></a>`;
  }).join(""));
}

function updateCostHint() {
  const commission = $("btCommissionInput").valueAsNumber;
  const slippage = $("btSlippageInput").valueAsNumber;
  if (Number.isFinite(commission + slippage)) setCopy($("btCostSumHint"), "backtest.costSum", { fee: Number((commission + slippage).toFixed(4)) });
  else setCopy($("btCostSumHint"), "backtest.invalidCost");
}

let backtestRequest;
async function refreshBacktest() {
  if (backtestRequest) return backtestRequest;
  const epoch = state.strategyEpoch;
  backtestRequest = (async () => {
    const status = await json("/api/backtest/status").catch(() => null);
    if (epoch !== state.strategyEpoch) return;
    state.backtestStatusError = !status;
    if (status) state.backtest = status;
    if (status?.job?.state === "failed" && currentPage === "backtest") {
      const failure = status.job;
      const id = `${failure.started_at} · ${failure.finished_at}`;
      if (id !== state.lastBacktestFailure) {
        state.lastBacktestFailure = id;
        showError("errors.backtest", { copy: ["errors.backtestDetail", {
          code: failure.exit_code ?? "—", path: failure.log_path || "—",
          detail: failure.error || (status.log_tail || []).join("\n"),
        }] });
      }
    }
    if (!status?.active) {
      const symbol = state.strategy?.symbol || selectedSymbol();
      const query = symbol ? `?symbol=${encodeURIComponent(symbol)}` : "";
      const [report, equity] = await Promise.allSettled([
        json(`/api/backtest/report${query}`), json(`/api/backtest/equity${query}`),
      ]);
      if (epoch !== state.strategyEpoch) return;
      state.reportLoaded = true;
      state.reportError = report.status === "rejected";
      state.equityError = equity.status === "rejected";
      state.report = report.value;
      state.equity = equity.value;
    }
    renderBacktest();
    renderBacktestCharts();
  })().finally(() => { backtestRequest = null; });
  return backtestRequest;
}

async function selectStrategy(next) {
  state.strategy = next;
  state.strategyEpoch += 1;
  state.report = null;
  state.equity = null;
  state.reportLoaded = false;
  state.reportError = false;
  state.equityError = false;
  renderAudit();
  renderBacktest();
  renderBacktestCharts();
  await backtestRequest;
  await refreshBacktest();
}

async function startBacktest() {
  const strategy = state.strategy?.strategy_file;
  if (!strategy || state.strategy.valid === false || !$("backtestForm").reportValidity()) return;
  const result = await json("/api/backtest/start", post({
    strategy_file: strategy,
    commission_pct: $("btCommissionInput").valueAsNumber,
    slippage_pct: $("btSlippageInput").valueAsNumber,
  }));
  state.backtest = { active: true, job: result.job };
  if (result.strategy_file) state.strategy = result.strategy_file;
  state.strategyEpoch += 1;
  await backtestRequest;
  await refreshBacktest();
}

function renderDebug() {
  const connection = $("auditConnection");
  const connected = state.overviewLoaded && !state.overviewError;
  setCopy(connection, connected ? "status.connected" : state.overviewError ? "status.unavailable" : "status.loading");
  connection.classList.toggle("good", connected);
  connection.classList.toggle("bad", Boolean(state.overviewError));

  const sections = [];
  if (state.clientErrors.length) {
    sections.push(t("audit.clientErrors"), ...state.clientErrors.map(({ key, time }) => (
      `[${formatDate(time)}] ${t(key)}`
    )));
  }
  if (state.debugLogs?.error_tail?.length) sections.push(t("audit.serverErrors"), ...state.debugLogs.error_tail);
  if ($("debugModeCheck").checked && state.debugLogs?.server_tail?.length) sections.push(t("audit.serverLogs"), ...state.debugLogs.server_tail);
  if (sections.length) renderLog($("debugView"), sections.join("\n"));
  else setCopy($("debugView"), state.debugLogs ? "audit.logEmpty" : state.debugError ? "status.unavailable" : "status.loading");
  const summary = $("auditLogStatus");
  summary.hidden = !state.debugError || !sections.length;
  if (!summary.hidden) setCopy(summary, state.debugLogs ? "audit.logStale" : "status.unavailable");
  const error = state.debugLogs?.error_log ?? state.config?.error_log;
  const server = state.debugLogs?.server_log ?? state.config?.server_log;
  if (error && server) setCopy($("debugLogPaths"), "audit.localPath", { error, server });
}

async function refreshDebug() {
  try {
    state.debugLogs = await json("/api/debug/logs?lines=120");
    state.debugError = false;
  } catch (_) {
    state.debugError = true;
  }
  renderDebug();
}

function resolveAnalysis() {
  const key = $("aiApiKeyInput").value.trim();
  const provider = /^(openclaw_wb|openclaw)(?:\/|$)/i.exec(key)?.[1]?.toLowerCase()
    || (!key ? state.config?.ai_provider : null) || "deepseek";
  return { key, provider, url: $("aiBaseUrlInput").value.trim(), model: $("aiModelInput").value.trim() };
}

function renderAnalysis() {
  const { key, provider, url, model } = resolveAnalysis();
  const head = $("aiProviderHint");
  const hint = $("aiChannelHint");
  if (provider === "deepseek") {
    const label = /sensenova\.cn/i.test(url) ? "SenseNova" : /deepseek\.com/i.test(url) ? "DeepSeek" : t("ai.compatible");
    setData(head, model ? `${label} · ${model}` : label);
    if (!key && state.config?.has_ai_api_key) setCopy(hint, "ai.storedKey");
    else if (url && model) setCopy(hint, "ai.current", { label, model, url });
    else setData(hint, "");
  } else {
    setCopy(head, "ai.localChannel", { name: provider });
    const checked = state.aiProviders?.find((row) => row.id === provider);
    const status = checked ? (checked.available
      ? checked.gateway_reachable === false ? "ai.gatewayUnavailable" : "ai.providerReady"
      : "ai.providerMissing") : "ai.localHint";
    setCopy(hint, status, { name: provider });
  }
  const view = $("aiAnswerView");
  const analysis = state.analysis;
  if (!analysis) return;
  view.classList.toggle("error", Boolean(analysis.error));
  if (analysis.copy) {
    setCopy(view, ...analysis.copy);
    return;
  }
  if (analysis.error) {
    setData(view, `${t("ai.failed")}\n${analysis.error.message}`);
    return;
  }
  const meta = analysis.meta;
  let header = "";
  if (meta) {
    const source = [meta.label || meta.provider, meta.model, meta.symbol, meta.timeframe].filter(Boolean).join(" · ");
    header = `${source}\n${meta.prior_count ? t("ai.prior", { count: meta.prior_count }) : t("ai.first")}\n\n`;
  }
  setData(view, header + [analysis.answer, analysis.notice].filter(Boolean).join("\n\n"));
  if (state.pending.has("aiAnalyzeBtn")) view.scrollTop = view.scrollHeight;
}

async function analyze() {
  const { key, provider, url, model } = resolveAnalysis();
  if (provider === "deepseek" && (!key && !state.config?.has_ai_api_key || !/^https?:\/\//i.test(url))) {
    state.analysis = { copy: [key || state.config?.has_ai_api_key ? "ai.requireUrl" : "ai.requireKey"] };
    renderAnalysis();
    return;
  }
  const analysis = { copy: ["ai.connecting", { provider }], answer: "", notice: "" };
  state.analysis = analysis;
  renderAnalysis();
  try {
    const res = await response("/api/ai/analyze-training", post({
      provider, api_key: key || null, base_url: url, model, symbol: selectedSymbol(),
    }));
    if (!res.body) throw Object.assign(new Error(), { copy: ["ai.noStream"] });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let complete = false;
    try {
      while (!complete) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const chunks = buffer.split(/\r?\n\r?\n/);
        buffer = chunks.pop() || "";
        for (const chunk of chunks) {
          const line = chunk.split(/\r?\n/).find((entry) => entry.startsWith("data:"));
          if (!line) continue;
          const event = JSON.parse(line.slice(5));
          analysis.copy = null;
          if (event.type === "meta") analysis.meta = event;
          if (event.type === "delta") {
            analysis.answer += event.text || "";
            analysis.notice = "";
          }
          if (event.type === "notice") analysis.notice = event.text;
          if (event.type === "error") throw new Error(event.message || "");
          if (event.type === "done") {
            complete = true;
            analysis.answer = event.answer || analysis.answer;
            if (!analysis.answer) analysis.copy = ["ai.noContent"];
          }
          renderAnalysis();
        }
      }
    } finally {
      if (!complete) await reader.cancel().catch(() => {});
    }
    if (!complete) analysis.copy = ["ai.interrupted"];
    else if (state.config && key && provider === "deepseek") state.config.has_ai_api_key = true;
  } catch (error) {
    analysis.copy = error.copy || null;
    analysis.error = error;
  }
  renderAnalysis();
}

function loadPage() {
  if (currentPage === "backtest") refreshV1();
  if (currentPage === "backtest" || currentPage === "overview") refreshBacktest();
  if (currentPage === "audit") refreshDebug();
  if (currentPage === "realtime") initMonitoring();
}

async function init() {
  initWorkspace();
  initCharts();
  initMonitoringActions();
  bindAction("browseBtn", changeData);
  bindAction("startBtn", () => train(false));
  bindAction("retrainBtn", () => train(true));
  bindAction("stopBtn", stopTraining);
  bindAction("exportBtn", () => download("strategies"), "errors.exportStrategy");
  bindAction("exportTrainingBtn", () => download("training"), "errors.exportTraining");
  $("importTrainingBtn").addEventListener("click", () => $("importTrainingFile").click());
  $("importTrainingFile").addEventListener("change", importTraining);
  $("debugModeCheck").addEventListener("change", (event) => {
    const enabled = event.target.checked;
    action("debugModeCheck", async () => {
      try { await json("/api/settings?redact=true", jsonBody("PUT", { debug_mode: enabled })); }
      catch (error) { event.target.checked = !enabled; throw error; }
      await refreshDebug();
    }, "errors.debug");
  });
  bindAction("refreshLogs", refreshDebug);
  $("errorModalCopyBtn").addEventListener("click", async () => {
    const text = $("errorModalDetail").textContent;
    if (!text) return;
    try { await navigator.clipboard.writeText(text); }
    catch (_) {
      const selection = getSelection();
      const range = document.createRange();
      range.selectNodeContents($("errorModalDetail"));
      selection.removeAllRanges();
      selection.addRange(range);
    }
  });
  for (const id of ["aiApiKeyInput", "aiBaseUrlInput", "aiModelInput"]) $(id).addEventListener("input", renderAnalysis);
  bindAction("aiAnalyzeBtn", analyze);
  bindAction("aiProviderCheck", async () => {
    const result = await json("/api/ai/providers");
    state.aiProviders = result.providers || [];
    setCopy($("aiProviderNotice"), "ai.providerChecked");
    renderAnalysis();
  }, "ai.providerCheckFailed");
  $("aiUnlimitedBtn").addEventListener("click", () => openDialog("aiUnlimitedModal"));
  bindAction("btBrowseStrategyBtn", async () => {
    const next = await json("/api/strategy-file/browse", post());
    if (next.ok && !next.cancelled) await selectStrategy(next);
  });
  bindAction("btSyncBtn", async () => {
    if (!exportSymbol()) return;
    try {
      await selectStrategy(await json(`/api/strategy-file/sync-best?symbol=${encodeURIComponent(exportSymbol())}`, post()));
    } catch (error) {
      if (error.status === 404) setCopy($("btNotice"), "backtest.syncEmpty");
      else throw error;
    }
  });
  $("backtestForm").addEventListener("submit", (event) => {
    event.preventDefault();
    action("btStartBtn", startBacktest, "errors.backtest");
  });
  bindAction("btStopBtn", async () => {
    await json("/api/backtest/stop", post());
    state.strategyEpoch += 1;
    await backtestRequest;
    await refreshBacktest();
  });
  for (const id of ["btCommissionInput", "btSlippageInput"]) $(id).addEventListener("input", updateCostHint);

  renderWorkspace();
  renderCharts();
  // Keep the first page visible while the read-only configuration is loading.
  const selectedPage = currentPage;
  $(`page-${selectedPage}`).classList.add("active");
  updatePageLabel();
  const configRequest = loadConfig();
  refreshCore();
  await configRequest;
  if (currentPage === selectedPage) switchPage(selectedPage);
  else loadPage();
  setInterval(() => {
    if (document.hidden) return;
    refreshCore();
    if (["backtest", "overview"].includes(currentPage) || state.backtest?.active) refreshBacktest();
    if (currentPage === "realtime") refreshMonitoring();
  }, 4000);
}

init();
