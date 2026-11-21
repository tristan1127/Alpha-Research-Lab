const monitor = { sources: [], strategies: [], snapshot: null };
const tvGuide = "https://my.feishu.cn/wiki/FuqnwkPwdiCLhQkPloKc7r1lntg";
const watchStates = { pending: "realtime.pending", ok: "status.running", error: "status.failed", insufficient: "realtime.insufficient" };
const directions = { LONG: "realtime.long", SHORT: "realtime.short", FLAT: "realtime.flat" };

async function initMonitoring() {
  await Promise.all([refreshMonitoring(), loadMonitoringOptions()]);
}

async function loadMonitoringOptions() {
  if (monitor.loading || monitor.loaded) return;
  monitor.loading = true;
  const [sources, strategies, feishu] = await Promise.allSettled([
    json("/api/realtime/sources"), json("/api/realtime/strategies"), json("/api/realtime/feishu?redact=true"),
  ]);
  monitor.loading = false;
  monitor.loaded = [sources, strategies, feishu].every((item) => item.status === "fulfilled");
  if (sources.value) {
    monitor.sources = sources.value.sources || [];
    monitor.threshold = sources.value.min_exposure;
  }
  monitor.sourceError = sources.status === "rejected";
  if (strategies.value) monitor.strategies = strategies.value.strategies || [];
  monitor.strategyError = strategies.status === "rejected";
  if (feishu.value) $("rtFeishuEnabled").checked = Boolean(feishu.value.enabled);
  else setCopy($("rtFeishuHint"), "feishu.loadFailed");
  renderMonitoringOptions();
  selectSource();
}

function renderMonitoringOptions() {
  const sourceSelect = $("rtSourceSelect");
  const previousSource = sourceSelect.value;
  updateHtml(sourceSelect, monitor.sources.map((source) => `<option value="${escapeHtml(source.id)}">${escapeHtml(source.label)}${source.available ? "" : ` · ${t("realtime.unavailable")}`}</option>`).join(""));
  if (monitor.sources.some((source) => source.id === previousSource)) sourceSelect.value = previousSource;
  const strategySelect = $("rtStrategySelect");
  const previousStrategy = strategySelect.value;
  const imported = monitor.imported;
  const options = [
    `<option value="">${t(monitor.strategyError ? "status.unavailable" : "realtime.strategyEmpty")}</option>`,
    imported ? `<option value="${escapeHtml(imported.strategy_file)}" data-symbol="${escapeHtml(imported.symbol)}">${escapeHtml(t("realtime.imported", { name: imported.filename || imported.strategy_file }))}</option>` : "",
    ...monitor.strategies.filter((row) => row.strategy_file !== imported?.strategy_file).map((row) => `
      <option value="${escapeHtml(row.strategy_file)}" data-symbol="${escapeHtml(row.symbol)}">${escapeHtml(row.symbol)} ${escapeHtml(row.timeframe || "")} · ${t("realtime.score", { value: formatNumber(row.best_score) })}</option>`),
  ];
  updateHtml(strategySelect, options.join(""));
  strategySelect.value = previousStrategy;
  if (monitor.threshold != null) setCopy($("rtThresholdHint"), "realtime.threshold", { value: monitor.threshold });
  updateMonitoringButtons();
}

function selectSource() {
  const row = monitor.sources.find((source) => source.id === $("rtSourceSelect").value);
  if (!row) {
    setCopy($("rtSourceHint"), monitor.sourceError ? "realtime.sourceFailed" : "status.loading");
    return;
  }
  const timeframe = $("rtTimeframeSelect");
  const previous = timeframe.value;
  const frames = row.timeframes || [];
  updateHtml(timeframe, frames.map((frame) => `<option value="${escapeHtml(frame)}">${escapeHtml(frame)}</option>`).join(""));
  timeframe.value = frames.includes(previous) ? previous : frames.includes("1h") ? "1h" : (frames[0] || "");
  const presets = row.presets || [];
  const select = $("rtSymbolSelect");
  const input = $("rtSymbolInput");
  const useSelect = row.id === "domestic_futures" || presets.length > 20;
  select.hidden = !useSelect;
  input.hidden = useSelect;
  if (useSelect) {
    updateHtml(select, presets.map((symbol) => `<option value="${escapeHtml(symbol)}">${escapeHtml(symbol)}</option>`).join(""));
    if (presets.includes(input.value)) select.value = input.value;
    input.value = select.value;
  } else {
    updateHtml($("rtSymbolPresets"), presets.map((symbol) => `<option value="${escapeHtml(symbol)}"></option>`).join(""));
  }
  setData($("rtSourceHint"), row.hint || row.label);
  $("rtSourceHint").classList.toggle("bad", !row.available);
  updateMonitoringButtons();
}

function selectWatchStrategy() {
  const option = $("rtStrategySelect").selectedOptions[0];
  if (option?.value) {
    if (option.dataset.symbol && option.dataset.symbol !== "—") $("rtSymbolInput").value = option.dataset.symbol;
    const select = $("rtSymbolSelect");
    if ([...select.options].some((row) => row.value === $("rtSymbolInput").value)) select.value = $("rtSymbolInput").value;
    setCopy($("rtStrategyPicked"), "realtime.selectedStrategy", { label: option.textContent.trim() });
  } else {
    setCopy($("rtStrategyPicked"), "realtime.strategyHint");
  }
  $("rtStrategyPicked").classList.remove("bad");
}

async function addWatch() {
  const source = $("rtSourceSelect").value;
  const symbol = $("rtSymbolInput").value.trim();
  const timeframe = $("rtTimeframeSelect").value;
  const strategy_file = $("rtStrategySelect").value;
  const hint = $("rtStrategyPicked");
  if (!symbol || !strategy_file) {
    setCopy(hint, symbol ? "realtime.requireStrategy" : "realtime.requireSymbol");
    hint.classList.add("bad");
    return;
  }
  if (source === "tradingview") {
    setCopy(hint, "realtime.tvChecking");
    try {
      const probe = await json("/api/realtime/tradingview/probe", post());
      if (!probe.ok) {
        showTradingViewHelp(probe.message);
        selectWatchStrategy();
        return;
      }
    } catch (error) {
      showTradingViewHelp(error.message);
      selectWatchStrategy();
      return;
    }
  }
  await json("/api/realtime/watch", post({ source, symbol, timeframe, strategy_file }));
  selectWatchStrategy();
  await refreshMonitoring(true);
}

function showTradingViewHelp(message) {
  setCopy($("tvBlockedBody"), "realtime.tvDetail");
  setData($("tvBlockedDetail"), message || "");
  $("tvBlockedDetail").hidden = !message;
  openDialog("tvBlockedModal");
}

let monitoringRequest;
async function refreshMonitoring(afterAction = false) {
  if (monitoringRequest) {
    if (!afterAction) return monitoringRequest;
    await monitoringRequest;
    return refreshMonitoring();
  }
  monitoringRequest = (async () => {
    try {
      const next = await json("/api/realtime/status");
      monitor.snapshot = next;
      monitor.error = false;
      monitor.skew = Number.isFinite(next.server_time) ? next.server_time * 1000 - Date.now() : 0;
      const blocked = next.watches?.find((watch) => watch.tv_blocked || watch.message === "TV_CONNECTIVITY_BLOCKED");
      if (next.running && blocked && currentPage === "realtime" && monitor.blocked !== blocked.id) showTradingViewHelp();
      monitor.blocked = blocked?.id;
    } catch (_) {
      monitor.error = true;
    }
    renderMonitoring();
  })().finally(() => { monitoringRequest = null; });
  return monitoringRequest;
}

function updateMonitoringButtons() {
  const { snapshot } = monitor;
  $("rtResumeBtn").disabled = monitor.error || !snapshot?.count || snapshot.running || state.pending.has("rtResumeBtn") || state.pending.has("rtPauseBtn");
  $("rtPauseBtn").disabled = monitor.error || !snapshot?.running || state.pending.has("rtPauseBtn") || state.pending.has("rtResumeBtn");
  $("rtAddBtn").disabled = !monitor.sources.length || state.pending.has("rtAddBtn");
}

function renderMonitoring() {
  renderMonitoringOptions();
  const picked = $("rtStrategyPicked");
  if (picked.dataset.t === "realtime.selectedStrategy") {
    const label = $("rtStrategySelect").selectedOptions[0]?.textContent.trim();
    if (label) setCopy(picked, "realtime.selectedStrategy", { label });
  }
  const { snapshot } = monitor;
  const status = $("rtStatusHint");
  if (monitor.error) setCopy(status, "status.unavailable");
  else if (!snapshot) setCopy(status, "status.loading");
  else if (!snapshot.count) setCopy(status, "realtime.emptyStatus");
  else setCopy(status, "realtime.watchCount", {
    count: snapshot.count, state: t(snapshot.running ? "status.running" : "status.paused"),
  });
  const watches = snapshot?.watches || [];
  updateHtml($("rtGrid"), watches.map(watchCard).join("") ||
    `<p class="empty">${t(monitor.error ? "status.unavailable" : snapshot ? "realtime.empty" : "status.loading")}</p>`);
  updateCountdowns();
}

function watchCard(watch) {
  const strength = Math.max(0, Math.min(1, Number(watch.strength) || 0));
  const scored = watch.state === "ok";
  const direction = directions[watch.direction];
  const states = watchStates[watch.state];
  const dir = scored && direction ? t(direction) : states ? t(states) : escapeHtml(watch.state);
  const conviction = !scored || watch.direction === "FLAT" ? "noStrength" : strength < .15 ? "lowStrength"
    : strength < .35 ? "weakStrength" : strength < .6 ? "midStrength" : strength < .8 ? "highStrength" : "topStrength";
  const color = watch.direction === "LONG" && scored ? "var(--ok)" : watch.direction === "SHORT" && scored ? "var(--bad)" : "var(--muted)";
  const time = watch.updated_at ? new Date(watch.updated_at * 1000).toLocaleTimeString(locale) : "—";
  const message = watch.tv_blocked || watch.message === "TV_CONNECTIVITY_BLOCKED" ? t("realtime.tvUnavailable") : watch.message;
  return `<article class="rt-card">
    <button type="button" class="rt-remove" data-remove="${escapeHtml(watch.id)}" title="${t("realtime.remove")}" aria-label="${t("realtime.remove")}">×</button>
    <div class="rt-card-head"><span class="rt-sym">${escapeHtml(watch.symbol)}</span><span class="rt-tf">${escapeHtml(watch.timeframe)}</span><span class="rt-src">${escapeHtml(monitor.sources.find((s) => s.id === watch.source)?.label || watch.source)}</span></div>
    <div class="rt-gauge">
      <svg class="rt-gauge-svg" viewBox="0 0 112 65" aria-hidden="true"><path class="rt-gauge-track" d="M8 57a48 48 0 0 1 96 0"/><path class="rt-gauge-val" stroke="${color}" pathLength="100" stroke-dasharray="${strength * 100} 100" d="M8 57a48 48 0 0 1 96 0"/></svg>
      <div class="rt-gauge-center"><div class="rt-strength">${scored ? t(`realtime.${conviction}`) : "—"}</div><div class="rt-dir">${dir}</div></div>
    </div>
    <div class="rt-meta"><span>${t("realtime.factorValue")} <b>${formatNumber(watch.factor_value, 4)}</b></span><span>${escapeHtml(watch.strategy_name)}</span></div>
    <div class="rt-foot"><span>${t("realtime.updated", { time })}</span><span class="rt-countdown" data-next-close="${escapeHtml(watch.session_live ? watch.next_bar_close_at : 0)}" data-session="${scored && !watch.session_live ? "closed" : ""}"></span></div>
    ${watch.warn ? `<p class="rt-warn">${escapeHtml(watch.warn)}</p>` : ""}
    ${message && !scored ? `<p class="rt-msg">${escapeHtml(message)}</p>` : ""}
  </article>`;
}

function updateCountdowns() {
  if (currentPage !== "realtime") return;
  const now = (Date.now() + (monitor.skew || 0)) / 1000;
  $("rtGrid").querySelectorAll(".rt-countdown").forEach((item) => {
    const close = Number(item.dataset.nextClose);
    const remain = Math.ceil(close - now);
    if (item.dataset.session === "closed") item.textContent = t("realtime.marketClosed");
    else if (close > 0 && remain <= 0) item.textContent = t("realtime.soon");
    else item.textContent = t("realtime.next", { time: close > 0 ? duration(remain) : "—" });
  });
}

function feishuPayload() {
  const url = $("rtFeishuWebhook").value.trim();
  const secret = $("rtFeishuSecret").value;
  return { webhook_url: url || undefined, secret: secret || undefined };
}

async function saveFeishu(clear = false) {
  if (clear && !confirm(t("feishu.clearPrompt"))) return;
  const payload = clear ? { enabled: false, webhook_url: "", secret: "" }
    : { enabled: $("rtFeishuEnabled").checked, ...feishuPayload() };
  await json("/api/realtime/feishu?redact=true", jsonBody("PUT", payload));
  $("rtFeishuEnabled").checked = payload.enabled;
  $("rtFeishuWebhook").value = "";
  $("rtFeishuSecret").value = "";
  setCopy($("rtFeishuHint"), clear ? "feishu.cleared" : "feishu.saved");
}

function initMonitoringActions() {
  $("rtSourceSelect").addEventListener("change", selectSource);
  $("rtSymbolSelect").addEventListener("change", (event) => { $("rtSymbolInput").value = event.target.value; });
  $("rtStrategySelect").addEventListener("change", selectWatchStrategy);
  bindAction("rtBrowseStrategyBtn", async () => {
    const file = await json("/api/strategy-file/browse", post());
    if (!file.ok || file.cancelled) return;
    monitor.imported = file;
    renderMonitoringOptions();
    $("rtStrategySelect").value = file.strategy_file;
    selectWatchStrategy();
    await selectStrategy(file);
  }, "realtime.importFailed");
  bindAction("rtAddBtn", addWatch, "realtime.addFailed");
  bindAction("rtResumeBtn", async () => {
    await json("/api/realtime/start", post());
    await refreshMonitoring(true);
  });
  bindAction("rtPauseBtn", async () => {
    await json("/api/realtime/stop", post());
    await refreshMonitoring(true);
  });
  $("rtGrid").addEventListener("click", async (event) => {
    const button = event.target.closest("[data-remove]");
    if (!button || button.disabled) return;
    button.disabled = true;
    try {
      await json("/api/realtime/unwatch", post({ id: button.dataset.remove }));
      await refreshMonitoring(true);
    } catch (error) {
      showError("realtime.removeFailed", error);
    } finally {
      button.disabled = false;
    }
  });
  $("tvBlockedMt5Btn").addEventListener("click", () => {
    if (monitor.sources.some((source) => source.id === "mt5")) {
      $("rtSourceSelect").value = "mt5";
      selectSource();
    }
    $("tvBlockedModal").close();
  });
  $("tvBlockedCloudBtn").addEventListener("click", () => {
    window.open(tvGuide, "_blank", "noopener,noreferrer");
    $("tvBlockedModal").close();
  });
  document.querySelector("[data-close-tv-blocked]").addEventListener("click", () => $("tvBlockedModal").close());
  bindAction("rtFeishuSaveBtn", () => saveFeishu(), "feishu.saveFailed");
  bindAction("rtFeishuClearBtn", () => saveFeishu(true), "feishu.saveFailed");
  bindAction("rtFeishuTestBtn", async () => {
    await json("/api/realtime/feishu/test", post(feishuPayload()));
    setCopy($("rtFeishuHint"), "feishu.sent");
  }, "feishu.testFailed");
  $("rtFeishuHelpBtn").addEventListener("click", () => openDialog("rtFeishuHelpModal"));
  setInterval(updateCountdowns, 1000);
}
