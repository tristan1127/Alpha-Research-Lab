const $ = (id) => document.getElementById(id);
const pages = ["overview", "train", "factors", "backtest", "datasets", "audit", "realtime"];
const modes = ["light", "dark", "system"];
const accents = ["azure", "sage", "graphite", "clay"];
const materials = ["soft", "crystal", "solid"];
const systemTheme = matchMedia("(prefers-color-scheme: dark)");
let mode = preferences.read("mode", modes);
let accent = preferences.read("accent", accents);
let material = preferences.read("material", materials);
let currentPage = preferences.read("page", pages);
let selectedRun = null;
let selectedFactor = null;
const renderedHtml = new WeakMap();

function escapeHtml(value) {
  return String(value ?? "—").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}

function updateHtml(el, html) {
  // Keep selected text and focus when a background refresh leaves the view unchanged.
  if (renderedHtml.get(el) === html) return;
  renderedHtml.set(el, html);
  delete el.dataset.t;
  const focus = document.activeElement;
  const index = [...el.querySelectorAll("button")].indexOf(focus);
  el.innerHTML = html;
  if (index >= 0) el.querySelectorAll("button")[index]?.focus({ preventScroll: true });
}

function renderDetails(el, fields, emptyKey, extra = "") {
  const entries = fields.filter(([, value]) => value != null && value !== "");
  updateHtml(el, entries.length
    ? `<dl class="keyvals">${entries.map(([key, value]) => `<div><dt>${t(key)}</dt><dd>${escapeHtml(value)}</dd></div>`).join("")}</dl>${extra}`
    : `<p class="empty">${t(emptyKey)}</p>`);
}

function emptyRow(cols, key) {
  return `<tr class="empty-row"><td colspan="${cols}">${t(key)}</td></tr>`;
}

function formatNumber(value, digits = 3) {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  return Number(value).toFixed(digits);
}

function statusText(code) {
  const key = {
    idle: "idle", in_progress: "inProgress", strategy_only: "strategyReady",
    running_job: "training", running: "running", completed: "completed",
    stopped: "stopped", failed: "failed", checkpoint: "checkpoint",
  }[code];
  return key ? t(`status.${key}`) : (code || "—");
}

function formatDate(value) {
  if (!value) return null;
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? value : date.toLocaleString(locale);
}

function applyAppearance() {
  const root = document.documentElement;
  root.dataset.theme = mode === "system" ? (systemTheme.matches ? "dark" : "light") : mode;
  root.dataset.accent = accent;
  root.dataset.material = material;
  for (const [data, value] of [["mode", mode], ["accentChoice", accent], ["materialChoice", material]]) {
    const attr = data.replace(/[A-Z]/g, (char) => "-" + char.toLowerCase());
    document.querySelectorAll(`[data-${attr}]`).forEach((button) => {
      button.setAttribute("aria-pressed", button.dataset[data] === value);
    });
  }
}

function updatePageLabel() {
  $("currentPageLabel").textContent = t(`nav.${currentPage}`);
  document.title = `${t(`nav.${currentPage}`)} · Alpha Research Lab`;
}

function switchPage(page, focus = false) {
  if (!pages.includes(page)) return;
  currentPage = page;
  preferences.write("page", currentPage);
  document.querySelectorAll(".page").forEach((el) => el.classList.toggle("active", el.id === `page-${page}`));
  document.querySelectorAll("[data-page]").forEach((button) => {
    const active = button.dataset.page === page;
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
    button.classList.toggle("secondary-current", page === "realtime" && button.dataset.page === "audit");
  });
  updatePageLabel();
  if (focus) {
    const heading = $(`page-${page}`).querySelector("h1");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
  const selected = document.querySelector("[data-page][aria-current=page], .secondary-current");
  const nav = selected?.parentElement;
  if (nav && nav.scrollWidth > nav.clientWidth) {
    const bounds = nav.getBoundingClientRect();
    const item = selected.getBoundingClientRect();
    if (item.left < bounds.left) nav.scrollLeft += item.left - bounds.left - 3;
    if (item.right > bounds.right) nav.scrollLeft += item.right - bounds.right + 3;
  }
  loadPage();
}

function renderCommands() {
  const query = $("commandQuery").value.trim().toLocaleLowerCase(locale);
  const matches = pages.filter((page) => messages[`nav.${page}`].some((name) => name.toLowerCase().includes(query)));
  updateHtml($("commands"), matches.map((page) =>
    `<button type="button" class="nav-item" data-jump="${page}">${t(`nav.${page}`)}</button>`
  ).join("") || `<p class="empty">${t("ui.noMatches")}</p>`);
}

function openDialog(id) {
  const dialog = $(id);
  if (dialog.open) return;
  if (id === "command") {
    $("commandQuery").value = "";
    renderCommands();
  }
  dialog.showModal();
}

function initWorkspace() {
  localize();
  $("language").value = locale;
  applyAppearance();
  renderDate();
  document.querySelector(".skip").addEventListener("click", (event) => {
    event.preventDefault();
    const heading = $(`page-${currentPage}`).querySelector("h1");
    heading.tabIndex = -1;
    heading.focus();
  });
  document.querySelectorAll("[data-page]").forEach((button) => {
    button.addEventListener("click", () => switchPage(button.dataset.page, true));
  });
  document.addEventListener("click", (event) => {
    const target = event.target.closest("button");
    if (!target) return;
    if (target.dataset.dialog) openDialog(target.dataset.dialog);
    if (target.dataset.jump) {
      target.closest("dialog")?.close();
      switchPage(target.dataset.jump, true);
    }
    if (target.dataset.mode) preferences.write("mode", mode = target.dataset.mode);
    else if (target.dataset.accentChoice) preferences.write("accent", accent = target.dataset.accentChoice);
    else if (target.dataset.materialChoice) preferences.write("material", material = target.dataset.materialChoice);
    else return;
    applyAppearance();
    renderCharts();
  });
  $("language").addEventListener("change", (event) => {
    preferences.write("locale", locale = event.target.value);
    localize();
    updatePageLabel();
    renderDate();
    renderCommands();
    renderWorkspace();
    renderCharts();
    renderMonitoring();
    renderAnalysis();
  });
  $("commandQuery").addEventListener("input", renderCommands);
  $("command").addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" && event.target.id === "commandQuery") {
      event.preventDefault();
      $("commands").querySelector("button")?.focus();
    }
    if (event.key === "Enter" && event.target.id === "commandQuery") {
      $("commands").querySelector("button")?.click();
    }
  });
  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k" && !document.querySelector("dialog[open]")) {
      event.preventDefault();
      openDialog("command");
    }
  });
  systemTheme.addEventListener("change", () => {
    applyAppearance();
    renderCharts();
  });
  $("runSearch").addEventListener("input", renderExperiments);
  $("runFilter").addEventListener("change", renderExperiments);
  $("experimentRows").addEventListener("click", (event) => {
    const button = event.target.closest("[data-run]");
    if (!button) return;
    selectedRun = button.dataset.run;
    renderExperiments();
  });
  $("strategiesBody").addEventListener("click", (event) => {
    const button = event.target.closest("[data-factor]");
    if (!button) return;
    selectedFactor = button.dataset.factor;
    renderFactors();
  });
}

function renderDate() {
  const today = new Date();
  $("today").dateTime = today.toISOString();
  $("today").textContent = today.toLocaleDateString(locale, { dateStyle: "full" });
}

function trainingRuns() {
  const { progress, training, dataset } = state;
  const job = training?.job;
  const recorded = progress?.current_step > 0 || progress?.has_checkpoint;
  const rows = [];
  if (job?.symbol) {
    rows.push({ key: "job", ...job, progress: progress?.symbol === job.symbol ? progress : null });
  }
  if (recorded && progress.symbol !== job?.symbol) {
    rows.push({
      key: "checkpoint", symbol: progress.symbol, timeframe: dataset?.timeframe,
      data_file: dataset?.data_file, state: progress.status, progress,
    });
  }
  return rows;
}

function progressText(progress) {
  return progress ? `${progress.current_step} / ${progress.train_steps}` : "—";
}

function runBadge(row) {
  const mood = { running: "", completed: "good", stopped: "caution", failed: "bad" }[row.state] || "";
  return `<span class="badge ${mood}">${escapeHtml(statusText(row.state))}</span>`;
}

function renderExperiments() {
  const rows = trainingRuns();
  const selection = $("runFilter").value;
  const query = $("runSearch").value.trim().toLowerCase();
  const matches = rows.filter((row) => (
    (selection === "all" || (selection === "checkpoint" ? row.progress?.has_checkpoint : selection === row.state))
      && [row.symbol, row.timeframe, row.data_file].some((value) => value?.toLowerCase().includes(query))
  ));
  const active = matches.find((row) => row.key === selectedRun) || matches[0];
  if (selectedRun == null && active) selectedRun = active.key;
  const empty = state.overviewError ? "status.unavailable"
    : !state.overviewLoaded ? "status.loading" : rows.length ? "experiments.noMatches" : "experiments.empty";
  updateHtml($("experimentRows"), matches.map((row) => `<tr>
    <td><button type="button" class="text-button" data-run="${row.key}" aria-pressed="${row.key === active?.key}">${escapeHtml(row.symbol)}</button><p>${escapeHtml(row.timeframe)}</p></td>
    <td>${t("protocol.devVal")}</td><td>${escapeHtml(progressText(row.progress))}</td><td>${runBadge(row)}</td>
  </tr>`).join("") || emptyRow(4, empty));
  renderDetails($("runDetail"), active ? [
    ["fields.symbol", active.symbol], ["fields.timeframe", active.timeframe],
    ["fields.stage", t("protocol.devVal")], ["fields.status", statusText(active.state)],
    ["fields.dataset", active.data_file], ["fields.progress", progressText(active.progress)],
    ["fields.validationScore", formatNumber(active.progress?.val_score)],
    ["fields.started", formatDate(active.started_at)], ["fields.finished", formatDate(active.finished_at)],
    ["fields.artifact", active.artifact_dir],
  ] : [], empty);
}

function renderFactors() {
  const rows = state.strategies;
  const active = rows.find((row) => (row.file || row.symbol) === selectedFactor) || rows[0];
  const empty = state.strategiesError ? "status.unavailable"
    : state.strategiesLoaded ? "factors.empty" : "status.loading";
  updateHtml($("strategiesBody"), rows.map((row) => `<tr>
    <td><button type="button" class="text-button" data-factor="${escapeHtml(row.file || row.symbol)}" aria-pressed="${row === active}">${escapeHtml(row.symbol)}</button></td>
    <td>${escapeHtml(row.timeframe)}</td><td>${formatNumber(row.best_score)}</td>
  </tr>`).join("") || emptyRow(3, empty));
  renderDetails($("factorDetail"), active ? [
    ["fields.symbol", active.symbol], ["fields.timeframe", active.timeframe],
    ["fields.strategy", active.file], ["fields.bestScore", formatNumber(active.best_score)],
  ] : [], empty, active ? `<div class="formula-box"><span>${t("fields.formula")}</span><code>${escapeHtml(active.formula_decoded)}</code></div>` : "");
}

function renderSummary() {
  const { dataset, progress, training, strategies, config } = state;
  setCopy($("connection"), state.overviewError ? "status.unavailable"
    : state.overviewLoaded ? "status.connected" : "status.loading");
  const valid = dataset?.valid !== false && dataset?.data_file;
  const job = training?.job;
  const recorded = progress?.current_step > 0 || progress?.has_checkpoint || job;
  setData($("overviewSteps"), recorded ? progressText(progress) : "—");
  if (recorded) setData($("overviewTrainingNote"), statusText(job?.state ?? progress?.status));
  else setCopy($("overviewTrainingNote"), state.overviewLoaded ? "experiments.empty" : "status.loading");
  setData($("overviewFactors"), state.strategiesLoaded && !state.strategiesError ? strategies.length.toLocaleString(locale) : "—");
  setData($("overviewValidation"), formatNumber(progress?.val_score));
  setData($("overviewDataset"), valid ? dataset.symbol : "—");
  if (valid) setData($("overviewDatasetNote"), dataset.filename || dataset.data_file);
  else setCopy($("overviewDatasetNote"), "datasets.empty");
  const rows = trainingRuns();
  updateHtml($("recentRuns"), rows.map((row) => `<tr>
    <td><strong>${escapeHtml(row.symbol)}</strong></td><td>${t("protocol.devVal")}</td>
    <td>${escapeHtml(row.data_file?.split(/[/\\]/).pop())}</td>
    <td>${formatNumber(row.progress?.val_score)}</td><td>${runBadge(row)}</td>
  </tr>`).join("") || emptyRow(5, state.overviewError ? "status.unavailable" : state.overviewLoaded ? "experiments.empty" : "status.loading"));
  if (config) setCopy($("deviceMeta"), "ui.device", { steps: config.train_steps, batch: config.batch_size, device: config.device });
  else setCopy($("deviceMeta"), state.configError ? "errors.noBackend" : "status.loading");
  const css = ["failed", "running", "stopped", "completed"].includes(job?.state) ? job.state : "";
  $("jobPill").className = `pill ${css}`;
  $("jobPill").innerHTML = `<i class="pill-dot" aria-hidden="true"></i>${escapeHtml(state.overviewError ? t("status.unavailable") : statusText(job?.state ?? "idle"))}`;
}

function renderAudit() {
  const job = state.training?.job;
  renderDetails($("auditDetails"), [
    ["fields.artifact", job?.artifact_dir], ["fields.log", job?.log_path],
    ["fields.dataset", state.dataset?.data_file], ["fields.strategy", state.strategy?.strategy_file],
    ["fields.started", formatDate(job?.started_at)], ["fields.finished", formatDate(job?.finished_at)],
  ], state.configError ? "status.unavailable" : "audit.noArtifacts");
}

function renderWorkspace() {
  renderSummary();
  renderExperiments();
  renderFactors();
  renderAudit();
  renderTrainingControls();
  renderBacktest();
  renderDebug();
}
