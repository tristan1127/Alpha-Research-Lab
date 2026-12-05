const activeCharts = new Map();
let backtestView = "equity";

function plot(id, labels, series, axis = "", percent = false) {
  const key = JSON.stringify([locale, document.documentElement.dataset.theme, accent, labels, series, axis, percent]);
  const previous = activeCharts.get(id);
  if (previous?.key === key) return;
  previous?.chart.destroy();
  activeCharts.delete(id);
  if (!labels.length || !series.length) return;

  const palette = getComputedStyle(document.documentElement);
  const color = (token) => palette.getPropertyValue(token).trim();
  const ticks = { color: color("--muted"), font: { family: "ui-monospace, monospace", size: 10 } };
  const grid = { color: color("--line") };
  const colors = [color("--accent"), color("--warn"), color("--ok"), color("--bad"), color("--ink")];
  const chart = new Chart($(id), {
    type: "line",
    data: {
      labels,
      datasets: series.map(({ label, values }, index) => ({
        label,
        data: values,
        borderColor: colors[index % colors.length],
        backgroundColor: color("--accent-wash"),
        borderWidth: 2,
        pointRadius: labels.length === 1 ? 3 : 0,
        pointHoverRadius: 4,
        fill: series.length === 1 ? "origin" : false,
      })),
    },
    options: {
      locale,
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { labels: { color: color("--muted"), usePointStyle: true, boxWidth: 8 } },
        tooltip: {
          backgroundColor: color("--solid"),
          titleColor: color("--ink"),
          bodyColor: color("--ink"),
          borderColor: color("--line"),
          borderWidth: 1,
          callbacks: { label: ({ dataset, parsed }) => `${dataset.label}: ${percent ? percentText(parsed.y) : formatNumber(parsed.y, 4)}` },
        },
      },
      scales: {
        x: { ticks: { ...ticks, maxRotation: 0, maxTicksLimit: 6 }, grid: { display: false } },
        y: {
          ticks: percent ? { ...ticks, callback: percentText } : ticks,
          grid,
          title: { display: Boolean(axis), text: axis, color: color("--muted") },
          ...(percent ? { max: 0 } : {}),
        },
      },
    },
  });
  activeCharts.set(id, { key, chart });
}

function percentText(value, digits = 2) {
  return value == null || !Number.isFinite(Number(value)) ? "—" : `${(Number(value) * 100).toFixed(digits)}%`;
}

function metricRows(report) {
  return [
    ["metric.return", percentText(report.total_return)],
    ["metric.drawdown", percentText(report.max_drawdown)],
    ["metric.cagr", percentText(report.cagr)],
    ["metric.sharpe", formatNumber(report.sharpe)],
    ["metric.sortino", formatNumber(report.sortino)],
    ["metric.profitLoss", formatNumber(report.profit_loss_ratio)],
    ["metric.trades", report.n_trades],
    ["metric.winRate", percentText(report.win_rate, 1)],
  ].filter(([, value]) => value != null);
}

function sampledDrawdown(values, initial) {
  let peak = Number.isFinite(initial) && initial > 0 ? initial : null;
  return values.map((value) => {
    if (value == null || !Number.isFinite(value)) return null;
    peak = peak == null ? value : Math.max(peak, value);
    return peak > 0 ? value / peak - 1 : null;
  });
}

function renderTrainingChart() {
  const snapshot = state.history;
  const history = snapshot?.history;
  const labels = history?.step || [];
  const progress = state.progress;
  if (snapshot?.symbol && labels.length) {
    setCopy($("chartTitle"), "chart.trainingSymbol", { symbol: snapshot.symbol });
    setCopy($("chartHint"), "chart.points", { count: labels.length });
  } else {
    setCopy($("chartTitle"), "chart.training");
    if (state.historyError) setCopy($("chartHint"), "status.unavailable");
    else if (progress?.current_step) setCopy($("chartHint"), "chart.trainingPending", { step: progress.current_step, total: progress.train_steps });
    else setCopy($("chartHint"), state.overviewLoaded ? "chart.noTraining" : "status.loading");
  }
  setData($("formulaText"), snapshot?.formula_decoded ?? progress?.formula_decoded);
  const series = [
    { label: t("fields.bestScore"), values: history?.best_score },
    { label: t("fields.validationScore"), values: history?.val_score },
  ].filter((row) => row.values?.length);
  $("mainChart").parentElement.hidden = !(labels.length && series.length);
  plot("mainChart", labels, series, t("chart.scoreAxis"));
}

function dateFromLabel(label) {
  const str = String(label);
  if (!/^\d{4}-\d{2}-\d{2}/.test(str)) return NaN;
  return new Date(str.slice(0, 10) + "T00:00:00Z").valueOf();
}

function renderBacktestCharts() {
  const data = state.equity?.data;
  const report = state.report?.report;
  const symbols = Object.entries(data?.symbols || {}).filter(([, series]) => series.equity?.length);
  const focus = symbols.find(([symbol]) => symbol === state.equity?.focus_symbol) || symbols[0];
  const [name, main] = data?.portfolio?.equity?.length ? [t("chart.portfolio"), data.portfolio] : (focus || []);
  const labels = data?.labels?.length ? data.labels : (main?.equity || []).map((_, index) => String(index));
  const show = Boolean(labels.length && main && report);
  $("btEquityLive").hidden = !show;
  $("btEquityEmpty").hidden = show;
  $("overviewChartWrap").hidden = !show;
  $("overviewChartEmpty").hidden = show;
  $("btChartsHint").hidden = !show;
  const empty = state.reportError || state.equityError ? "status.unavailable"
    : state.reportLoaded ? "backtest.noEquity" : state.backtest?.active ? "backtest.running" : "status.loading";
  setCopy($("btEquityEmpty"), empty);
  setCopy($("overviewChartEmpty"), empty);

  if (!show) {
    setCopy($("btChartsHint"), state.backtest?.active ? "backtest.running" : "backtest.localReport");
    $("overviewRange").disabled = true;
    for (const id of ["overviewChart", "btEquityChart", "btRollingChart"]) plot(id, [], []);
    return;
  }

  const range = $("overviewRange");
  const last = dateFromLabel(labels.at(-1));
  range.disabled = !Number.isFinite(last);
  let start = 0;
  if (!range.disabled && range.value !== "all") {
    const cutoff = new Date(last);
    cutoff.setUTCMonth(cutoff.getUTCMonth() - Number(range.value));
    start = Math.max(0, labels.findIndex((label) => dateFromLabel(label) >= cutoff.valueOf()));
  }
  plot("overviewChart", labels.slice(start), [{ label: name, values: main.equity.slice(start) }]);
  const drawdown = backtestView === "drawdown";
  const series = symbols.map(([label, row]) => ({ label, values: row.equity }));
  if (main === data.portfolio) series.push({ label: name, values: main.equity });
  if (drawdown) series.forEach((row) => { row.values = sampledDrawdown(row.values, data.initial_equity); });
  const labelKey = drawdown ? "chart.drawdown" : "chart.equity";
  $("btEquityChart").dataset.label = labelKey;
  $("btEquityChart").setAttribute("aria-label", t(labelKey));
  if (drawdown) setCopy($("btChartsHint"), "chart.sampledDrawdown");
  else setCopy($("btChartsHint"), "chart.interactive", { name });
  plot("btEquityChart", labels, series, "", drawdown);

  const rolling = main.rolling_sharpe || [];
  $("btRollingChart").closest(".equity-chart-block").hidden = !rolling.some(Number.isFinite);
  setCopy($("btRollingLabel"), data.rolling_window ? "chart.rollingBars" : "chart.rolling", { bars: data.rolling_window });
  plot("btRollingChart", labels, rolling.some(Number.isFinite) ? [{ label: t("chart.rolling"), values: rolling }] : []);
  updateHtml($("btEquityStats"), `<strong class="equity-stat-name">${escapeHtml(name)}</strong>` +
    metricRows(main).filter(([, v]) => v !== "—").concat(
      rolling.some(Number.isFinite) ? [["metric.latestSharpe", formatNumber(rolling.findLast(Number.isFinite))]] : [],
    ).map(([key, value]) => `<div class="equity-stat"><div>${t(key)}</div><strong>${escapeHtml(value)}</strong></div>`).join(""));
}

function renderCharts() {
  renderTrainingChart();
  renderBacktestCharts();
}

function initCharts() {
  $("overviewRange").addEventListener("change", renderBacktestCharts);
  document.querySelectorAll("[data-chart]").forEach((button) => button.addEventListener("click", () => {
    backtestView = button.dataset.chart;
    document.querySelectorAll("[data-chart]").forEach((choice) => {
      choice.setAttribute("aria-pressed", choice === button);
    });
    renderBacktestCharts();
  }));
}
