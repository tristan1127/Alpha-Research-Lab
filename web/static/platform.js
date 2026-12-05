let v1Report = null;
let v1Pending = false;

function renderV1() {
  if (!v1Report || v1Report.status !== "complete") return;
  const report = v1Report;
  $("v1Results").hidden = false;
  setCopy($("v1Status"), "v1.complete", { fills: report.execution.fills, difference: formatNumber(report.execution.backtest_nav_difference, 8) });
  const modes = Object.entries(report.portfolios);
  plot("v1Equity", modes[0][1].ledger.map((row) => row.date.slice(0, 10)), modes.map(([mode, value]) => ({
    label: t(`v1.${mode}`), values: value.ledger.map((row) => row.nav),
  })));
  const pct = (value) => value == null ? "—" : `${formatNumber(value * 100, 2)}%`;
  updateHtml($("v1PortfolioRows"), modes.map(([mode, {metrics: m}]) => `<tr><th scope="row">${t(`v1.${mode}`)}</th><td>${formatNumber(m.final_nav, 2)}</td><td>${pct(m.total_return)}</td><td>${formatNumber(m.sharpe)}</td><td>${formatNumber(m.sortino)}</td><td>${pct(m.max_drawdown)}</td><td>${formatNumber(m.total_turnover, 2)}</td></tr>`).join(""));
  updateHtml($("v1FactorRows"), Object.entries(report.evaluation).map(([name, value]) => `<tr><th scope="row">${escapeHtml(t(`v1.${name}`))}</th><td>${formatNumber(value.rank_ic)}</td><td>${formatNumber(value.icir)}</td><td>${pct(value.top_minus_bottom)}</td><td>${formatNumber(value.observations, 0)}</td></tr>`).join(""));
  updateHtml($("v1Details"), `<p>${t("v1.scope")}</p><pre>${escapeHtml(JSON.stringify({config: report.config, selection: report.selection, input_sha256: report.input_sha256, limitations: report.limitations}, null, 2))}</pre>`);
}

async function refreshV1() {
  if (v1Pending) return;
  try {
    v1Report = await json("/api/v1/report");
    if (v1Report.status === "complete") renderV1();
    else { $("v1Results").hidden = true; setCopy($("v1Status"), "v1.empty"); }
  } catch (error) {
    $("v1Results").hidden = true;
    $("v1Status").textContent = t("v1.failed") + error.message;
  }
}

$("v1Run").addEventListener("click", async () => {
  if (v1Pending) return;
  v1Pending = true;
  $("v1Run").disabled = true;
  $("v1Results").hidden = true;
  setCopy($("v1Status"), "v1.running");
  try {
    v1Report = await json("/api/v1/demo", {method: "POST"});
    renderV1();
  } catch (error) {
    v1Report = null;
    $("v1Status").textContent = t("v1.failed") + error.message;
  } finally {
    v1Pending = false;
    $("v1Run").disabled = false;
  }
});
