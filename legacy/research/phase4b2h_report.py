"""Paired Phase 4B-2H inference and standalone offline report."""
from __future__ import annotations

import argparse
from base64 import b64encode
from functools import lru_cache
from html import escape
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studies import ensemble_research as ensemble
from studies import phase4b2g as prior
from legacy.research.phase4b2g_report import fmt_ci
from studies import phase4b2h as study
from research import read_json, sha256, write_json
from studies.spy_reward_alignment_report import EXPOSURE, METRICS, mean_metrics, table

RATE = str(ensemble.RATE)
ENDPOINTS = ("annual_log", "sharpe_252", "drawdown")
RISK_BLOCKS = (10, 20, 40)
PAIRS = {
    "top20_vs_top1": ("A.orig20", "A.orig1"),
    "top20_vs_random": ("A.orig20", "D.orig20"),
    "top20_vs_untrained": ("A.orig20", "C.orig20"),
    "top20_vs_exposure": ("A.orig20", "match.A.orig20"),
    "robust_vs_original": ("A.rob20", "A.orig20"),
    "diversity_vs_robust": ("A.div20", "A.rob20"),
    "diversity_vs_original": ("A.div20", "A.orig20"),
    "exposure_equalized_top20_vs_top1": ("equal.A.orig20", "equal.A.orig1"),
}
PAIR_NAMES = {
    "top20_vs_top1": "A Top-20 − 单冠军", "top20_vs_random": "A Top-20 − D Top-20",
    "top20_vs_untrained": "A Top-20 − C Top-20", "top20_vs_exposure": "A Top-20 − Training 暴露匹配",
    "robust_vs_original": "A 稳健 Top-20 − 原 Top-20", "diversity_vs_robust": "A 多样性 − 稳健 Top-20",
    "diversity_vs_original": "A 多样性 − 原 Top-20",
    "exposure_equalized_top20_vs_top1": "A Top-20 − 单冠军（实现等暴露）",
}
SEED_DRAWS = np.random.default_rng(421).integers(len(study.SEEDS), size=(10_000, len(study.SEEDS)))


def risk(log_after_entry, entry):
    """Per-account risk, with the original entry fee applied once."""
    log_path = np.cumsum(log_after_entry, axis=-1) + entry[..., None]
    strictly_prior_peak = np.maximum(0., np.maximum.accumulate(log_path, axis=-1))
    drawdown = np.maximum(-np.expm1(entry), np.max(-np.expm1(log_path - strictly_prior_peak), axis=-1))
    holding = np.expm1(log_after_entry)
    holding[..., 0] = np.expm1(log_after_entry[..., 0] + entry)
    sigma = holding.std(axis=-1)
    sharpe = np.divide(holding.mean(axis=-1) * math.sqrt(252.), sigma, where=sigma > 1e-12,
                       out=np.zeros_like(sigma))
    annual = 252. * (log_after_entry.sum(axis=-1) + entry) / log_after_entry.shape[-1]
    return np.stack((annual, sharpe, drawdown), axis=-1)


@lru_cache(maxsize=40)
def time_indices(n, block, tag):
    seed = np.random.SeedSequence(420, spawn_key=(int(tag),)) if tag.isdecimal() else 420
    starts = np.random.default_rng(seed).integers(n, size=(1000, math.ceil(n / block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]


def time_risk(paths, fees, indices):
    """One synchronized set of resampled sessions for every input account."""
    flat = paths.reshape(-1, paths.shape[-1])
    entry = fees.reshape(-1, 1)
    result = []
    for start in range(0, len(indices), 25):
        samples = flat[:, indices[start:start + 25]]
        result.append(risk(samples, entry).mean(axis=0))
    return np.concatenate(result)


def account_grid(matrix, rate, method):
    return [[rate_item["accounts"][rate].get(method, rows[0]["accounts"][rate].get(method))
             for rate_item in rows] for rows in matrix.values()]


def exact_paths(grid):
    series = np.log1p(np.asarray([[r["holding_returns"] for r in trials] for trials in grid]))
    entry = np.asarray([[r["entry_log"] for r in trials] for trials in grid])
    net = np.asarray([[r["metrics"]["net_log_wealth"] for r in trials] for trials in grid])
    if not np.allclose(series.sum(axis=-1), net, atol=1e-10, rtol=1e-10):
        raise ValueError("Holding paths disagree with the final cash ledger")
    series[..., 0] -= entry
    return series, entry


def ci(sample):
    return np.quantile(sample, [.025, .975], axis=0).T.tolist()


def metrics(grid):
    rows = [r for item in grid for r in item]
    return {**mean_metrics([r["metrics"] for r in rows], (*METRICS, *EXPOSURE)),
            "annual_log": float(np.mean([r["metrics"]["net_log_wealth"] * 252 / len(r["holding_returns"])
                                        for r in rows]))}


def member_metrics(rows):
    return {method: mean_metrics([row["members"][method] for row in rows], tuple(summary))
            for method, summary in rows[0]["members"].items()}


def panel_case(groups):
    first = next(iter(next(iter(groups.values())).values()))[0]
    methods = tuple(first["accounts"][RATE])
    pairs = {key: value for key, value in PAIRS.items() if set(value).issubset(methods)}
    used = set(method for pair in pairs.values() for method in pair)
    observed, resampled, details, scenarios = {}, {}, {}, {}
    blocks = RISK_BLOCKS
    for tag, matrix in groups.items():
        calendar = next(iter(matrix.values()))[0]["open_times"]
        if any(row["open_times"] != calendar for rows in matrix.values() for row in rows):
            raise ValueError("Synchronous bootstrap requires the exact same open calendar inside each period")
        details[tag], scenarios[tag] = {}, {}
        for rate in map(str, ensemble.RATES):
            account_sets = {method: account_grid(matrix, rate, method) for method in first["accounts"][rate]}
            scenarios[tag][rate] = {method: metrics(grid) for method, grid in account_sets.items()}
            if rate != RATE:
                continue
            for method in used:
                paths, entry = exact_paths(account_sets[method])
                observed[(tag, method)] = risk(paths, entry)
                reported_dd = np.array([[r["metrics"]["max_drawdown"] for r in row] for row in account_sets[method]])
                if not np.allclose(observed[(tag, method)][..., 2], reported_dd, atol=1e-10, rtol=1e-10):
                    raise ValueError("Bootstrap path sampler does not reproduce observed drawdown")
                for length in blocks:
                    idx = time_indices(paths.shape[-1], length, tag)
                    resampled[(tag, method, length)] = time_risk(paths, entry, idx)
            for i, (symbol, rows) in enumerate(matrix.items()):
                details[tag][symbol] = {"diversity": member_metrics(rows),
                                        "scenarios": {rate: {method: metrics([grid[i]]) for method, grid in
                                            {m: account_grid(matrix, rate, m) for m in first["accounts"][rate]}.items()}
                                            for rate in map(str, ensemble.RATES)},
                                        "per_seed_primary": {str(seed): {
                                            method: rows[j]["accounts"][RATE].get(method, rows[0]["accounts"][RATE].get(method))["metrics"]
                                            for method in methods} for j, seed in enumerate(study.SEEDS)}}

    aggregates = {fee: {method: mean_metrics([part[fee][method] for part in scenarios.values()],
                                              tuple(next(iter(scenarios.values()))[fee][method]))
                        for method in first["accounts"][fee]} for fee in map(str, ensemble.RATES)}
    contrasts = {}
    for name, (a, b) in pairs.items():
        difference = [observed[(tag, a)] - observed[(tag, b)] for tag in groups]
        seeds = np.mean([delta.mean(axis=0) for delta in difference], axis=0)
        interval_seed = ci(seeds[SEED_DRAWS].mean(axis=1))
        interval_time = {str(k): ci(np.mean([resampled[(tag, a, k)] - resampled[(tag, b, k)]
                                             for tag in groups], axis=0)) for k in blocks}
        contrasts[name] = {metric: {"mean": float(seeds[:, i].mean()), "seed_ci95": interval_seed[i],
                                    "time_ci95": {block: bounds[i] for block, bounds in interval_time.items()},
                                    "by_period": {tag: float(delta[..., i].mean())
                                                  for tag, delta in zip(groups, difference, strict=True)},
                                    "by_asset": {tag: {s: float(delta[j, :, i].mean()) for j, s in enumerate(matrix)}
                                                 for (tag, matrix), delta in zip(groups.items(), difference, strict=True)}}
                           for i, metric in enumerate(ENDPOINTS)}
        contrasts[name]["by_cost_annual_log"] = {
            fee: methods[a]["annual_log"] - methods[b]["annual_log"] for fee, methods in aggregates.items()
            if a in methods and b in methods}
    return {"metrics": aggregates, "contrasts": contrasts, "by_period": scenarios, "by_asset": details}


def checked(root):
    manifest = read_json(root / "manifest.json")
    mode = manifest["mode"]
    if manifest["protocol"] != study.PROTOCOL or manifest["registration"] != sha256(study.REGISTRATION):
        raise ValueError("Summary is not bound to the current 2H registration")
    symbols = tuple(manifest["windows"]["history"])
    stages = ("selection", "transfer", "development") if mode == "history" else prior.STAGES
    stamps, receipts = {}, {}
    for stage in stages:
        jobs = study.jobs_for(mode, stage, symbols)
        names = study.names_for(jobs)
        frozen = read_json(root / f"{stage}_freeze.json")
        verified = prior.verify_stage(root, stage, names)
        for name, (symbol, _, year) in zip(names, jobs, strict=True):
            access = read_json(root / stage / name / "access.json")
            spec = manifest["windows"]["walk"][str(year)][symbol] if year else manifest["windows"]["history"][symbol]
            role = "training" if stage == "transfer" else stage
            if (access["previous"] != stamps or access["window"] != spec[role]
                    or any(access["opened_utc"] < receipt["frozen_utc"] for receipt in receipts.values())
                    or access["opened_utc"] > frozen["frozen_utc"]):
                raise ValueError("Cohort access out of order")
        stamps[stage] = verified
        receipts[stage] = {"sha256": verified, "count": len(names), "frozen_utc": frozen["frozen_utc"],
                           "wall_seconds": frozen["time"]["wall_seconds"],
                           "worker_cpu_seconds": sum(read_json(root / stage / name / "complete.json")["time"][
                               "process_cpu_seconds"] for name in names)}
    return manifest, receipts


def read_accounts(root, tasks):
    return {name: read_json(root / "development" / name / "evaluation.json") for name in study.names_for(tasks)}


def summarize(root):
    h, w = root / "history", root / "walk"
    history, history_receipts = checked(h)
    walk, walk_receipts = checked(w)
    symbols = tuple(history["windows"]["history"])
    h_runs = read_accounts(h, study.jobs_for("history", "development", symbols))
    w_runs = read_accounts(w, study.jobs_for("walk", "development", symbols))
    panel = tuple(s for s in symbols if s != "SPY")
    result = {"protocol": study.PROTOCOL, "execution_commit": history["execution_commit"],
              "receipts": {"history": history_receipts, "walk": walk_receipts},
              "windows": history["windows"], "cases": {}}
    for method in ("32", "transfer"):
        grid = {s: [h_runs[f"{s}_{seed}"][method] for seed in study.SEEDS] for s in panel}
        result["cases"]["panel" if method == "32" else "transfer"] = panel_case({"history": grid})
        print("Summarized", method, "historical panel", flush=True)
    for step in study.DOSES:
        grid = {"SPY": [h_runs[f"SPY_{seed}"][str(step)] for seed in study.SEEDS]}
        result["cases"][f"SPY{step}"] = panel_case({"history": grid})
    groups = {str(year): {s: [w_runs[f"{year}_{s}_{seed}"]["32"] for seed in study.SEEDS]
                          for s in study.WALK_ASSETS} for year in study.WALK_YEARS}
    result["cases"]["walk"] = panel_case(groups)
    print("Summarized SPY doses and the three walk-forward windows", flush=True)
    return result


def plots(result, folder):
    cases = result["cases"]
    labels = ("A20 vs A1", "A20 vs D20", "A20 vs C20", "Matched exposure", "Robust selection", "Diversity vs robust")
    metrics_to_plot = ("annual_log", "sharpe_252", "drawdown")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.2), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, metrics_to_plot, ("Annual net log wealth (pp)", "Sharpe difference", "Max drawdown (pp)"),
                                 strict=True):
        for i, key in enumerate(list(PAIRS)[:6]):
            for case, offset, color in (("panel", -.13, "#17577f"), ("walk", .13, "#9e5224")):
                row = cases[case]["contrasts"][key][metric]
                scale = 1 if metric == "sharpe_252" else 100
                ax.plot(np.asarray(row["time_ci95"]["20"]) * scale, [i + offset] * 2, color=color, lw=2)
                ax.plot(row["mean"] * scale, i + offset, "o", color=color, ms=4,
                        label=("Six assets" if case == "panel" else "Walk-forward") if i == 0 else None)
        ax.axvline(0, color="#758590")
        ax.set_title(title)
        ax.grid(axis="x", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(yticks=np.arange(len(labels)), yticklabels=labels, ylim=(len(labels) - .5, -.6))
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Fixed strategies at 3 bp per side · 95% synchronized 20-session intervals")
    chart = folder / "ensemble_intervals.png"
    fig.savefig(chart, dpi=155, facecolor="white")
    plt.close(fig)
    return chart


def fmt(value, scale=1, digits=2, signed=False):
    return "—" if value is None else f"{value * scale:{'+' if signed else ''}.{digits}f}"


def metric_table(methods):
    fields = (("annual_log", 100), ("cagr", 100), ("sharpe", 1), ("sortino", 1), ("max_drawdown", 100),
              ("market_beta", 1), ("position_exposure", 100), ("turnover", 1), ("total_transaction_costs", 100))
    return accessible_table(("方法", "年化净 log %", "CAGR %", "Sharpe", "Sortino", "最大回撤 %", "Beta",
                              "暴露 %", "换手 ×", "费用 %"),
                            [(key, *(fmt(row[field], scale) for field, scale in fields)) for key, row in methods.items()])


def accessible_table(labels, rows):
    return table(labels, rows).replace("<div class='table'>", '<div class="table" tabindex="0">', 1)


def contrast_table(case, metric, *, with_sensitivity=False):
    scale = 1 if metric == "sharpe_252" else 100
    data = []
    for key, result in case["contrasts"].items():
        row = result[metric]
        data.append([PAIR_NAMES[key], fmt(row["mean"], scale, signed=True),
                     fmt_ci(row["seed_ci95"], scale), fmt_ci(row["time_ci95"]["20"], scale),
                     *([fmt_ci(row["time_ci95"][str(d)], scale) for d in (10, 40)] if with_sensitivity else [])])
    return accessible_table(("配对", "均值差", "95% seed", "95% 20 会话",
                             *(("95% 10 会话", "95% 40 会话") if with_sensitivity else ())), data)


def html_report(result, chart):
    cases = result["cases"]
    first = cases["panel"]["contrasts"]["top20_vs_top1"]
    image = b64encode(chart.read_bytes()).decode("ascii")

    def section(which, title):
        item = cases[which]
        cost = accessible_table(("配对", "1.5 bp", "3 bp", "6 bp"), [
            [PAIR_NAMES[key], *(fmt(row["by_cost_annual_log"].get(str(rate)), 100, signed=True) for rate in ensemble.RATES)]
            for key, row in item["contrasts"].items()
        ])
        periods = []
        for tag, assets in item["by_asset"].items():
            for symbol, details in assets.items():
                members = accessible_table(("方法", "成员", "路径", "平均绝对相关", "有效成员"), [
                    [key, fmt(values["members"]), fmt(values["unique_paths"]), fmt(values["mean_abs_corr"]),
                     fmt(values["effective_members"])] for key, values in details["diversity"].items()
                ])
                periods.append(f'<details><summary>{escape(tag)} · {escape(symbol)} 指标与成员</summary>'
                               f'{metric_table(details["scenarios"][RATE])}{members}</details>')
        return f"""
<section id="{which}"><h2>{escape(title)}</h2>
<h3>年化净 log wealth 差 · pp</h3>{contrast_table(item, "annual_log")}
<details><summary>Sharpe 和最大回撤区间及区块长度敏感性</summary>
<h3>Sharpe 差</h3>{contrast_table(item, "sharpe_252", with_sensitivity=True)}
<h3>最大回撤差 · pp</h3>{contrast_table(item, "drawdown", with_sensitivity=True)}</details>
<details><summary>全部注册策略 · 三 bp</summary>{metric_table(item["metrics"][RATE])}</details>
<details><summary>费用敏感性 · 年化净 log wealth 差</summary>{cost}</details>
{"".join(periods)}</section>"""

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phase 4B-2H · 组合与稳健选择</title>
<style>
:root {{color-scheme:light;--ink:#173443;--rule:#cddce2;--blue:#1a5d82}}
* {{box-sizing:border-box}} body {{margin:0;background:#f4f8fa;color:var(--ink);font:16px/1.6 system-ui,sans-serif}}
header,main,footer {{width:min(100% - 2rem,72rem);margin:auto}} header {{padding:2.8rem 0 1.3rem}}
h1,h2,h3 {{line-height:1.18;letter-spacing:-.025em}} h1 {{font-size:2.5rem;margin:0 0 1rem}}
h2 {{font-size:1.8rem;margin:0 0 1rem}} h3 {{font-size:1.15rem}} p {{max-width:74ch}}
nav {{display:flex;flex-wrap:wrap;gap:.4rem 1.1rem}} a,summary {{color:var(--blue)}}
a {{text-underline-offset:.2em}} :focus-visible {{outline:2px solid var(--blue);outline-offset:3px}}
section {{padding:2.1rem 0;border-top:1px solid var(--rule)}} .table,.figure {{overflow:auto;background:white}}
table {{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:.88rem}}
td,th {{padding:.44rem .64rem;border-bottom:1px solid var(--rule);text-align:right}}
td:first-child,th:first-child {{text-align:left}} th {{background:#234958;color:white}} tr:nth-child(even) {{background:#edf4f7}}
summary {{cursor:pointer;padding:.6rem .12rem;font-weight:620;border-bottom:1px solid var(--rule)}}
details {{margin:.35rem 0}} figure {{margin:1rem 0}} img {{display:block;width:100%;height:auto}}
figcaption,footer {{font-size:.9rem;padding:.6rem 0;color:#496472}}
@media(max-width:560px) {{h1 {{font-size:1.9rem}} h2 {{font-size:1.48rem}} img{{min-width:46rem}}}}
</style></head>
<body><header><h1>组合、稳健选择与时间泛化</h1>
<p>Phase 4B-2H · 历史探索性研究 · 末次成熟开盘 2023-12-29</p>
<p>六资产 A Top-20 相对单冠军的三 bp 最大回撤差为 {fmt(first["drawdown"]["mean"],100,signed=True)} pp，
Sharpe 差为 {fmt(first["sharpe_252"]["mean"],signed=True)}。</p>
<nav aria-label="报告章节"><a href="#panel">六资产主比较</a><a href="#walk">逐年 Walk-Forward</a>
<a href="#transfer">零样本组合</a><a href="#SPY32">SPY 剂量</a></nav></header>
<main><figure><div class="figure" tabindex="0"><img src="data:image/png;base64,{image}" width="2046" height="806"
alt="六资产及 Walk-Forward 的收益、Sharpe 和回撤配对区间"></div>
<figcaption>圆点为差值，横线为同步 20 会话区块区间。回撤差越低代表回撤越小。</figcaption></figure>
{section("panel","六资产 · 32 步四臂")}
{section("walk","SPY 与 JPM · 2021–2023 Walk-Forward")}
{section("transfer","SPY 冻结组合的六资产零样本迁移")}
{section("SPY32","SPY · 32 步四臂")}
{section("SPY64","SPY · 64 步 A/C/D")}
{section("SPY128","SPY · 128 步 A/C/D")}
{section("SPY256","SPY · 256 步 A/C/D")}
</main><footer>Alpha Research Lab · 2026-11-25 SGT · 私有离线研究</footer></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    os.umask(0o077)
    result = summarize(arguments.run)
    arguments.output.mkdir(mode=0o700)
    write_json(arguments.output / "summary.json", result)
    chart = plots(result, arguments.output)
    (arguments.output / "dashboard.html").write_text(html_report(result, chart), encoding="utf-8")
    print("Saved verified report", arguments.output)


if __name__ == "__main__":
    main()
