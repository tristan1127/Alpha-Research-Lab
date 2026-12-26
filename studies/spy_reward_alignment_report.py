"""Verify and summarize a completed 4B-2F run from saved artifacts only."""
import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
from html import escape
import io
import math
import os
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from research import read_json, sha256, write_json
from studies import spy_reward_alignment as experiment

SEEDS, ARMS = experiment.SEEDS, experiment.ARMS
METHODS = (*ARMS, *experiment.CLASSICAL)
NAMES = dict(zip(METHODS, ("Original AlphaGPT", "Exact Ledger AlphaGPT", "Untrained AlphaGPT", "Random Search",
                          "Cash", "Buy & Hold", "Momentum 20", "Mean Reversion 20"), strict=True))
CHANNELS = ("original", "exact")
CONTRASTS = (("B", "A"), ("B", "C"), ("B", "D"), ("A", "C"), ("A", "D"), ("C", "D"))
BENCHMARK_CONTRASTS = tuple((arm, benchmark) for arm in ("A", "B") for benchmark in experiment.CLASSICAL)
PRIMARY_RATE = str(experiment.RATE)
METRICS = ("total_return", "cagr", "sharpe", "sortino", "max_drawdown", "position_exposure", "turnover",
           "total_transaction_costs", "n_trades", "average_hold_sessions", "median_hold_sessions")
EXPOSURE = ("cash_fraction", "near_full_fraction", "market_beta", "net_log_wealth",
            "static_exposure_log", "gross_timing_log", "fee_effect_log")


def distribution(values):
    if len(values) == 0:
        return {key: None for key in ("mean", "median", "p75", "p90", "p95", "sd")}
    a = np.asarray(values, dtype=float)
    quantiles = np.quantile(a, [0.5, 0.75, 0.9, 0.95])
    return dict(zip(("mean", "median", "p75", "p90", "p95", "sd"),
                    [float(a.mean()), *quantiles.tolist(), float(a.std(ddof=1)) if len(a) > 1 else 0.0], strict=True))


def spearman(x, y):
    ranks = [pd.Series(values, dtype=float).rank().to_numpy() for values in (x, y)]
    if len(ranks[0]) < 2 or any(np.ptp(values) == 0 for values in ranks):
        return None
    return float(np.corrcoef(*ranks)[0, 1])


def mean_metrics(records, names):
    return {key: mean(values) if (values := [row[key] for row in records if row[key] is not None]) else None for key in names}


def summarize_scores(rows, op_offset):
    successful = [row for row in rows if row["status"] == "ok"]
    tokens = [tuple(row["formula"]) for row in rows if row["formula"] is not None]
    return {
        "draws": len(rows), "successes": len(successful), "statuses": dict(Counter(row["status"] for row in rows)),
        "success_rate": len(successful) / len(rows), "unique": len(set(tokens)),
        "duplicates": len(tokens) - len(set(tokens)),
        "structures": len({tuple(t if t >= op_offset else -1 for t in f) for f in tokens}),
        "weight_paths": len({row["weight_sha256"] for row in successful}),
        "long_cash_paths": len({row["long_sha256"] for row in successful}),
        "all_draws": {key: distribution([row[key] for row in rows]) for key in CHANNELS},
        "successful_only": {key: distribution([row[key] for row in successful]) for key in CHANNELS},
        "net_returns_successful_only": distribution([math.expm1(row["exact"]) for row in successful]),
        "score_spearman": spearman([row["original"] for row in successful], [row["exact"] for row in successful]),
    }


def paired(xvalues, yvalues, indices):
    if any(value is None for value in (*xvalues, *yvalues)):
        return None
    delta = np.asarray(xvalues) - yvalues
    return {"mean": float(delta.mean()), "sd": float(delta.std(ddof=1)), "per_seed": delta.tolist(),
            "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum()),
            "ci95_seed": np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()}


def batch_diagnostics(batches):
    if not batches or not batches[0]["optimizer_step"]:
        return None
    raw, standardized = [], []
    for row in batches:
        for val, scaled, status in zip(row["raw_advantage"], row["standard_advantage"], row["penalty_status"], strict=True):
            raw.append((val, status is not None))
            standardized.append((scaled, status is not None))
    all_magnitude = sum(abs(value) for value, _ in standardized)
    penalty_magnitude = sum(abs(value) for value, failed in standardized if failed)
    return {
        "std_floor_rate": mean(row["std_floor_active"] for row in batches),
        "gradient_clipped_rate": mean(row["gradient_norm_preclip"] > 1.0 for row in batches),
        "raw_reward_std": distribution([row["raw_reward_std"] for row in batches]),
        "preclip": distribution([row["gradient_norm_preclip"] for row in batches]),
        "postclip": distribution([row["gradient_norm_postclip"] for row in batches]),
        "raw_advantage_all": distribution([value for value, _ in raw]),
        "raw_advantage_valid": distribution([value for value, failed in raw if not failed]),
        "raw_advantage_penalties": distribution([value for value, failed in raw if failed]),
        "penalty_feedback_count": sum(failed for _, failed in raw),
        "penalty_abs_advantage_share": penalty_magnitude / all_magnitude if all_magnitude else 0.0,
        "entropy_floor_nonzero": sum(row["entropy_floor_loss"] > 0 for row in batches),
        "entropy_fraction_fresh": mean(row["fresh"]["entropy_fraction"] for row in batches),
        "mean_elite_size": mean(row["elite"]["size"] for row in batches),
        "mean_unique_replay": mean(row["replay"]["unique_formulas"] for row in batches),
    }


def summarize_training(folder, manifest, seed_indices):
    metrics = {}
    step_rows = {arm: [] for arm in ARMS}
    offset = manifest["grammar"].index("ADD")
    for seed in SEEDS:
        metrics[str(seed)] = {}
        for arm in ARMS:
            p = folder / "training" / f"seed_{seed}" / arm
            online, probe = read_json(p / "online.json"), read_json(p / "probe.json")
            search = online["search"]
            fresh = [row for row in search["attempts"] if row["origin"] in ("policy", "random")]
            replay = [row for row in search["attempts"] if row["origin"].endswith("_replay")]
            if len(probe["rows"]) != experiment.PROBES or search["replay"]["training_scoring_calls"]:
                raise ValueError("Independent probe or replay budget violated")
            step_rows[arm].append(online["batches"])
            metrics[str(seed)][arm] = {
                "probe": summarize_scores(probe["rows"], offset),
                "fresh_online": summarize_scores([{**row["scores"], "formula": row["formula"]} for row in fresh], offset),
                "first_calls": summarize_scores([{**row["scores"], "formula": row["formula"]}
                                                 for row in fresh if row["training_score_called"]], offset),
                "attempt_status": dict(Counter(row["status"] for row in search["attempts"])),
                "feedback_status": dict(Counter(row["scores"]["status"] for row in search["attempts"])),
                "budget": {"attempts": search["attempted"], "fresh": len(fresh), "replay": len(replay),
                           "unique_calls": search["training_scoring_calls"], "successful_calls": search["successful_training_evaluations"],
                           "duplicates": search["duplicates"], "probe_draws": len(probe["rows"]),
                           "probe_calls": sum(row["status"] != "invalid_syntax" for row in probe["rows"]),
                           "optimizer_steps": online["optimizer_steps"], "sampling_batches": online["sampling_batches"]},
                "parameter_delta": online.get("parameter_delta"), "online_time": online["time"], "probe_time": probe["time"],
                "probe_entropy_fraction": experiment.dose.entropy_ratio([p for row in probe["rows"] for p in row["entropy_by_token"]]),
                "scorer_seconds": {name: sum(row["scores"].get(name, {}).get("process_cpu_seconds", 0.0)
                                            for row in fresh if row["training_score_called"])
                                   for name in ("proxy_time", "ledger_time")},
            }
    gate_failures = [[seed, arm] for seed in SEEDS for arm in ARMS
                     if metrics[str(seed)][arm]["probe"]["successes"] < experiment.MIN_OK]
    probes = {arm: [metrics[str(seed)][arm]["probe"] for seed in SEEDS] for arm in ARMS}
    avg = {}
    for arm in ARMS:
        avg[arm] = mean_metrics(probes[arm], ("draws", "successes", "success_rate", "unique", "duplicates",
                                             "structures", "weight_paths", "long_cash_paths", "score_spearman"))
        avg[arm]["statuses"] = dict(sum(map(Counter, (p["statuses"] for p in probes[arm])), Counter()))
        for mode in ("all_draws", "successful_only"):
            avg[arm][mode] = {key: mean_metrics([r[mode][key] for r in probes[arm]], tuple(probes[arm][0][mode][key]))
                              for key in CHANNELS}
        avg[arm]["net_returns_successful_only"] = mean_metrics([p["net_returns_successful_only"] for p in probes[arm]],
                                                              tuple(probes[arm][0]["net_returns_successful_only"]))
        avg[arm]["budget_total"] = dict(sum((Counter(metrics[str(seed)][arm]["budget"]) for seed in SEEDS), Counter()))
        for timing in ("online_time", "probe_time", "scorer_seconds"):
            avg[arm][timing] = dict(sum((Counter(metrics[str(seed)][arm][timing]) for seed in SEEDS), Counter()))
        avg[arm]["first_call_spearman"] = mean_metrics([metrics[str(seed)][arm]["first_calls"] for seed in SEEDS], ("score_spearman",))["score_spearman"]
        avg[arm]["diagnostics"] = batch_diagnostics([row for rows in step_rows[arm] for row in rows])
    deltas = {}
    for first, second in CONTRASTS:
        deltas[f"{first}-{second}"] = {
            mode: {key: paired([p[mode][key]["mean"] for p in probes[first]],
                              [p[mode][key]["mean"] for p in probes[second]], seed_indices) for key in CHANNELS}
            for mode in ("all_draws", "successful_only")
        }
    # Retain the outcome under a failed success gate. The primary conclusion uses the declared gate.
    return {"per_seed": metrics, "probe_aggregate": avg, "probe_contrasts": deltas,
            "probe_gate_failures": gate_failures, "primary_gate_passed": not gate_failures,
            "primary": deltas["B-A"]["successful_only"]["exact"] if not gate_failures else None,
            "step_rows": step_rows}


def summarize_selection(folder):
    data = [read_json(folder / "selection" / f"seed_{seed}.json") for seed in SEEDS]
    per_seed = {}
    for seed in data:
        per_seed[str(seed["seed"])] = {
            "K": seed["K"], "arms": {
                arm: {
                    "champion": info["champion"],
                    "candidate_count": len(info["candidates"]),
                    "valid_count": sum("metrics" in r for r in info["candidates"]),
                    "time": info["time"],
                    "rank_transfer": {key: spearman([r["scores"][key] for r in info["candidates"] if "metrics" in r],
                                                    [r["metrics"]["total_return"] for r in info["candidates"] if "metrics" in r])
                                      for key in CHANNELS},
                } for arm, info in seed["arms"].items()
            }
        }
    aggregates = {}
    for arm in ARMS:
        rows = [item["arms"][arm] for item in per_seed.values()]
        aggregates[arm] = {
            **mean_metrics([r["champion"]["metrics"] for r in rows], METRICS[:9]),
            "mean_candidates": mean(r["candidate_count"] for r in rows),
            "mean_valid": mean(r["valid_count"] for r in rows),
            "rank_transfer": mean_metrics([r["rank_transfer"] for r in rows], CHANNELS),
        }
    return {"per_seed": per_seed, "aggregate": aggregates}


def blocks(n):
    rng = np.random.default_rng(420)
    starts = rng.integers(n, size=(2000, math.ceil(n / 20)))
    return ((starts[:, :, None] + np.arange(20)) % n).reshape(len(starts), -1)[:, :n]


def development_summary(folder, seed_indices):
    directory = folder / "development"
    seeds = [read_json(directory / f"seed_{seed}.json") for seed in SEEDS]
    classical, dates = read_json(directory / "classical.json"), read_json(directory / "dates.json")
    scenarios, curves, contrasts, benchmarks = {}, {}, {}, {}
    for rate in experiment.RATES:
        rate_key = str(rate)
        accounts = {arm: [seed[rate_key][arm] for seed in seeds] for arm in ARMS}
        accounts.update({name: [classical[rate_key][name]] * len(SEEDS) for name in experiment.CLASSICAL})
        for records in accounts.values():
            if any(len(r["equity"]) != len(dates) or len(r["holding_returns"]) != len(dates) - 1 for r in records):
                raise ValueError("Development accounts are not calendar aligned")
        scenarios[rate_key] = {arm: mean_metrics([r["metrics"] for r in records], (*METRICS, *EXPOSURE))
                               for arm, records in accounts.items()}
        if rate_key != PRIMARY_RATE:
            continue
        curves = {arm: {key: np.asarray([r[key] for r in records]).mean(axis=0).tolist()
                        for key in ("equity", "drawdown", "target_weights")} for arm, records in accounts.items()}
        time_indices = blocks(len(dates) - 1)
        paths = {arm: np.asarray([r["holding_returns"] for r in accounts[arm]]) for arm in METHODS}
        boot_net = {arm: np.array([np.prod(1 + path[:, idx], axis=1).mean() for idx in time_indices])
                    for arm, path in paths.items()}
        for a, b in (*CONTRASTS, *BENCHMARK_CONTRASTS):
            x, y = ([r["metrics"]["total_return"] for r in accounts[arm]] for arm in (a, b))
            target = contrasts if b in ARMS else benchmarks
            target[f"{a}-{b}"] = {**paired(x, y, seed_indices),
                                    "ci95_time": np.quantile(boot_net[a] - boot_net[b], [.025, .975]).tolist()}
    per_seed = {str(seed): {rate: {arm: rec["metrics"] for arm, rec in rows.items()} for rate, rows in saved.items()}
                for seed, saved in zip(SEEDS, seeds, strict=True)}
    return {"scenarios": scenarios, "curves_3bp": curves, "open_times": dates,
            "per_seed": per_seed, "contrasts_3bp": contrasts, "benchmark_contrasts_3bp": benchmarks}


def summarize(folder):
    manifest = read_json(folder / "manifest.json")
    stage_times = {}
    for stage in experiment.STAGES:
        freeze = experiment.verify_stage(folder, stage)
        stage_times[stage] = {"time": freeze["time"], "units_time": freeze["units_time"],
                              "freeze_sha256": sha256(folder / f"{stage}_freeze.json"),
                              "access": read_json(folder / stage / "access.json")}
    rng = np.random.default_rng(421)
    seed_indices = rng.integers(len(SEEDS), size=(10_000, len(SEEDS)))
    return {"protocol": experiment.PROTOCOL, "manifest": manifest, "stages": stage_times,
            "training": summarize_training(folder, manifest, seed_indices), "selection": summarize_selection(folder),
            "development": development_summary(folder, seed_indices)}


def plots(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def encode(fig):
        with io.BytesIO() as output:
            fig.savefig(output, format="png", dpi=155)
            plt.close(fig)
            return base64.b64encode(output.getvalue()).decode("ascii")

    train = report["training"]
    steps = train["step_rows"]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    colors = dict(zip(METHODS, ("#236488", "#b65734", "#428365", "#715391", "#686c73",
                               "#153e4f", "#878b2d", "#b84068"), strict=True))
    for arm in ("A", "B", "C"):
        step = list(zip(*steps[arm], strict=True))
        for axis, key in zip(ax[0, :2], CHANNELS, strict=True):
            axis.plot([mean(row["fresh"][key] for row in rows) for rows in step], label=f"{arm} fresh", color=colors[arm])
            axis.plot([mean(row["replay"][key] for row in rows) for rows in step], color=colors[arm], ls=":", label=f"{arm} replay")
        ax[0, 2].plot([100 * mean(row["fresh"]["entropy_fraction"] for row in rows) for rows in step], label=arm, color=colors[arm])
        if arm == "C":
            continue
        ax[1, 0].plot([mean(row["raw_reward_std"] for row in rows) for rows in step], label=arm, color=colors[arm])
        ax[1, 1].plot([mean(row["gradient_norm_preclip"] for row in rows) for rows in step], label=arm, color=colors[arm])
    ax[1, 0].axhline(.1, color="#444444", ls="--", label="std floor")
    ax[1, 1].axhline(1, color="#444444", ls="--", label="clip")
    for axis, title in zip(ax.flat, ("Proxy reward", "Exact log wealth / failure penalty", "Entropy / legal max (%)",
                                    "Raw reward standard deviation", "Gradient L2 before clip", "Successful probe means"), strict=True):
        axis.set_title(title)
        axis.grid(alpha=.22)
        if axis != ax[1, 2]:
            axis.set_xlabel("Batch (0-indexed)")
            axis.legend(fontsize=7, ncol=2)
    data = [[row[arm]["probe"]["successful_only"]["exact"]["mean"] for row in train["per_seed"].values()
             if row[arm]["probe"]["successes"]] for arm in ARMS]
    ax[1, 2].boxplot(data, tick_labels=ARMS)
    training_plot = encode(fig)

    development = report["development"]
    dates = [datetime.fromtimestamp(value, timezone.utc).date() for value in development["open_times"]]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    for arm in METHODS:
        values = development["curves_3bp"][arm]
        for axis, key in ((ax[0, 0], "equity"), (ax[0, 1], "drawdown")):
            axis.plot(dates, values[key], color=colors[arm], lw=1.25, label=NAMES[arm])
        ax[1, 0].plot([10000 * rate for rate in experiment.RATES],
                      [100 * development["scenarios"][str(rate)][arm]["total_return"]
                       for rate in experiment.RATES], "o-", color=colors[arm], label=NAMES[arm])
    ax[0, 0].set_title("Mean net equity at 3 bp")
    ax[0, 1].set_title("Mean account drawdown at 3 bp")
    ax[0, 1].invert_yaxis()
    ax[1, 0].set(xlabel="One-way cost (bp)", ylabel="Net return (%)", title="Frozen formula cost sensitivity")
    ax[0, 0].legend(fontsize=7, ncol=2)
    contrasts = development["contrasts_3bp"]
    for i, values in enumerate(contrasts.values()):
        ax[1, 1].hlines(i, *[100 * v for v in values["ci95_time"]], color="#236488")
        ax[1, 1].scatter(100 * values["mean"], i, color="#b65734", zorder=3)
    ax[1, 1].axvline(0, color="#444444", ls="--")
    ax[1, 1].set(yticks=range(len(contrasts)), yticklabels=list(contrasts),
                  xlabel="Paired net return difference (pp)", title="Synchronous 20-session block intervals")
    for axis in ax.flat:
        axis.grid(alpha=.22)
    return training_plot, encode(fig)


def table(labels, rows):
    head = "".join(f"<th scope='col'>{escape(str(label))}</th>" for label in labels)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<div class='table'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def fmt(value, scale=1, decimals=3):
    return "—" if value is None else f"{scale * value:.{decimals}f}"


def html_report(result):
    train, selection, dev = (result[k] for k in ("training", "selection", "development"))
    train_chart, dev_chart = plots(result)
    p = train["primary"]
    headline = ("固定 probe 成功率门槛未满足，保留所有抽样结果。"
                if p is None else f"固定 probe 的 B−A 均值差为 {p['mean']:+.4f}，95% 配对 seed 区间 "
                 f"[{p['ci95_seed'][0]:+.4f}, {p['ci95_seed'][1]:+.4f}]。")
    probe_rows = []
    budgets = []
    for arm, row in train["probe_aggregate"].items():
        for mode, label in (("all_draws", "含失败罚分"), ("successful_only", "仅成功")):
            for channel in CHANNELS:
                values = row[mode][channel]
                probe_rows.append([arm, channel, label, *[fmt(values[k]) for k in ("mean", "median", "p75", "p90", "p95")]])
        b = row["budget_total"]
        budgets.append([arm, *(b.get(k, 0) for k in ("attempts", "unique_calls", "duplicates", "replay", "optimizer_steps",
                                                   "probe_calls")), fmt(row["online_time"]["process_cpu_seconds"], decimals=1),
                        fmt(row["probe_time"]["process_cpu_seconds"], decimals=1)])
    dev_rows = [[name, *[fmt(dev["scenarios"][PRIMARY_RATE][name][k],
                            100 if k in {"total_return", "cagr", "max_drawdown", "position_exposure", "total_transaction_costs"} else 1)
                         for k in METRICS]] for name in METHODS]
    exposure_rows = [[name, *[fmt(dev["scenarios"][PRIMARY_RATE][name][k], 1 if k == "market_beta" else 100)
                             for k in EXPOSURE]] for name in METHODS]
    selection_rows = [[arm, fmt(row["total_return"], 100), fmt(row["mean_valid"], decimals=1),
                       fmt(row["rank_transfer"]["original"]), fmt(row["rank_transfer"]["exact"])]
                      for arm, row in selection["aggregate"].items()]
    paired_rows = [[pair, fmt(record["mean"], 100), record["wins"],
                    " .. ".join(fmt(v, 100) for v in record["ci95_time"])]
                   for pair, record in dev["contrasts_3bp"].items()]
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 4B-2F · SPY 奖励对齐</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;color:#142632;background:#f8fafc;margin:3rem auto;padding:0 1rem;max-width:1250px}}
h1,h2{{line-height:1.22}}h2{{margin-top:2rem}}img{{width:100%;height:auto}}.table{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{padding:.45rem .65rem;text-align:right;border:1px solid #d8e1e7}}th:first-child,td:first-child{{text-align:left}}
th{{background:#1f4d61;color:white}}tr:nth-child(even){{background:#edf5f7}}
</style>
<main><h1>SPY 奖励对齐实验</h1>
<p>{escape(headline)} Training probes 共享历史行情。2021–2023 结果只作探索性比较。</p>
<p>A 原奖励，B 精确账本奖励，C 未训练策略，D 随机公式搜索。</p>
<h2>训练过程</h2><img src="data:image/png;base64,{train_chart}" alt="奖励、熵、标准差、梯度及固定 probe 分布">
{table(("臂", "指标", "口径", "均值", "中位", "p75", "p90", "p95"), probe_rows)}
<h2>预算与实际计算</h2>
{table(("臂", "Attempts", "首次调用", "重复", "Replay", "更新", "Probe calls", "Online CPU 秒", "Probe CPU 秒"), budgets)}
<h2>Selection</h2>
{table(("臂", "冠军净收益 %", "平均可用候选", "原分与 Selection Spearman", "账本分与 Selection Spearman"), selection_rows)}
<h2>Development 经济表现</h2>
<img src="data:image/png;base64,{dev_chart}" alt="权益、回撤、冻结冠军成本敏感性与同步时间区块区间">
{table(("臂", "净累计 %", "CAGR %", "Sharpe", "Sortino", "最大回撤 %", "暴露 %", "换手 ×", "费用 %", "交易数", "平均持仓", "中位持仓"), dev_rows)}
{table(("配对", "均值差 pp", "胜数 / 10", "95% 时间块区间 pp"), paired_rows)}
<h2>市场暴露</h2>
<p>静态项使用路径平均权重与同一市场区间。择时项与费用项加上静态项等于净 log wealth，属于事后分解。</p>
{table(("臂", "空仓 %", "接近满仓 %", "Beta", "净 log %", "静态暴露 log %", "权重时序 log %", "费用 log %"), exposure_rows)}
</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    folder = parser.parse_args().run
    os.umask(0o077)
    result = summarize(folder)
    html = html_report(result)
    write_json(folder / "summary.json", result)
    with (folder / "report.html").open("x", encoding="utf-8") as stream:
        stream.write(html)
    print(folder / "report.html")


if __name__ == "__main__":
    main()
