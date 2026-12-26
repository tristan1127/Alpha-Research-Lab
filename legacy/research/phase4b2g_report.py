"""Verify the frozen research stages and write private statistics and standalone plots."""
from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter
from functools import lru_cache
from html import escape
from pathlib import Path
from statistics import mean
from struct import unpack

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studies import phase4b2g as study
from studies import spy_reward_alignment as shared
from studies import spy_reward_alignment_report as stats
from model_core.vocab import FORMULA_VOCAB
from research import read_json, sha256, write_json

RATE = str(shared.RATE)
CONTRASTS = ("A-D", "A-C", "B-A", "C-D")
METRICS = (*stats.METRICS, *stats.EXPOSURE)
NAMES = {"cash": "现金", "buy_and_hold": "买入持有", "momentum_20": "动量 20",
         "mean_reversion_sma_20": "均线反转 20", "weight_25": "恒定 25%", "weight_50": "恒定 50%",
         "A": "A 原奖励", "B": "B 精确账本", "C": "C 未训练", "D": "D 随机搜索", "top5": "Top-5", "top20": "Top-20",
         **{f"match_{arm}": f"{arm} 暴露匹配" for arm in study.ARMS}}
COLORS = {"A": "#17577f", "B": "#a64720", "C": "#596773", "D": "#79588d",
          "top5": "#257080", "top20": "#925b15"}
MARKERS = {"A": "o", "C": "s", "D": "^", "top5": "D", "top20": "P"}


@lru_cache(maxsize=2)
def resamplers(n_sessions, n_seeds):
    seeds = np.random.default_rng(421).integers(n_seeds, size=(10_000, n_seeds))
    indices = stats.blocks(n_sessions)
    blocks = np.stack([np.bincount(row, minlength=n_sessions) for row in indices])
    return seeds, blocks


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def annual_log(record):
    return 252 * record["metrics"]["net_log_wealth"] / len(record["holding_returns"])


def paired_delta(left, right):
    """Paired arrays are asset × seed × aligned holding period."""
    paths = lambda sets: np.log1p(np.asarray([[r["holding_returns"] for r in row] for row in sets]))
    delta = paths(left) - paths(right)
    _, n_seeds, n_days = delta.shape
    seed_draws, block_counts = resamplers(n_days, n_seeds)
    per_asset_seed = delta.mean(axis=2) * 252
    per_seed = per_asset_seed.mean(axis=0)
    per_day = delta.mean(axis=(0, 1))
    estimate = float(per_seed.mean())
    seed_ci = interval(per_seed[seed_draws].mean(axis=1))
    time_ci = interval(block_counts @ per_day * (252 / n_days))
    cumulative = np.asarray([[a["metrics"]["total_return"] - b["metrics"]["total_return"]
                              for a, b in zip(x, y, strict=True)] for x, y in zip(left, right, strict=True)])
    return {
        "mean": estimate, "per_seed": per_seed.tolist(), "per_asset": per_asset_seed.mean(axis=1).tolist(),
        "seed_wins": int((per_seed > 0).sum()), "asset_wins": int((per_asset_seed.mean(axis=1) > 0).sum()),
        "ci95_seed": seed_ci, "ci95_time": time_ci, "mean_cumulative_difference": float(cumulative.mean()),
        "economic_threshold": .01, "positive_both_intervals": min(seed_ci[0], time_ci[0]) > 0,
        "above_economic_threshold_both_intervals": min(seed_ci[0], time_ci[0]) > .01,
    }


def account_grid(evaluation, label, rate):
    result = {}
    for symbol, seeds in evaluation.items():
        classical = seeds[0]["accounts"]["classical"][rate]
        accounts = [entry["accounts"][label][rate] for entry in seeds]
        if f"{label}_ensembles" in seeds[0]["accounts"]:
            accounts = [{**row, **entry["accounts"][f"{label}_ensembles"][rate]}
                        for row, entry in zip(accounts, seeds, strict=True)]
        result[symbol] = {**{method: [row[method] for row in accounts] for method in accounts[0]},
                          **{method: [record] * len(seeds) for method, record in classical.items()}}
    return result


def metrics(records):
    return {**stats.mean_metrics([r["metrics"] for r in records], METRICS),
            "annual_log_wealth": mean(annual_log(r) for r in records)}


def scenario(grid, classes):
    methods = tuple(next(iter(grid.values())))
    groups = {}
    for symbol in grid:
        groups.setdefault(classes[symbol], []).append(symbol)

    def averaged(symbols):
        return {method: metrics([r for symbol in symbols for r in grid[symbol][method]]) for method in methods}

    return {"aggregate": averaged(grid), "per_asset": {symbol: averaged([symbol]) for symbol in grid},
            "per_class": {key: averaged(members) for key, members in groups.items()},
            "per_seed": {symbol: {str(seed): {method: {**grid[symbol][method][i]["metrics"],
                                                       "annual_log_wealth": annual_log(grid[symbol][method][i])}
                                              for method in methods}
                                  for i, seed in enumerate(study.SEEDS)}
                         for symbol in grid}}


def contrast(grid, left, right, symbols):
    return paired_delta([grid[s][left] for s in symbols], [grid[s][right] for s in symbols])


def experiment(evaluation, label, classes, pairs, *, panel=False):
    scenarios, sensitivity = {}, {}
    for rate in shared.RATES:
        key = str(rate)
        grid = account_grid(evaluation, label, key)
        scenarios[key] = scenario(grid, classes)
        sensitivity[key] = {pair: contrast(grid, *pair.split("-"), tuple(grid)) for pair in pairs}
    grid = account_grid(evaluation, label, RATE)
    full = tuple(grid)
    fixed = {arm: contrast(grid, arm, f"match_{arm}", full) for arm in study.ARMS if arm in grid[full[0]]}
    result = {"scenarios": scenarios, "paired_by_rate": sensitivity, "exposure_matched_3bp": fixed}
    if panel:
        grouped = {name: tuple(s for s in full if classes[s] == name) for name in dict.fromkeys(classes.values())}
        robustness = {}
        for pair in pairs:
            a, b = pair.split("-")
            robustness[pair] = {
                "by_asset": {symbol: contrast(grid, a, b, (symbol,)) for symbol in full},
                "by_class": {name: contrast(grid, a, b, symbols) for name, symbols in grouped.items()},
                "leave_asset_out": {s: contrast(grid, a, b, tuple(x for x in full if x != s)) for s in full if len(full) > 1},
                "leave_class_out": {name: contrast(grid, a, b, tuple(x for x in full if x not in symbols))
                                    for name, symbols in grouped.items() if len(symbols) < len(full)},
            }
        result["robustness_3bp"] = robustness
    return result


def probe_summary(rows):
    result = stats.summarize_scores(rows, FORMULA_VOCAB.operator_offset)
    result["entropy_fraction"] = study.dose.entropy_ratio([point for row in rows for point in row["entropy_by_token"]])
    return result


def count_online(online, probe):
    search = online["search"]
    rows = search["attempts"]
    replay = search["replay"]
    return {
        "attempts": len(rows), "fresh": len(rows) - replay["elite_attempts"] - replay["bootstrap_attempts"],
        "replay": replay["elite_attempts"] + replay["bootstrap_attempts"], "replay_calls": replay["training_scoring_calls"],
        "calls": search["training_scoring_calls"], "successes": search["successful_training_evaluations"],
        "duplicates": search["duplicates"], "legal_attempts": len(rows) - search["invalid_syntax"],
        "updates": online["updates"], "probe_draws": len(probe["rows"]),
        "probe_calls": sum(row["status"] != "invalid_syntax" for row in probe["rows"]),
        "successful_probes": sum(row["status"] == "ok" for row in probe["rows"]),
        "online_cpu": online["time"]["process_cpu_seconds"], "online_wall": online["time"]["wall_seconds"],
        "probe_cpu": probe["time"]["process_cpu_seconds"], "probe_wall": probe["time"]["wall_seconds"],
    }


def average_dict(dicts):
    return stats.mean_metrics(dicts, tuple(dicts[0]))


def selection_summary(rows):
    return {"best": mean(r["champion"]["metrics"]["total_return"] for r in rows),
            "p95": mean(r["selection"]["p95"] for r in rows),
            "mean_candidate": mean(r["selection"]["mean"] for r in rows),
            "median_candidate": mean(r["selection"]["median"] for r in rows),
            "available": mean(r["eligible"] for r in rows),
            "rank_correlation": average_dict([{"rho": r["training_to_selection_spearman"]} for r in rows])["rho"],
            "training_best": mean(r["training_best"] for r in rows),
            "training_p95": mean(r["training_original"]["p95"] for r in rows),
            "bookkeeping": average_dict([{k: v for k, v in r["bookkeeping"].items() if isinstance(v, (int, float))
                                           } for r in rows]),
            "cpu_seconds": mean(r["bookkeeping"].get("checkpoint_elapsed", r["bookkeeping"]["last_call_elapsed"])[
                "process_cpu_seconds"] for r in rows),
            "wall_seconds": mean(r["bookkeeping"].get("checkpoint_elapsed", r["bookkeeping"]["last_call_elapsed"])[
                "wall_seconds"] for r in rows)}


def checked_study(root):
    manifest = read_json(root / "manifest.json")
    names = [f"{symbol}_{seed}" for seed in study.SEEDS for symbol in manifest["symbols"]]
    stamps, receipts, times = {}, {}, {}
    for stage in study.STAGES:
        freeze = root / f"{stage}_freeze.json"
        stamps[stage] = study.verify_stage(root, stage, names)
        stamp = read_json(freeze)
        receipts[stage] = {"sha256": stamps[stage], "frozen_utc": stamp["frozen_utc"], "jobs": len(names)}
        jobs, accesses = [], []
        expected = {key: value for key, value in stamps.items() if key != stage}
        for name in names:
            path = root / stage / name
            access, job = (read_json(path / kind) for kind in ("access.json", "complete.json"))
            if (access["previous"] != expected or access["opened_utc"] > job["finished_utc"]
                    or job["finished_utc"] > stamp["frozen_utc"]
                    or access["maturity_day"] != str(shared.END_DATES[stage])
                    or any(access["opened_utc"] < receipts[key]["frozen_utc"] for key in expected)):
                raise ValueError("Access did not respect cohort freeze and maturity")
            jobs.append(job)
            accesses.append(access)
        times[stage] = {"wall_seconds": stamp["time"]["wall_seconds"],
                        "worker_cpu_seconds": sum(j["time"]["process_cpu_seconds"] for j in jobs),
                        "first_opened_utc": min(r["opened_utc"] for r in accesses),
                        "last_finished_utc": max(j["finished_utc"] for j in jobs)}
    return {"execution_commit": manifest["execution_commit"], "stage_receipts": receipts, "times": times}


def load_evaluation(root, symbols):
    result = {s: [read_json(root / "development" / f"{s}_{seed}" / "evaluation.json")
                  for seed in study.SEEDS] for s in symbols}
    calendar = next(iter(result.values()))[0]["open_times"]
    if any(item["open_times"] != calendar for seeds in result.values() for item in seeds):
        raise ValueError("Evaluation calendar misalignment")
    for rows in result.values():
        for item in rows:
            for rates in item["accounts"].values():
                for accounts in rates.values():
                    for record in accounts.values():
                        returns = np.asarray(record["holding_returns"])
                        if len(calendar) != len(returns) + 1 or not np.isclose(
                            np.log1p(returns).sum(), record["metrics"]["net_log_wealth"], rtol=1e-10, atol=1e-11,
                        ):
                            raise ValueError("Final equity does not reconcile to the time series")
    return result


def panel_training(root, symbols):
    result = {}
    for symbol in symbols:
        data = {arm: [] for arm in study.ARMS}
        selected = {arm: [] for arm in study.ARMS}
        for seed in study.SEEDS:
            path = root / "training" / f"{symbol}_{seed}"
            selection = read_json(root / "selection" / f"{symbol}_{seed}" / "selection.json")["doses"]["32"]
            for arm in study.ARMS:
                online = read_json(path / arm / "online.json")
                probe, = read_json(path / arm / "probes.json").values()
                data[arm].append({"seed": seed, "budget": count_online(online, probe), "probe": probe_summary(probe["rows"])})
                selected[arm].append(selection[arm])
            expected = min(item[-1]["budget"]["calls"] for item in data.values())
            if any(item["bookkeeping"]["calls"] != expected for item in selection.values()):
                raise ValueError("Four-arm Selection was not matched")
        result[symbol] = {arm: {"runs": data[arm], "selection": selection_summary(selected[arm])} for arm in study.ARMS}
    return result


def dose_diagnostics(online, step):
    if not step:
        return {}
    rows = online["search"]["attempts"][:step * study.BATCH]
    recent = rows[-min(step, 8) * study.BATCH:]
    recent_batches = online["batches"][max(0, step - 8):step]
    replay = Counter(tuple(r["formula"]) for r in recent if r["origin"] in ("bootstrap_replay", "elite_replay"))
    recent_scores = [r["scores"] for r in recent if r["training_score_called"]]
    full = [r["scores"] for r in rows if r["training_score_called"] and r["status"] == "ok"]
    structures = {tuple(t if t >= FORMULA_VOCAB.operator_offset else -1 for t in r["formula"])
                  for r in rows if r["training_score_called"]}
    replay_total = replay.total()
    return {"fresh_mean_recent": mean(r["fresh"]["original"] for r in recent_batches),
            "fresh_entropy_recent": mean(r["fresh"]["entropy_fraction"] for r in recent_batches),
            "fresh_p95_recent": stats.distribution([r["original"] for r in recent_scores])["p95"],
            "replay_hhi_recent": sum((v / replay_total) ** 2 for v in replay.values()),
            "replay_unique_recent": len(replay), "replay_top10_share_recent": sum(n for _, n in replay.most_common(10)) / replay_total,
            "elite_median_age_recent": mean(np.median(r["elite"]["ages"]) for r in recent_batches),
            "clip_rate": mean(r["gradient_norm_preclip"] > 1 for r in online["batches"][:step]),
            "preclip_l2": mean(r["gradient_norm_preclip"] for r in recent_batches),
            "floor_rate": mean(r["std_floor_active"] for r in online["batches"][:step]),
            "distinct_structures": len(structures), "distinct_weight_paths": len({r["weight_sha256"] for r in full}),
            "distinct_long_cash_paths": len({r["long_sha256"] for r in full}),
            "weight_path_fraction": len({r["weight_sha256"] for r in full}) / len(full)}


def scaling(root, evaluation):
    symbols = {"SPY": "broad_market_etf"}
    selected = [read_json(root / "selection" / f"SPY_{seed}" / "selection.json")["doses"] for seed in study.SEEDS]
    selected_steps = tuple(str(step) for step in study.DOSES if step)
    results = {}
    probes = {str(step): {arm: [] for arm in study.SCALE_ARMS} for step in study.DOSES}
    diagnostics = {step: [] for step in selected_steps}
    budgets = {arm: [] for arm in study.SCALE_ARMS}
    for seed, choices in zip(study.SEEDS, selected, strict=True):
        for arm in study.SCALE_ARMS:
            path = root / "training" / f"SPY_{seed}" / arm
            online = read_json(path / "online.json")
            sampled = read_json(path / "probes.json")
            if arm == "A":
                for step in study.DOSES:
                    probes[str(step)][arm].append(probe_summary(sampled[str(step)]["rows"]))
                for step in selected_steps:
                    diagnostics[step].append(dose_diagnostics(online, int(step)))
                    if any(row["bookkeeping"]["calls"] != online["step_counts"][step] for row in choices[step].values()):
                        raise ValueError("Scaling Selection candidate calls differ across matched arms")
                last_probe = sampled["256"]
            else:
                last_probe = sampled["0"]
                probe = probe_summary(last_probe["rows"])
                for by_arm in probes.values():
                    by_arm[arm].append(probe)
            totals = count_online(online, last_probe)
            totals["probe_draws"] = sum(len(v["rows"]) for v in sampled.values())
            totals["probe_calls"] = sum(row["status"] != "invalid_syntax" for v in sampled.values() for row in v["rows"])
            totals["successful_probes"] = sum(row["status"] == "ok" for v in sampled.values() for row in v["rows"])
            totals["probe_cpu"] = sum(v["time"]["process_cpu_seconds"] for v in sampled.values())
            totals["probe_wall"] = sum(v["time"]["wall_seconds"] for v in sampled.values())
            budgets[arm].append({"seed": seed, **totals})

    def by_probe(rows):
        return {**stats.mean_metrics(rows, ("successes", "unique", "structures", "weight_paths", "long_cash_paths",
                                           "entropy_fraction")),
                "all_original": average_dict([v["all_draws"]["original"] for v in rows]),
                "successful_original": average_dict([v["successful_only"]["original"] for v in rows]),
                "successful_exact": average_dict([v["successful_only"]["exact"] for v in rows]),
                "seeds_meeting_87": sum(v["successes"] >= 87 for v in rows), "per_seed": rows}

    for step in study.DOSES:
        key = str(step)
        results[key] = {"probes": {a: by_probe(rows) for a, rows in probes[key].items()}}
        if not step:
            continue
        pairs = ("A-D", "A-C", "top5-A", "top20-A")
        results[key].update(experiment(evaluation, key, symbols, pairs))
        results[key]["diagnostics"] = average_dict(diagnostics[key])
        results[key]["diagnostics_per_seed"] = diagnostics[key]
        results[key]["selection"] = {arm: selection_summary([r[key][arm] for r in selected]) for arm in study.SCALE_ARMS}
        results[key]["selection"]["ensemble"] = {
            f"top{n}": stats.mean_metrics([r[key]["A"][f"top{n}_selection"] for r in selected],
                                          ("total_return", "cagr", "sharpe", "position_exposure")) for n in (5, 20)}
        results[key]["selection_per_seed"] = {str(seed): {arm: r[key][arm] for arm in study.SCALE_ARMS}
                                               for seed, r in zip(study.SEEDS, selected, strict=True)}
    seed_draws, _ = resamplers(len(evaluation["SPY"][0]["open_times"]) - 1, len(study.SEEDS))
    zero = results["0"]["probes"]["A"]
    for key, row in results.items():
        a = row["probes"]["A"]["per_seed"]
        def diff_probes(mode, metric):
            return stats.paired([r[mode]["original"][metric] for r in a],
                                [r[mode]["original"][metric] for r in zero["per_seed"]], seed_draws)
        row["probe_delta_vs_0"] = {
            mode: {metric: diff_probes(mode, metric) for metric in ("mean", "median", "p90", "p95")}
            for mode in ("all_draws", "successful_only")}
        if key == "0":
            continue
        row["relative_to_32"] = {}
        for arm in ("C", "D"):
            pair = f"A-{arm}"
            effect = row["paired_by_rate"][RATE][pair]["per_seed"]
            ref = results["32"]["paired_by_rate"][RATE][pair]["per_seed"]
            x = [r[key]["A"]["champion"]["metrics"]["total_return"] - r[key][arm]["champion"]["metrics"]["total_return"]
                 for r in selected]
            y = [r["32"]["A"]["champion"]["metrics"]["total_return"] - r["32"][arm]["champion"]["metrics"]["total_return"]
                 for r in selected]
            row["relative_to_32"][pair] = {"selection_gap_change": stats.paired(x, y, seed_draws),
                                          "development_gap_change": stats.paired(effect, ref, seed_draws),
                                          "selection_gap": stats.paired(x, [0.] * len(x), seed_draws)}
    return {"doses": results, "budgets": budgets}


def summarize(root):
    inv = read_json(root / "inputs" / "inventory.json")
    roots = {name: root / name for name in ("panel", "scaling")}
    receipts = {name: checked_study(path) for name, path in roots.items()}
    classes = {s: inv["assets"][s]["risk_class"] for s in inv["panel"]}
    panel_eval = load_evaluation(roots["panel"], inv["panel"])
    scale_eval = load_evaluation(roots["scaling"], ["SPY"])
    return {"protocol": study.PROTOCOL, "inventory": inv, "receipts": receipts,
            "transfer": experiment(panel_eval, "transfer", classes, CONTRASTS, panel=True),
            "replication": experiment(panel_eval, "32", classes, CONTRASTS, panel=True),
            "panel_training": panel_training(roots["panel"], inv["panel"]),
            "scaling": scaling(roots["scaling"], scale_eval)}


def save_plot(fig, path):
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def plots(result, folder):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a5b2bb", "axes.titleweight": "semibold", "grid.color": "#dce4e9",
                         "text.color": "#182c39", "axes.labelcolor": "#182c39", "axes.axisbelow": True})
    assets = result["inventory"]["panel"]
    generated = {}
    outcomes = (("annual_log_wealth", "Annualized net log wealth (%)"), ("max_drawdown", "Maximum drawdown (%)"),
                ("position_exposure", "Mean market exposure (%)"), ("total_transaction_costs", "Fees (% of starting equity)"))
    for name, title in (("transfer", "Zero-shot formula transfer"), ("replication", "Per-asset search replication")):
        local = result[name]["scenarios"][RATE]["per_asset"]
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.5), layout="constrained")
        locations = np.arange(len(assets))
        for ax, (metric, label) in zip(axes.flat, outcomes, strict=True):
            for idx, arm in enumerate(study.ARMS):
                ax.bar(locations + .19 * (idx - 1.5), [100 * local[s][arm][metric] for s in assets], width=.17,
                       color=COLORS[arm], label=arm)
            ax.set(xticks=locations, xticklabels=assets, title=label)
            ax.grid(axis="y", alpha=.75)
            ax.axhline(0, lw=.7, color="#7b8892")
        axes[0, 0].legend(frameon=False, ncol=4)
        fig.suptitle(f"{title}  |  3 bp each side, 2021–2023", fontsize=15, fontweight="semibold")
        generated[name] = folder / f"{name}_cross_asset.png"
        save_plot(fig, generated[name])

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained", sharey=True)
    labels = ["Panel", *assets]
    for ax, name in zip(axes, ("transfer", "replication"), strict=True):
        part = result[name]
        values = [part["paired_by_rate"][RATE]["A-D"], *(part["robustness_3bp"]["A-D"]["by_asset"][s] for s in assets)]
        for i, row in enumerate(values):
            ax.plot(np.asarray(row["ci95_time"]) * 100, [i, i], color=COLORS["A"], lw=2)
            ax.plot(row["mean"] * 100, i, "o", color=COLORS["A"], ms=5)
        ax.axvline(0, color="#7f8c96", lw=1)
        ax.axvline(1, color="#a64720", lw=1, ls="--")
        ax.set(yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels) - .45, -.55),
               title="Zero-shot transfer" if name == "transfer" else "Per-asset replication",
               xlabel="A minus D (annualized log pp)")
        ax.grid(axis="x", alpha=.75)
    fig.suptitle("A vs random search  |  Paired 95% synchronized time-block intervals", fontsize=14, fontweight="semibold")
    generated["pairs"] = folder / "cross_asset_intervals.png"
    save_plot(fig, generated["pairs"])

    doses = result["scaling"]["doses"]
    steps = tuple(k for k in study.DOSES if k)
    all_rows = [doses[str(k)] for k in study.DOSES]
    rows = all_rows[1:]
    calls = [r["selection"]["A"]["bookkeeping"]["calls"] for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7), layout="constrained")
    for arm in study.SCALE_ARMS:
        line = {"label": arm, "color": COLORS[arm], "marker": MARKERS[arm], "lw": 1.8, "ms": 4}
        axes[0, 0].plot(study.DOSES, [r["probes"][arm]["all_original"]["mean"] for r in all_rows], **line)
        axes[0, 1].plot(study.DOSES, [r["probes"][arm]["successful_original"]["p90"] for r in all_rows], **line)
        axes[0, 2].plot(calls, [r["selection"][arm]["training_best"] for r in rows], **line)
        axes[1, 0].plot(calls, [100 * r["selection"][arm]["best"] for r in rows], **line)
        axes[1, 1].plot(steps, [100 * r["scenarios"][RATE]["aggregate"][arm]["annual_log_wealth"] for r in rows], **line)
        axes[1, 2].plot(calls, [r["selection"][arm]["cpu_seconds"] for r in rows], **line)
    for arm in ("top5", "top20"):
        axes[1, 1].plot(steps, [100 * r["scenarios"][RATE]["aggregate"][arm]["annual_log_wealth"] for r in rows],
                        label=arm, color=COLORS[arm], marker=MARKERS[arm], lw=1.4, ls="--", ms=4)
    chart_labels = (
        ("Independent probe mean", "AdamW updates", "Original reward"), ("Independent probe p90", "AdamW updates", "Original reward"),
        ("Best of N in Training", "Matched first-scoring calls", "Original reward"),
        ("Selection champion", "Matched first-scoring calls", "Net cumulative return (%)"),
        ("Development after the freeze", "AdamW updates", "Annualized net log wealth (%)"),
        ("Online search cost", "Matched first-scoring calls", "CPU seconds / seed"),
    )
    for ax, (title, x, y) in zip(axes.flat, chart_labels, strict=True):
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.grid(alpha=.75)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 1]):
        ticks = study.DOSES if ax is not axes[1, 1] else steps
        ax.set_xscale("symlog", linthresh=8, base=2)
        ax.set(xticks=ticks, xticklabels=[str(k) for k in ticks])
    axes[0, 0].legend(frameon=False, ncol=3)
    axes[1, 1].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("SPY search scaling  |  Equal first-scoring budgets by seed", fontsize=15, fontweight="semibold")
    generated["scaling"] = folder / "search_scaling.png"
    save_plot(fig, generated["scaling"])

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.2), layout="constrained")
    diagnostics = ("fresh_mean_recent", "fresh_entropy_recent", "replay_top10_share_recent", "weight_path_fraction")
    labels = ("Recent fresh mean reward", "Recent normalized policy entropy (%)",
              "Recent replay share of top ten formulas (%)", "Unique successful weight paths (%)")
    for ax, key, label in zip(axes.flat, diagnostics, labels, strict=True):
        scale = 1 if key == "fresh_mean_recent" else 100
        ax.plot(steps, [scale * row["diagnostics"][key] for row in rows], color=COLORS["A"], marker="o", lw=1.8)
        ax.set_xscale("log", base=2)
        ax.set(xticks=steps, xticklabels=[str(k) for k in steps], xlabel="AdamW updates", title=label)
        ax.grid(alpha=.75)
    fig.suptitle("SPY policy and replay diagnostics", fontsize=15, fontweight="semibold")
    generated["diagnostics"] = folder / "policy_diagnostics.png"
    save_plot(fig, generated["diagnostics"])
    return generated


def fmt(value, scale=1, *, digits=2, signed=False):
    return "—" if value is None else f"{value * scale:{'+' if signed else ''}.{digits}f}"


def fmt_ci(bounds, scale=100):
    return f"[{fmt(bounds[0], scale, signed=True)}, {fmt(bounds[1], scale, signed=True)}]"


def metric_rows(facts):
    for arm, row in facts.items():
        yield (NAMES.get(arm, arm), *(fmt(row[k], scale) for k, scale in (
            ("annual_log_wealth", 100), ("total_return", 100), ("cagr", 100), ("sharpe", 1), ("sortino", 1),
            ("max_drawdown", 100), ("market_beta", 1), ("position_exposure", 100), ("turnover", 1),
            ("total_transaction_costs", 100),
        )))


METRIC_HEADERS = ("方法", "年化净 log %", "净累计 %", "CAGR %", "Sharpe", "Sortino", "最大回撤 %", "Beta",
                  "暴露 %", "换手 ×", "费用 %")


def pair_rows(pairs):
    return [[name, fmt(row["mean"], 100, signed=True), fmt_ci(row["ci95_seed"]), fmt_ci(row["ci95_time"]),
             fmt(row["mean_cumulative_difference"], 100, signed=True), row["seed_wins"], row["asset_wins"]]
            for name, row in pairs.items()]


PAIR_HEADERS = ("配对", "年化差 pp", "95% seed", "95% 同步时间块", "累计差 pp", "正向 seeds", "正向资产")


def dashboard(result, figures):
    def table(labels, rows):
        return stats.table(labels, rows).replace("<div class='table'>", '<div class="table" tabindex="0">', 1)

    def figure(name, alt, caption):
        blob = figures[name].read_bytes()
        # PNG stores its intrinsic pixel dimensions in the IHDR chunk.
        width, height = unpack(">II", blob[16:24])
        png = b64encode(blob).decode("ascii")
        return (f'<figure><div class="figure-media" tabindex="0"><img width="{width}" height="{height}" '
                f'src="data:image/png;base64,{png}" alt="{escape(alt, quote=True)}"></div>'
                f'<figcaption>{escape(caption)}</figcaption></figure>')

    def panel_section(name, label, hint):
        data = result[name]
        primary = data["scenarios"][RATE]
        robust = data["robustness_3bp"]["A-D"]
        match = {f"{arm}−暴露匹配": row for arm, row in data["exposure_matched_3bp"].items()}
        exposure = table(("方法", "静态暴露 log %", "权重时序 log %", "费用 log %"),
                         [[NAMES[method], *(fmt(primary["aggregate"][method][field], 100) for field in
                                           ("static_exposure_log", "gross_timing_log", "fee_effect_log"))]
                          for method in study.ARMS])
        prices = table(("方法", "1.5 bp", "3 bp", "6 bp"),
                       [[NAMES[method], *(fmt(data["scenarios"][str(r)]["aggregate"][method]["total_return"], 100)
                                         for r in shared.RATES)] for method in primary["aggregate"]])
        asset_tables = "".join(f'<details><summary>{escape(symbol)} 逐策略风险与收益</summary>'
                               f'{table(METRIC_HEADERS, metric_rows(facts))}</details>'
                               for symbol, facts in primary["per_asset"].items())
        return f"""
<section id="{name}"><h2>{label}</h2><p>{hint}</p>
{table(PAIR_HEADERS, pair_rows(data["paired_by_rate"][RATE]))}
{figure(name, label + "各资产的四组年化净收益、最大回撤、暴露、费用柱图", "每根柱按十个种子等权。费用以初始资金为分母。")}
<h3>三 bp 的经济、风险与暴露</h3>
{table(METRIC_HEADERS, metric_rows(primary["aggregate"]))}
{asset_tables}
<details><summary>A−D 的分资产、风险类别和留一稳健性</summary>
{table(PAIR_HEADERS, pair_rows(robust["by_asset"]))}
{table(PAIR_HEADERS, pair_rows(robust["by_class"]))}
{table(PAIR_HEADERS, pair_rows({f"去除 {key}": row for key, row in robust["leave_asset_out"].items()}))}
{table(PAIR_HEADERS, pair_rows({f"去除 {key}": row for key, row in robust["leave_class_out"].items()}))}
</details>
<details><summary>静态暴露、权重时序、费用与冻结暴露基准</summary>{exposure}
{table(PAIR_HEADERS, pair_rows(match))}</details>
<details><summary>费率敏感性 · 净累计回报 %</summary>{prices}</details>
</section>"""

    doses = result["scaling"]["doses"]
    probe_rows, search_rows, interval_rows, diagnostic_rows, ensemble_rows = [], [], [], [], []
    for step, row in doses.items():
        p = row["probes"]["A"]
        probe_rows.append([step, fmt(p["all_original"]["mean"], digits=3), fmt(p["successful_original"]["median"], digits=3),
                           fmt(p["successful_original"]["p90"], digits=3), fmt(p["entropy_fraction"], 100),
                           fmt(p["structures"], digits=1), fmt(p["weight_paths"], digits=1), p["seeds_meeting_87"]])
        if step == "0":
            continue
        for arm in study.SCALE_ARMS:
            s = row["selection"][arm]
            search_rows.append([step, arm, *(fmt(s["bookkeeping"][k], digits=1) for k in
                                ("calls", "attempts", "fresh", "replay", "legal_attempts")),
                                fmt(s["cpu_seconds"], digits=1), fmt(s["wall_seconds"], digits=1),
                                fmt(s["training_best"], digits=3), fmt(s["best"], 100), fmt(s["p95"], 100)])
        interval_rows.extend(pair_rows({f"{step}　{key}": value for key, value in row["paired_by_rate"][RATE].items()}))
        d = row["diagnostics"]
        diagnostic_rows.append([step, fmt(d["fresh_mean_recent"], digits=3), fmt(d["fresh_p95_recent"], digits=3),
                                fmt(d["fresh_entropy_recent"], 100), fmt(d["preclip_l2"]),
                                fmt(d["clip_rate"], 100), fmt(d["floor_rate"], 100),
                                fmt(d["replay_hhi_recent"], digits=3), fmt(d["replay_top10_share_recent"], 100),
                                fmt(d["distinct_structures"], digits=1), fmt(d["distinct_weight_paths"], digits=1)])
        m = row["scenarios"][RATE]["aggregate"]
        a = row["selection"]["A"]
        ensemble_rows.append([step, fmt(a["best"] - a["median_candidate"], 100), *(fmt(t, 100) for t in (
            m["A"]["total_return"], m["top5"]["total_return"], m["top20"]["total_return"],
            m["A"]["max_drawdown"], m["top5"]["max_drawdown"], m["top20"]["max_drawdown"],
        ))])
    model_key = result["receipts"]["panel"]["execution_commit"][:7]
    repl = result["replication"]["paired_by_rate"][RATE]["A-D"]
    move = result["transfer"]["paired_by_rate"][RATE]["A-D"]
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Alpha Research Lab · Phase 4B-2G</title>
<style>
:root {{ color-scheme:light; --ink:#18303d; --slate:#455f70; --line:#d4dfe5; --wash:#eef4f7; --link:#17577f; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:#f3f7f9; color:var(--ink); font:16px/1.62 system-ui,sans-serif; }}
header, main, footer {{ width:min(100% - 2rem, 70rem); margin-inline:auto; }}
header {{ padding:3.1rem 0 1.85rem; border-bottom:1px solid var(--line); }}
h1,h2,h3 {{ line-height:1.2; text-wrap:balance; }}
h1 {{ font-size:2.55rem; letter-spacing:-.03em; margin:0 0 1rem; }}
h2 {{ margin:0 0 .75rem; font-size:1.85rem; letter-spacing:-.025em; }}
h3 {{ font-size:1.22rem; margin:1.55rem 0 .5rem; }}
p {{ max-width:74ch; margin:.6rem 0; }}
nav {{ display:flex; gap:.55rem 1.4rem; flex-wrap:wrap; margin-top:1.3rem; }}
a {{ color:var(--link); text-underline-offset:.22em; }}
a:hover, summary:hover {{ color:#0c3c5a; }}
:focus-visible {{ outline:2px solid var(--link); outline-offset:3px; }}
::selection {{ background:#cde2ef; }}
section {{ padding:2.5rem 0 2rem; border-bottom:1px solid var(--line); }}
figure {{ margin:1.15rem 0; background:#fff; border:1px solid var(--line); }}
img {{ display:block; width:100%; height:auto; }}
.figure-media {{ overflow:auto; }}
figcaption {{ margin:.4rem .8rem .7rem; color:var(--slate); font-size:.91rem; }}
.table {{ margin:.72rem 0 1rem; overflow:auto; background:#fff; }}
table {{ width:100%; border-collapse:collapse; font-size:.88rem; white-space:nowrap; font-variant-numeric:tabular-nums; }}
th,td {{ border-bottom:1px solid var(--line); padding:.47rem .65rem; text-align:right; }}
th {{ background:#214653; color:white; font-weight:600; }}
th:first-child,td:first-child {{ text-align:left; }}
tbody tr:nth-child(even) {{ background:var(--wash); }}
details {{ border-bottom:1px solid var(--line); margin:.6rem 0; }}
summary {{ padding:.55rem .15rem; cursor:pointer; color:var(--link); font-weight:620; }}
footer {{ color:var(--slate); padding:1.4rem 0 2.3rem; font-size:.89rem; }}
@media (max-width:560px) {{
  header,main,footer {{ width:calc(100% - 1.35rem); }}
  header {{ padding-top:2rem; }}
  h1 {{ font-size:1.95rem; }}
  h2 {{ font-size:1.47rem; }}
  .figure-media img {{ min-width:43rem; }}
}}
</style></head>
<body>
<header><h1>多资产泛化与搜索规模</h1>
<p>Phase 4B-2G · {escape("、".join(result["inventory"]["panel"]))} · SPY 已暴露开发历史</p>
<p>三 bp 的 A−D 年化净 log wealth 差为 {fmt(repl["mean"], 100, signed=True)} pp（独立搜索），
{fmt(move["mean"], 100, signed=True)} pp（零样本迁移）。六个资产的历史暴露未知。</p>
<nav aria-label="报告章节"><a href="#transfer">零样本迁移</a><a href="#replication">逐资产搜索</a>
<a href="#scaling">SPY 剂量与效率</a><a href="#checks">执行与口径</a></nav></header>
<main>
{panel_section("transfer", "零样本公式迁移", "使用 2F 每个 seed 和 arm 的 SPY 冠军，直接应用到六个资产。")}
{panel_section("replication", "逐资产独立搜索", "四臂分别在本资产的 Training 上运行，并以 Selection 净累计收益冻结冠军。")}
{figure("pairs", "两项实验各资产 A−D 差与跨资产同步时间块区间", "橙色虚线为预注册的 +1 pp 年化净 log wealth 门槛。")}
<section id="scaling"><h2>SPY 训练剂量与同预算效率</h2>
<p>剂量 0 仅有独立 probes。其余剂量的 C/D 按 A 每个 seed 实际首次评分数截断。Top-5/20 均在 Selection 冻结。</p>
{figure("scaling", "独立 probe、Training 极值、Selection 冠军、Development 净收益、CPU 时间随剂量和调用预算变化",
        "A 连续训练，C 冻结模型，D 随机搜索。图中剂量与匹配预算均按预注册定义。")}
{table(("剂量", "含罚分 probe 均值", "成功中位", "成功 p90", "熵 %", "独特结构", "独特仓位路径", "≥87 成功 seeds"), probe_rows)}
<details><summary>按剂量和臂查看首次评分、合法公式、CPU/wall 和 Selection 表现</summary>
{table(("剂量", "臂", "调用", "尝试", "Fresh", "Replay", "合法尝试", "CPU s", "Wall s", "Training 最佳",
        "Selection 冠军 %", "Selection p95 %"), search_rows)}</details>
<details><summary>Development 配对区间 · 3 bp</summary>
{table(PAIR_HEADERS, interval_rows)}</details>
<details><summary>单冠军与冻结组合 · 3 bp</summary>
{table(("剂量", "Selection 冠军−中位 pp", "A 累计 %", "Top-5 累计 %", "Top-20 累计 %",
        "A 回撤 %", "Top-5 回撤 %", "Top-20 回撤 %"), ensemble_rows)}</details>
{figure("diagnostics", "Fresh Reward、归一化熵、Replay 集中度与有效权重路径",
        "Recent 指当前 checkpoint 前最多八批，仓位路径唯一率按累计成功首次评分。")}
<details><summary>熵、梯度、Replay 与公式结构</summary>
{table(("剂量", "Fresh 均值", "Fresh p95", "熵 %", "裁剪前 L2", "裁剪 %", "Reward floor %", "Replay HHI",
        "Replay Top-10 %", "独特结构", "权重路径"), diagnostic_rows)}</details>
</section>
<section id="checks"><h2>执行与口径</h2>
<p>执行提交 {model_key}。Training、Selection、Evaluation 在独立进程分阶段读取，末次成熟开盘均为 2023-12-29。</p>
<p>市场回报为 CRSP 原生价格口径。逐资产与 seed 等权汇总，费用包括首末成交。
收益对照的时间块在所有资产和 seeds 同步抽取。SPY 2024 起封存。</p>
</section></main>
<footer>Alpha Research Lab · 2026-11-25 · 私有离线研究结果</footer>
</body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.run)
    args.output.mkdir(mode=0o700)
    write_json(args.output / "summary.json", result)
    figures = plots(result, args.output)
    (args.output / "dashboard.html").write_text(dashboard(result, figures), encoding="utf-8")
    print(f"Report rendered in {args.output}")


if __name__ == "__main__":
    main()
