"""Complete descriptive evidence and paired, synchronized exploratory statistics."""
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from data_pipeline.sources.common import digest, read_json, save_json
from . import runner as r
from .scaling import TOP_K, bound_selection, reference


def describe(values):
    x = np.asarray(values, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Nonempty finite observations required; do not silently drop failures")
    return {"n": len(x), "mean": float(x.mean()), "median": float(np.median(x)),
            "std": float(x.std(ddof=1)) if len(x) > 1 else None,
            "minimum": float(x.min()), "maximum": float(x.max()), "positive": int((x > 0).sum())}


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def paired(left, right, seeds, *, replicates=2000, seed=5505):
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.shape != right.shape or left.shape != (len(seeds),) or len(set(seeds)) != len(seeds):
        raise ValueError("One explicitly paired observation per unique seed required")
    d = left - right
    result = {"seeds": list(seeds), "differences": d.tolist(), **describe(d),
              "left_wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
              "seed_bootstrap_ci95": None, "exact_sign_flip_p_two_sided": None}
    if len(d) < 2:
        return result
    if len(d) > 16:
        raise ValueError("Exact paired sign flips are bounded to 16 seeds")
    rng = np.random.default_rng(seed)
    result["seed_bootstrap_ci95"] = interval(d[rng.integers(len(d), size=(replicates, len(d)))].mean(1))
    null = np.asarray(list(itertools.product((-1., 1.), repeat=len(d)))) @ d / len(d)
    result["exact_sign_flip_p_two_sided"] = float((np.abs(null) >= abs(d.mean()) - 1e-12).mean())
    return result


def synchronized_blocks(left, right, *, block_lengths, replicates, seed, reward):
    """Resample the same calendar blocks for both methods, all seeds and assets.

    Missing observations stay missing. An originally unscorable asset keeps its
    fixed -5 penalty. Costs are the realized net-position costs, already charged
    in chronological order; bootstrap block seams do not create fictional trades.
    """
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.shape != right.shape or left.ndim != 3 or not left.shape[-1]:
        raise ValueError("Expected matched Seed × Asset × Calendar arrays")
    if np.isinf(left).any() or np.isinf(right).any():
        raise ValueError("Infinite return series")
    seeds, assets, days = left.shape
    data = np.stack((left, right)).reshape(-1, days)
    valid = np.isfinite(data)
    scorable = valid.sum(1) >= reward["min_observations"]
    safe = np.where(valid, data, 0.)
    moments = np.concatenate((valid.astype(float), safe, safe * safe), axis=0).T
    result = {}
    for length in block_lengths:
        if length > days:
            result[str(length)] = {"status": "unavailable_block_longer_than_calendar"}
            continue
        rng = np.random.default_rng(seed)
        time_only, joint = [], []
        # ponytail: bounded matrix batches reuse NumPy; no bootstrap framework.
        for offset in range(0, replicates, 64):
            n = min(64, replicates - offset)
            starts = rng.integers(days, size=(n, (days + length - 1) // length))
            indices = ((starts[..., None] + np.arange(length)) % days).reshape(n, -1)[:, :days]
            weights = np.zeros((n, days))
            np.add.at(weights, (np.arange(n)[:, None], indices), 1.)
            counts, sums, squares = np.split(weights @ moments, 3, axis=1)
            mean = sums / np.maximum(counts, 1)
            vol = np.sqrt(np.maximum(0., squares / np.maximum(counts, 1) - mean * mean))
            scores = np.clip(np.sqrt(252) * mean / np.maximum(vol, 1e-6), -5, 5)
            scores[:, ~scorable] = -5.
            scores[counts < 2] = -5.
            scores = scores.reshape(n, 2, seeds, assets)
            scores = scores.mean(-1) - reward["stability_penalty"] * scores.std(-1)
            delta = scores[:, 0] - scores[:, 1]
            time_only.extend(delta.mean(1).tolist())
            paired_seeds = rng.integers(seeds, size=(n, seeds))
            joint.extend(np.take_along_axis(delta, paired_seeds, axis=1).mean(1).tolist())
        result[str(length)] = {"status": "ok", "replicates": replicates, "calendar_dates": days,
                              "time_only_ci95": interval(time_only), "seed_and_time_ci95": interval(joint)}
    return result


def holm(contrasts):
    rows = [(i, x["paired"]["exact_sign_flip_p_two_sided"]) for i, x in enumerate(contrasts)
            if x.get("paired", {}).get("exact_sign_flip_p_two_sided") is not None]
    previous = 0.
    for rank, (i, p) in enumerate(sorted(rows, key=lambda x: x[1])):
        previous = max(previous, min(1., p * (len(rows) - rank)))
        contrasts[i]["paired"]["holm_p_two_sided"] = previous


def summarize_legacy(protocols, output):
    if len(protocols) != 3:
        raise ValueError("Pilot, U32 and U128 required")
    root = r.output_dir(output)
    sources, rows, groups = {}, [], defaultdict(list)
    for study, path in zip(("pilot", "u32", "u128"), protocols, strict=True):
        sources[study], p, _ = reference(path)
        for arm in p["config"]["arms"]:
            for seed in p["config"]["seeds"]:
                folder = Path(path).expanduser().resolve().parent / f"{arm}-seed{seed}"
                training, selection, development = (read_json(folder / f"{name}.json")
                                                    for name in ("summary", "selection", "development"))
                logs = [json.loads(x) for x in (folder / "progress.jsonl").read_text().splitlines()]
                counters = training["counters"]
                tail = logs[-min(8, len(logs)):]
                before = logs[-len(tail)-1]["counters"] if len(logs) > len(tail) else {"fresh_generated": 0, "unique_formulas": 0}
                row = {"study": study, "arm": arm, "seed": seed, "updates": p["config"]["updates"],
                    "training_assets": len(p["training_assets"]), "holdout_assets": len(p["holdout_assets"]),
                    "status": training["status"], "training_best": logs[-1]["best_reward"],
                    "selection": selection["selected"]["reward"], "formula": selection["selected"]["formula"],
                    "common": development["common"]["score"]["reward"],
                    "holdout": development["asset_holdout"]["score"]["reward"],
                    "counters": counters, "wall_seconds": training["wall_seconds"], "cpu_seconds": training["cpu_seconds"],
                    "peak_rss_bytes": training["peak_rss_bytes"], "lost_work_upper_bound": training["lost_work_upper_bound"],
                    "first_mixed_entropy": logs[0]["mean_entropy"], "last_mixed_entropy": logs[-1]["mean_entropy"],
                    "minimum_mixed_entropy": min(x["mean_entropy"] for x in logs),
                    "last8_mean_mixed_entropy": float(np.mean([x["mean_entropy"] for x in tail])),
                    "fresh_duplicate_rate": 1 - counters["unique_formulas"] / counters["fresh_generated"],
                    "last8_fresh_duplicate_rate": 1 - (counters["unique_formulas"] - before["unique_formulas"]) /
                                                         (counters["fresh_generated"] - before["fresh_generated"]),
                    "slot_duplicate_rate_including_replay": 1 - counters["unique_formulas"] / counters["formula_attempts"],
                    "evaluation": {k: development[k] for k in ("common", "asset_holdout")},
                    "holdout_correlation": development["holdout_correlation"]}
                for cohort, short in (("common", "common"), ("asset_holdout", "holdout")):
                    for name, value in development[cohort]["baselines"].items():
                        row[f"{short}_minus_{name}"] = row[short] - value["reward"]
                rows.append(row)
                groups[study, arm].append(row)
    metrics = ["training_best", "selection", "common", "holdout", "common_minus_fixed_long", "holdout_minus_fixed_long",
               "first_mixed_entropy", "last_mixed_entropy", "minimum_mixed_entropy", "fresh_duplicate_rate",
               "last8_fresh_duplicate_rate", "wall_seconds", "cpu_seconds"]
    aggregates = [{"study": study, "arm": arm, **{m: describe([x[m] for x in values]) for m in metrics},
                   "scorer_calls": describe([x["counters"]["scorer_calls"] for x in values])}
                  for (study, arm), values in groups.items()]
    contrasts = []
    for study in ("pilot", "u32", "u128"):
        a = {x["seed"]: x for x in groups[study, "A"]}
        for arm in "CDS":
            b = {x["seed"]: x for x in groups[study, arm]}
            if set(a) != set(b):
                raise ValueError("Missing paired legacy seed")
            seeds = sorted(a)
            for metric in ("selection", "common", "holdout"):
                contrasts.append({"comparison": f"{study}: A-{arm}", "metric": metric,
                                  "paired": paired([a[s][metric] for s in seeds], [b[s][metric] for s in seeds], seeds)})
    for arm in "ACDS":
        a, b = ({x["seed"]: x for x in groups[study, arm]} for study in ("u128", "u32"))
        if set(a) != set(b):
            raise ValueError("Missing dose pair")
        for metric in ("selection", "common", "holdout"):
            seeds = sorted(a)
            contrasts.append({"comparison": f"{arm}: U128-U32", "metric": metric,
                              "paired": paired([a[s][metric] for s in seeds], [b[s][metric] for s in seeds], seeds)})
    holm(contrasts)
    result = {"source_hash": r.source_hash(), "sources": sources, "aggregate": aggregates,
              "per_seed": rows, "contrasts": contrasts, "exploratory_only": True,
              "limitations": ["Pilot has two seeds and different assets/dose; not an asset-scaling causal test",
                "Legacy mean_entropy mixes fresh and replay for A/S; no archived independent sampling diagnostic",
                "No legacy daily series stored; seed statistics only here, synchronized blocks require frozen formula re-evaluation",
                "Adjusted-open cost proxy, not executable returns; all historical intervals previously exposed",
                "All arms, seeds, negative results, baselines and insufficient/invalid assets are retained"]}
    save_json(root / "legacy-summary.json", result)
    lines = ["# Pilot / U32 / U128 完整研究汇总", "", "所有结果均为探索性 adjusted-open Reward 代理；不是可交易收益或独立 OOS。", "",
             "| 实验 | 臂 | Seeds | Selection均值 | Development共同池 | 留出 | 实际scorer calls均值 | fresh重复率 | 末轮混合熵 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for x in aggregates:
        lines.append(f"| {x['study']} | {x['arm']} | {x['common']['n']} | {x['selection']['mean']:.4f} | {x['common']['mean']:.4f} | {x['holdout']['mean']:.4f} | {x['scorer_calls']['mean']:.1f} | {x['fresh_duplicate_rate']['mean']:.2%} | {x['last_mixed_entropy']['mean']:.4f} |")
    lines += ["", "完整逐种子记录、全部基准差值、资产级诊断、来源 SHA-256、配对区间与 Holm 校正在 legacy-summary.json；CSV 包含每个种子的全部标量。", "",
              "混合熵含 Replay，不能当作独立生成熵。fresh 重复率由 unique/fresh 计算，另列包含 Replay 的 slots 重复率。旧结果没有每日序列，不能凭聚合 Sharpe 补造时间块置信区间。"]
    (root / "legacy-summary.md").write_text("\n".join(lines) + "\n")
    scalar = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in rows]
    with (root / "legacy-per-seed.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scalar[0]))
        writer.writeheader()
        writer.writerows(scalar)
    return result


def series_pair(p, root, left, right, cohort):
    """left/right = origin, view, arm, top-k; retain explicit asset/date alignment."""
    records, dates = [], set()
    symbols = p["robustness"]["cohorts"][cohort]
    for origin, view, arm, top in (left, right):
        samples = []
        for seed in p["config"]["seeds"]:
            prefix = f"{origin}_{view}_{top}"
            with np.load(Path(root) / f"{arm}-seed{seed}/development-series.npz", allow_pickle=False) as data:
                day = data[prefix + "_dates"]
                roster = data[prefix + "_symbols"].tolist()
                values = data[prefix][[roster.index(s) for s in symbols]]
            if (day >= "2024-01-01").any() or (day < "2021-01-01").any() or len(set(day)) != len(day):
                raise ValueError("Invalid Development series dates")
            samples.append((day, values))
            dates.update(day)
        records.append(samples)
    calendar = sorted(dates)
    arrays = []
    for samples in records:
        values = np.full((len(samples), len(symbols), len(calendar)), np.nan)
        for i, (day, sample) in enumerate(samples):
            values[i][:, np.searchsorted(calendar, day)] = sample
        arrays.append(values)
    return arrays


def scaling_report(p, root):
    if "robustness" not in p:
        raise ValueError("Phase 5A-5 protocol required")
    root, spec = Path(root), p["robustness"]
    rows, diagnostics, evidence = [], [], {}
    for arm in p["config"]["arms"]:
        for seed in p["config"]["seeds"]:
            folder = root / f"{arm}-seed{seed}"
            selection = bound_selection(p, folder)
            development, diagnostic = (read_json(folder / f) for f in ("development.json", "sampling-diagnostic.json"))
            if any(x["protocol_id"] != p["protocol_id"] or x["selection_id"] != selection["selection_id"] for x in (development, diagnostic)):
                raise ValueError("Report evidence protocol/Selection mismatch")
            if digest(folder / "development-series.npz") != development["series_sha256"]:
                raise ValueError("Series changed")
            evidence[f"{arm}-seed{seed}"] = {"selection_id": selection["selection_id"],
                "development_sha256": digest(folder / "development.json"), "series_sha256": development["series_sha256"],
                "diagnostic_sha256": digest(folder / "sampling-diagnostic.json"), "budget_match": selection["budget_match"],
                "training": read_json(folder / "summary.json")}
            diagnostics.append({"arm": arm, "seed": seed, "snapshots": {name: {k: v for k, v in values.items() if k != "draws_and_scores"}
                                for name, values in diagnostic["snapshots"].items()}})
            for origin, variants in (("new", development["variants"]), ("legacy", development["reference_variants"])):
                for view, outcomes in variants.items():
                    for top, value in outcomes.items():
                        if value["status"] != "ok":
                            rows.append({"origin": origin, "view": view, "arm": arm, "seed": seed, "top": top, **value})
                            continue
                        for cohort, score in value["cohorts"].items():
                            rows.append({"origin": origin, "view": view, "arm": arm, "seed": seed, "top": top,
                                "cohort": cohort, "reward": score["reward"], "baselines": score["baselines"],
                                "scorable_assets": sum(x["status"] == "ok" for x in score["assets"]),
                                "asset_count": len(score["assets"]), "status": "ok"})
    index = {(x["origin"], x["view"], x["arm"], x["top"], x.get("cohort"), x["seed"]): x for x in rows}
    contrasts = []
    for top in (f"top{k}" for k in TOP_K):
        pairs = [(("new", "matched_common", "A", top), ("new", "matched_common", a, top)) for a in "CDS"]
        pairs += [(("new", "matched_common", a, top), ("legacy", "matched", a, top)) for a in "ACDS"]
        for cohort in ("legacy100_common", "legacy100_holdout"):
            for left, right in pairs:
                contrast = {"left": list(left), "right": list(right), "cohort": cohort}
                seeds = p["config"]["seeds"]
                if any((*method, cohort, seed) not in index for method in (left, right) for seed in seeds):
                    contrast["status"] = "unavailable_insufficient_candidates; no seed dropping"
                else:
                    values = [[index[*method, cohort, s]["reward"] for s in seeds] for method in (left, right)]
                    contrast.update(status="ok", paired=paired(*values, seeds, replicates=spec["bootstrap_replicates"], seed=spec["bootstrap_seed"]))
                    contrast["synchronized_blocks"] = synchronized_blocks(*series_pair(p, root, left, right, cohort),
                        block_lengths=spec["block_lengths"], replicates=spec["bootstrap_replicates"], seed=spec["bootstrap_seed"], reward=p["config"]["reward"])
                contrasts.append(contrast)
    holm(contrasts)
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            groups[row["origin"], row["view"], row["arm"], row["top"], row["cohort"]].append(row["reward"])
    aggregates = [{**dict(zip(("origin", "view", "arm", "top", "cohort"), keys)), **describe(values),
                   "expected_seeds": len(p["config"]["seeds"]), "complete": len(values) == len(p["config"]["seeds"])}
                  for keys, values in groups.items()]
    result = {"protocol_id": p["protocol_id"], "exploratory_only": True, "per_seed": rows, "aggregate": aggregates,
              "diagnostics": diagnostics, "contrasts": contrasts, "evidence": evidence,
              "statistics": spec["statistics"], "seed_p_family": "All 42 prespecified top1/5/20, common/holdout contrasts; Holm adjusted",
              "limitations": ["Independent sampling probes are diagnostic, never selectable", "No iid-asset confidence intervals",
                "Same-asset comparisons control evaluation composition; shared Selection controls its composition too",
                "Scorer calls match committed unique evaluations; data cells, optimizer work and crash redo bounds remain unequal",
                "All views, unavailable combinations, baselines and seeds retained; no winner chosen on Development"]}
    save_json(root / "robustness-report.json", result)
    lines = ["# Phase 5A-5 — Asset Scaling & Robustness", "", "探索性结果。全部预注册视图、组合和负面结果列于下表；完整配对统计见 JSON。", "",
             "| 来源 | Selection视图 | 臂 | 组合 | 评价资产 | n | 均值 | 标准差 | 最小 | 最大 |", "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for x in aggregates:
        sd = f"{x['std']:.4f}" if x["std"] is not None else "NA"
        lines.append(f"| {x['origin']} | {x['view']} | {x['arm']} | {x['top']} | {x['cohort']} | {x['n']} | {x['mean']:.4f} | {sd} | {x['minimum']:.4f} | {x['maximum']:.4f} |")
    lines += ["", "Top-K 候选不足、基准及独立采样明细均保留于 robustness-report.json。置信区间不将资产视为独立样本；同一时间块索引同步用于所有种子、资产及对照。"]
    (root / "robustness-report.md").write_text("\n".join(lines) + "\n")
    return result
