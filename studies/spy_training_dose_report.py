"""Summarize a completed dose study from saved artifacts, without market-data access."""
import argparse
import base64
from collections import Counter
from html import escape
import io
import os
from pathlib import Path
from statistics import mean

import numpy as np

from model_core.config import ModelConfig
from research import read_json, sha256, write_json
from studies.spy_training_dose import BOOTSTRAP_SEED, PROBE_CALLS, PROTOCOL, RANDOM, RESAMPLES, SEEDS, STEPS, entropy_ratio


def probe_metrics(arm, operators_start):
    rows = arm["rows"]
    formula = [tuple(r["formula"]) for r in rows]
    valid = [row for row in rows if row["status"] == "ok"]
    rewards = np.array([row["training_reward"] for row in rows])
    if len(rows) != PROBE_CALLS or not np.isfinite(rewards).all():
        raise ValueError("Missing probe calls or nonfinite reward")
    median, q75, q90, q95 = np.quantile(rewards, [0.5, 0.75, 0.9, 0.95])
    points = [e for row in rows for e in row["entropy_by_token"]]
    return {
        "mean_reward": float(rewards.mean()), "median_reward": float(median), "q75": float(q75),
        "q90": float(q90), "q95": float(q95), "score_success_rate": len(valid) / len(rows),
        "syntax_valid_rate": 1.0, "statuses": dict(Counter(row["status"] for row in rows)),
        "unique_formulas": len(set(formula)),
        "structures": len({tuple(t if t >= operators_start else -1 for t in f) for f in formula}),
        "weight_paths": len({r["weight_sha256"] for r in valid}),
        "long_cash_paths": len({r["long_sha256"] for r in valid}),
        "raw_entropy": mean(e["raw_entropy"] for e in points), "entropy_fraction": entropy_ratio(points),
        "mean_abs_weight_change": mean(r["mean_abs_weight_change"] for r in valid) if valid else None,
        "mean_cost_proxy": mean(r["mean_cost_proxy"] for r in valid) if valid else None,
        "parameter_delta": arm.get("parameter_delta"), "time": arm["time"],
    }


def summarize(folder):
    receipt, manifest, cohort = [read_json(folder / f"{name}.json") for name in ("receipt", "manifest", "cohort")]
    if (receipt["status"] != "completed" or manifest["protocol"] != PROTOCOL
            or sha256(folder / "manifest.json") != receipt["manifest_sha256"]
            or sha256(folder / "cohort.json") != receipt["cohort_sha256"]
            or manifest["seeds"] != list(SEEDS) or manifest["steps"] != list(STEPS)
            or set(cohort["seeds"]) != {str(seed) for seed in SEEDS}):
        raise ValueError("Incomplete or mismatched study")
    operators_start = manifest["grammar"].index("ADD")
    per_seed, steps, checkpoints, delta = {}, {}, {}, {}
    for seed in SEEDS:
        path = folder / f"seed_{seed}"
        for name, digest in cohort["seeds"][str(seed)].items():
            if sha256(path / name) != digest:
                raise ValueError(f"Seed {seed} artifact hash mismatch for {name}")
        train, probes = [read_json(path / f"{name}.json") for name in ("training", "probes")]
        for item in train["checkpoints"]:
            digest = item["sha256"]
            if sha256(path / item["file"]) != digest or probes[str(item["step"])]["checkpoint_sha256"] != digest:
                raise ValueError(f"Seed {seed} checkpoint hash mismatch at step {item['step']}")
        per_seed[seed] = {dose: probe_metrics(probes[str(dose)], operators_start) for dose in (*STEPS, RANDOM)}
        steps[seed] = train["steps"]
        checkpoints[seed] = {item["step"]: item for item in train["checkpoints"]}
    boot = np.random.default_rng(BOOTSTRAP_SEED).integers(len(SEEDS), size=(RESAMPLES, len(SEEDS)))
    aggregate = {}
    for dose in (*STEPS, RANDOM):
        records = [per_seed[seed][dose] for seed in SEEDS]
        numeric = [key for key, value in records[0].items()
                   if isinstance(value, (int, float)) or key in ("mean_abs_weight_change", "mean_cost_proxy")]
        aggregate[dose] = {
            k: mean(v[k] for v in records if v[k] is not None) if any(v[k] is not None for v in records) else None
            for k in numeric
        }
        aggregate[dose]["time"] = {k: mean(r["time"][k] for r in records) for k in records[0]["time"]}
        if dose != RANDOM:
            aggregate[dose]["parameter_delta"] = mean(r["parameter_delta"]["relative_l2"] for r in records)
        paired = np.array([per_seed[seed][dose]["mean_reward"] - per_seed[seed][0]["mean_reward"] for seed in SEEDS])
        delta[dose] = {
            "mean": float(paired.mean()), "sd": float(paired.std(ddof=1)), "per_seed": paired.tolist(),
            "ci": np.quantile(paired[boot].mean(axis=1), [0.025, 0.975]).tolist(), "positive": int((paired > 0).sum()),
        }
    update_fields = ("mean_reward", "fresh_mean_reward", "replay_mean_reward", "policy_loss", "reward_baseline",
                     "mean_entropy", "fresh_entropy_fraction", "replay_entropy_fraction",
                     "gradient_norm_preclip", "gradient_norm_postclip", "entropy_floor_loss")
    updates = [{k: mean(steps[seed][i][k] for seed in SEEDS) for k in update_fields} for i in range(STEPS[-1])]
    timed = {dose: {
        **{k: mean(checkpoints[s][dose][k] for s in SEEDS) for k in ("attempts", "fresh_score_calls", "replay_hits")},
        **{k: mean(checkpoints[s][dose]["time"][k] for s in SEEDS) for k in ("wall_seconds", "process_cpu_seconds")},
    } for dose in STEPS}
    collapse = [seed for seed in SEEDS if per_seed[seed][32]["entropy_fraction"] <= 0.5
                or per_seed[seed][32]["unique_formulas"] <= PROBE_CALLS / 2]
    low, high = delta[32]["ci"]
    classification = ("Deterioration or sampling collapse" if high < 0 or len(collapse) >= 5
                      else "Evidence of improved Training proposal quality" if low > 0 else "No clear change")
    raw_below_threshold = [seed for seed in SEEDS if any(
        max(row["mean_entropy"] for row in steps[seed][i:i + ModelConfig.ENTROPY_COLLAPSE_STEPS])
        < ModelConfig.ENTROPY_COLLAPSE_THRESH
        for i in range(len(steps[seed]) - ModelConfig.ENTROPY_COLLAPSE_STEPS + 1))]
    return {
        "protocol": PROTOCOL, "seeds": list(SEEDS), "milestones": list(STEPS),
        "classification": classification, "collapse_flags": collapse, "sustained_raw_entropy_flags": raw_below_threshold,
        "aggregate": aggregate, "delta_to_initial": delta, "mean_updates": updates, "mean_training_budget": timed,
        "per_seed": per_seed, "checkpoints": checkpoints, "total_study_time": cohort["study_time"],
    }


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    aggregate = summary["aggregate"]
    update = summary["mean_updates"]
    budget = summary["mean_training_budget"]
    x = np.arange(1, STEPS[-1] + 1)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    fig.patch.set_facecolor("#f8fafc")
    for panel in axes.flat:
        panel.grid(alpha=.2)
        panel.set_xlabel("AdamW updates")
    ax = axes[0, 0]
    ax.plot(STEPS, [aggregate[s]["mean_reward"] for s in STEPS], "o-", color="#1a5376", label="AlphaGPT mean")
    ax.plot(STEPS, [aggregate[s]["q90"] for s in STEPS], "o-", color="#669fb7", label="AlphaGPT p90")
    ax.axhline(aggregate[RANDOM]["mean_reward"], color="#99623a", ls="--", label="Random mean")
    ax.set_title("Training-scored independent probes")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for key, label in (("fresh_mean_reward", "Fresh"), ("replay_mean_reward", "Replay"), ("mean_reward", "Logged mix")):
        ax.plot(x, [u[key] for u in update], label=label)
    ax.set_title("Online Training Reward")
    ax.legend(fontsize=8)
    ax = axes[0, 2]
    ax.plot(STEPS, [100 * aggregate[s]["entropy_fraction"] for s in STEPS], "o-", label="Probe")
    ax.plot(x, [100 * u["fresh_entropy_fraction"] for u in update], label="Online fresh")
    ax.set_title("Entropy as % of legal maximum")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for key, label in (("unique_formulas", "Token sequences"), ("structures", "Shapes"),
                       ("weight_paths", "Weight paths"), ("long_cash_paths", "Long/cash paths")):
        ax.plot(STEPS, [aggregate[s][key] for s in STEPS], "o-", label=label)
    ax.set_title("Distinct paths or formulas per 96 draws")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    ax.plot(STEPS, [budget[s]["wall_seconds"] for s in STEPS], "o-", label="Wall")
    ax.plot(STEPS, [budget[s]["process_cpu_seconds"] for s in STEPS], "o-", label="Process CPU")
    ax.set_title("Cumulative Training seconds per seed")
    ax.legend(fontsize=8)
    ax = axes[1, 2]
    ax.plot(x, [u["gradient_norm_preclip"] for u in update], label="Pre-clip")
    ax.plot(x, [u["gradient_norm_postclip"] for u in update], label="Measured post-clip")
    ax.set_yscale("log")
    ax.set_title("Gradient L2 norm")
    ax.legend(fontsize=8)
    with io.BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=155)
        plt.close(fig)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def table(header, rows):
    heads = "".join(f"<th scope='col'>{escape(str(col))}</th>" for col in header)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<div class='table'><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div>"


def fmt(value, digits=3):
    return f"{value:.{digits}f}" if value is not None else "—"


def render(summary):
    aggregate, paired, budget = (summary[k] for k in ("aggregate", "delta_to_initial", "mean_training_budget"))
    primary = paired[32]
    plot_data = plot(summary)
    reward_rows, diversity_rows, compute_rows = [], [], []
    for dose in (*STEPS, RANDOM):
        a, d = aggregate[dose], paired[dose]
        label = "Random" if dose == RANDOM else dose
        reward_rows.append([label, *[fmt(a[k]) for k in ("mean_reward", "median_reward", "q75", "q90", "q95")],
                            fmt(d["mean"]), *map(fmt, d["ci"])])
        diversity_rows.append([label, fmt(100 * a["score_success_rate"], 2),
                               *[fmt(a[k], 2) for k in ("unique_formulas", "structures", "weight_paths", "long_cash_paths")],
                               fmt(100 * a["entropy_fraction"], 2),
                               fmt(1e4 * a["mean_cost_proxy"] if a["mean_cost_proxy"] is not None else None)])
        b = budget.get(dose, {})
        compute_rows.append([label, *[fmt(b.get(k), 2) for k in ("fresh_score_calls", "replay_hits", "attempts",
                                                                 "wall_seconds", "process_cpu_seconds")],
                             *[fmt(a["time"][k], 3) for k in ("wall_seconds", "process_cpu_seconds")],
                             fmt(100 * a["parameter_delta"], 2) if "parameter_delta" in a else "—"])
    cohort_rows = [[seed, *[fmt(summary["per_seed"][seed][dose]["mean_reward"]) for dose in STEPS],
                    fmt(summary["per_seed"][seed][RANDOM]["mean_reward"]), fmt(primary["per_seed"][i])]
                   for i, seed in enumerate(SEEDS)]
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 4B-2E · AlphaGPT Training dose</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;max-width:1150px;margin:3rem auto;padding:0 1rem;color:#142732;background:#f8fafc}}
h1,h2{{line-height:1.2}}h2{{margin-top:2rem}}p{{max-width:74ch}}img{{width:100%;height:auto}}
.table{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;background:#fff;font-variant-numeric:tabular-nums}}
th,td{{padding:.55rem .65rem;border:1px solid #d9e2e8;text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}th{{color:#fff;background:#20485c}}tbody tr:nth-child(even){{background:#edf4f7}}
</style>
<main>
<h1>AlphaGPT Training dose</h1>
<p><strong>{escape(summary['classification'])}.</strong> Step 32 minus step 0 mean fresh Training Reward
was {primary['mean']:+.4f} across ten paired seeds, with a 95% paired seed interval of
{primary['ci'][0]:+.4f} to {primary['ci'][1]:+.4f}. All probes scored the frozen Training period.</p>
<img src="data:image/png;base64,{plot_data}" alt="Six charts of probe reward, online fresh and replay reward, normalized entropy, diversity, compute and gradient clipping">
<h2>Fresh probe Reward</h2>
<p>Each row averages seed-level statistics over ten seeds. Each seed supplies 96 independently sampled and scored proposals.
Intervals resample seeds and describe uncertainty relative to step 0. Milestone and Random contrasts are descriptive.</p>
{table(("Dose", "Mean", "Median", "p75", "p90", "p95", "Δ vs 0", "95% lower", "95% upper"), reward_rows)}
<h2>Diversity and costs</h2>
<p>All generated formulas passed the syntax check. Score success requires a usable nonconstant factor.
Shapes replace feature tokens with a placeholder. Weight and long/cash paths use successful Training scores.
Proxy fee is 3 bp times the mean absolute weight change per signal.</p>
{table(("Dose", "Score success %", "Unique formulas", "Shapes", "Weight paths", "Long/cash paths",
        "Legal entropy %", "Fee proxy bp/signal"), diversity_rows)}
<h2>Compute and checkpoint budgets</h2>
<p>Rows show mean cumulative online Training counts and time per seed. Diagnostic time is charged separately.
Every checkpoint probe and the Random control used 96 scorer calls.</p>
{table(("Dose", "Train calls", "Replay hits", "Attempts", "Train wall s", "Train CPU s", "Probe wall s",
        "Probe CPU s", "Relative parameter L2 %"), compute_rows)}
<h2>Paired seed results</h2>
{table(("Seed", *STEPS, "Random", "32 − 0"), cohort_rows)}
<p>Full seed-level budgets and checkpoint hashes are in the adjacent summary and Training files.</p>
</main>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    folder = parser.parse_args().run
    os.umask(0o077)
    result = summarize(folder)
    html = render(result)
    write_json(folder / "summary.json", result)
    with (folder / "report.html").open("x", encoding="utf-8") as stream:
        stream.write(html)
    print(folder / "report.html")


if __name__ == "__main__":
    main()
