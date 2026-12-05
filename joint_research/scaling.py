"""Phase 5A-5 controls. Diagnostics never feed the unchanged training policy."""
from collections import Counter
from pathlib import Path
import math
import random
import time

import numpy as np
import pandas as pd
import torch

from data_pipeline.sources.common import digest, fingerprint, read_json, save_json
from data_pipeline.sources.datasets import checked_manifest, verify_id
from . import runner as r
from .scoring import JointScorer, aggregate

ANALYSIS = {"probe_samples": 256, "probe_seed_offset": 50000, "bootstrap_replicates": 2000,
            "bootstrap_seed": 5505, "block_lengths": [20, 60]}
TOP_K = (1, 5, 20)
FINISHED = {"completed", "budget_exhausted_before_next_full_batch"}


def reference(path):
    """Read legacy evidence without requiring or changing its frozen checkout."""
    path = Path(path).expanduser().resolve()
    p = read_json(path)
    verify_id(p, "protocol_id")
    _, manifest = checked_manifest(p["manifest"])
    if digest(p["manifest"]) != p["manifest_sha256"] or p["stage_ends"] != r.STAGE_END:
        raise ValueError("Reference data or temporal boundaries changed")
    files = {"protocol.json": digest(path)}
    for arm in p["config"]["arms"]:
        for seed in p["config"]["seeds"]:
            folder = path.parent / f"{arm}-seed{seed}"
            for name in ("checkpoint.pt", "summary.json", "selection.json", "development.json", "progress.jsonl"):
                files[str((folder / name).relative_to(path.parent))] = digest(folder / name)
            summary, selection, development = (read_json(folder / f"{name}.json")
                                                for name in ("summary", "selection", "development"))
            verify_id(selection, "selection_id")
            if (summary["status"] not in FINISHED or summary["arm"] != arm or summary["seed"] != seed
                    or any(x["protocol_id"] != p["protocol_id"] for x in (summary, selection, development))
                    or selection["training_checkpoint_sha256"] != files[f"{arm}-seed{seed}/checkpoint.pt"]
                    or development["selection_id"] != selection["selection_id"]):
                raise ValueError("Incomplete or inconsistent reference evidence")
    return {"path": str(path), "protocol_id": p["protocol_id"], "files": files}, p, manifest


def extend_protocol(p, manifest, references, *, analysis=None):
    if len(references) != 3:
        raise ValueError("Supply Pilot, U32 and U128 reference protocols, in that order")
    settings = {**ANALYSIS, **(analysis or {})}
    if set(settings) != set(ANALYSIS) or any(type(settings[k]) is not int or settings[k] < 1
            for k in ("probe_samples", "probe_seed_offset", "bootstrap_replicates", "bootstrap_seed")):
        raise ValueError("Invalid diagnostic configuration")
    if not settings["block_lengths"] or any(type(x) is not int or x < 1 for x in settings["block_lengths"]):
        raise ValueError("Positive synchronized block lengths required")
    refs, protocols, manifests = {}, {}, {}
    for name, path in zip(("pilot", "u32", "u128"), references, strict=True):
        refs[name], protocols[name], manifests[name] = reference(path)
    old = protocols["u32"]
    if any(old[k] != protocols["u128"][k] for k in ("training_assets", "selection_assets", "holdout_assets")):
        raise ValueError("Legacy U32/U128 must share the same split")
    invariant = ("batch_size", "formula_length", "model", "reward", "seeds", "arms", "single_asset",
                 "learning_rate", "replay_fraction", "shortlist", "device", "asset_batch_size", "threads")
    for legacy in (old, protocols["u128"]):
        if any(p["config"][k] != legacy["config"][k] for k in invariant):
            raise ValueError("Scaling must preserve model, reward, seeds and training semantics")
    for legacy in protocols.values():
        if any(p[k] != legacy[k] for k in ("feature_version", "vocab_version", "allowed_tokens", "rl", "stage_ends", "libraries")):
            raise ValueError("Reference feature/RL/temporal semantics differ")
    doses = [name for name in ("u32", "u128") if p["config"]["updates"] == protocols[name]["config"]["updates"]]
    if len(doses) != 1 or set(p["config"]["arms"]) != set("ACDS"):
        raise ValueError("Use one of the two reference doses and all four controls")
    roster = set(p["roster"])
    if not set(old["roster"]) < roster or not set(protocols["pilot"]["roster"]) <= set(old["roster"]):
        raise ValueError("Scaling requires a strict extension of the old universe")
    # Shared assets must be the exact same derived observations, not a refreshed feed.
    def partitions(m, symbols):
        return sorted((v["symbol"], v["layer"], v["start"], v["end"], v["sha256"])
                      for v in m["partitions"] if v["symbol"] in symbols)
    for name, legacy in protocols.items():
        if partitions(manifest, legacy["roster"]) != partitions(manifests[name], legacy["roster"]):
            raise ValueError("Shared reference asset data differ")
    new = roster - set(old["roster"])
    n_hold = max(1, int(len(roster) * p["config"]["holdout_fraction"])) - len(old["holdout_assets"])
    if not 0 <= n_hold < len(new):
        raise ValueError("Cannot preserve reference roles with this holdout fraction")
    ranked = sorted(new, key=lambda s: fingerprint([p["config"]["split_seed"], s]))
    p["holdout_assets"] = sorted(old["holdout_assets"] + ranked[:n_hold])
    p["training_assets"] = p["selection_assets"] = sorted(roster - set(p["holdout_assets"]))
    p["schema"] = "phase5a5_asset_scaling_v1"
    p["robustness"] = {**settings, "references": refs, "reference_dose": doses[0], "top_k": list(TOP_K),
        "cohorts": {"common": p["training_assets"], "asset_holdout": p["holdout_assets"],
                    "legacy100_common": old["selection_assets"], "legacy100_holdout": old["holdout_assets"],
                    "pilot_common": protocols["pilot"]["selection_assets"],
                    "pilot_holdout": protocols["pilot"]["holdout_assets"]},
        "pilot_holdout_now_training": sorted(set(protocols["pilot"]["holdout_assets"]) & set(p["training_assets"])),
        "split_rule": "Preserve old 100 roles; SHA256([split_seed,symbol]) splits new assets only",
        "budget_matching": "Per seed minimum committed actual scorer calls across A/C/D/S in this run and same-dose legacy; first-evaluation prefixes, never reward-ranked truncation. Lost work reported separately; not equal asset/time or optimizer compute.",
        "selection_views": ["full", "matched_native", "matched_common"],
        "primary_comparison": "matched_common on legacy100_common and legacy100_holdout; also report full/native views",
        "probe_rule": "Initial/final eval-mode independent fixed draws, no replay/resampling for uniqueness; Training scoring only; after Selection freeze; never added to candidate cache",
        "statistics": "Exact paired-seed sign flips and seed bootstrap; circular synchronized label-end-date blocks, all assets/arms/seeds together; time-only and joint seed/time percentile CIs; no asset-iid inference",
        "offline": "CLI blocks Python network/DNS and child commands except local git rev-parse HEAD; no downloads, APIs, telemetry or live feed required"}


def reference_file(p, relative):
    ref = p["robustness"]["references"][p["robustness"]["reference_dose"]]
    path = Path(ref["path"]).parent / relative
    if digest(path) != ref["files"][relative]:
        raise ValueError(f"Frozen reference changed: {relative}")
    return path


def completed(p, root, arm, seed):
    state = r.read_checkpoint(Path(root) / f"{arm}-seed{seed}/checkpoint.pt", p, arm, seed)
    if state.get("status") not in FINISHED or not state["cache"]:
        raise ValueError("All paired arms must finish Training before Selection")
    if len(state["cache"]) != state["counters"]["scorer_calls"]:
        raise ValueError("Candidate cache does not match actual scorer calls")
    return state


def ranked_selection(scorer, state, count, shortlist):
    if not 1 <= count <= len(state["cache"]):
        raise ValueError("Matched prefix must contain actual completed scorer calls")
    if any(x.get("scorer_call_index", i) != i for i, x in enumerate(state["cache"].values(), 1)):
        raise ValueError("First-evaluation chronology changed")
    # dict insertion order survives torch.save: one entry per first actual call.
    prefix = list(state["cache"].values())[:count]
    candidates = sorted(prefix, key=lambda x: (-x["reward"], x["formula"]))[:shortlist]
    rows = [scorer.score(x["formula"]) for x in candidates]
    return {"actual_scorer_prefix": count,
            "ranking": sorted(rows, key=lambda x: (-x["reward"], x["formula"]))}


def bound_selection(p, folder):
    selection = read_json(folder / "selection.json")
    verify_id(selection, "selection_id")
    if selection["protocol_id"] != p["protocol_id"] or digest(folder / "checkpoint.pt") != selection["training_checkpoint_sha256"]:
        raise ValueError("Selection or Training changed after freeze")
    for item in selection["budget_match"]["inputs"]:
        if digest(item["checkpoint"]) != item["sha256"]:
            raise ValueError("A paired budget checkpoint changed after Selection")
    return selection


def select(p, root, arm, seed):
    folder = r.output_dir(Path(root) / f"{arm}-seed{seed}")
    if (folder / "selection.json").exists():
        return bound_selection(p, folder)
    started, cpu = time.perf_counter(), time.process_time()
    old = read_json(reference_file(p, "protocol.json"))
    inputs, states = [], {}
    for source, protocol, base in (("new", p, root), ("legacy", old, Path(p["robustness"]["references"][p["robustness"]["reference_dose"]]["path"]).parent)):
        for a in p["config"]["arms"]:
            path = Path(base) / f"{a}-seed{seed}/checkpoint.pt"
            if source == "legacy":
                reference_file(p, f"{a}-seed{seed}/checkpoint.pt")
            state = completed(protocol, base, a, seed)
            states[source, a] = state
            inputs.append({"source": source, "arm": a, "checkpoint": str(path), "sha256": digest(path),
                           "scorer_calls": state["counters"]["scorer_calls"],
                           "formula_asset_time": state["counters"]["formula_asset_time"],
                           "optimizer_updates": state["counters"]["optimizer_updates"],
                           "lost_work_upper_bound": state["lost_work_upper_bound"]})
    count = min(x["scorer_calls"] for x in inputs)
    with r.settings(p["config"]):
        native = JointScorer(r.panel_for(p, "selection", p["selection_assets"]), p["config"]["reward"])
        common = JointScorer(r.panel_for(p, "selection", old["selection_assets"]), p["config"]["reward"])
        state = states["new", arm]
        full = ranked_selection(native, state, len(state["cache"]), p["config"]["shortlist"])
        variants = {"full": full,
                    "matched_native": ranked_selection(native, state, count, p["config"]["shortlist"]),
                    "matched_common": ranked_selection(common, state, count, p["config"]["shortlist"])}
        legacy = ranked_selection(common, states["legacy", arm], count, old["config"]["shortlist"])
    previous = read_json(reference_file(p, f"{arm}-seed{seed}/selection.json"))
    result = {"protocol_id": p["protocol_id"], "training_checkpoint_sha256": digest(folder / "checkpoint.pt"),
              "selected": full["ranking"][0], "shortlist": full["ranking"], "variants": variants,
              "reference_variants": {"original": {"ranking": sorted(previous["shortlist"], key=lambda x: (-x["reward"], x["formula"]))},
                                     "matched": legacy},
              "budget_match": {"committed_calls_per_arm": count, "inputs": inputs,
                  "includes_lost_work": any(any(x["lost_work_upper_bound"].values()) for x in inputs),
                  "equal_asset_time_compute": False},
              "counters": {"native": native.counters, "common": common.counters}, "exploratory_only": True,
              "wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu,
              "peak_rss_bytes": r.peak_bytes()}
    result["selection_id"] = fingerprint(result)
    save_json(folder / "selection.json", result)
    return result


def diagnose(p, root, arm, seed):
    folder = Path(root) / f"{arm}-seed{seed}"
    selection = bound_selection(p, folder)
    target = folder / "sampling-diagnostic.json"
    if target.exists():
        result = read_json(target)
        if result["selection_id"] != selection["selection_id"]:
            raise ValueError("Diagnostic belongs to another Selection")
        return result
    state = completed(p, root, arm, seed)
    started, cpu = time.perf_counter(), time.process_time()
    config, spec = p["config"], p["robustness"]
    result = {"protocol_id": p["protocol_id"], "selection_id": selection["selection_id"],
              "training_checkpoint_sha256": selection["training_checkpoint_sha256"],
              "mode": "eval, no replay, no optimizer; independent RNG, Training scores only", "snapshots": {}}
    with r.settings(config), torch.no_grad():
        panels = r.panel_for(p, "training", [config["single_asset"]] if arm == "S" else p["training_assets"])
        for snapshot in ("initial", "final"):
            policy = r.JointPolicy(config, seed)
            if snapshot == "final":
                policy.restore(state["policy"])
            policy.model.eval()
            probe_seed = (seed + spec["probe_seed_offset"]) % 2**32
            torch.manual_seed(probe_seed)
            random.seed(probe_seed)
            np.random.seed(probe_seed)
            policy.random_source.rng.seed(probe_seed)
            scorer = JointScorer(panels, config["reward"], retain_assets=False)
            formulas, entropies, normalized = [], [], []
            while len(formulas) < spec["probe_samples"]:
                n = min(config["batch_size"], spec["probe_samples"] - len(formulas))
                if arm == "D":
                    proposals = [policy.random_source.propose() for _ in range(n)]
                    formulas.extend([list(x.tokens) for x in proposals])
                    for x in proposals:
                        for e in x.entropy:
                            entropies.append(e.raw_entropy)
                            normalized.append(1. if e.legal_token_count > 1 else 0.)
                else:
                    counts = []
                    tokens, _, entropy = policy._sample_formula_batch(n, legal_counts=counts)
                    formulas.extend(tokens.tolist())
                    h = torch.stack(entropy).cpu().numpy()
                    maximum = np.log(np.asarray(counts))
                    entropies.extend(h.ravel().tolist())
                    normalized.extend(np.divide(h, maximum, out=np.zeros_like(h), where=maximum > 0).ravel().tolist())
            counts = Counter(tuple(f) for f in formulas)
            scores = [scorer.score(f) for f in formulas]
            new = [x for x in scores if ",".join(map(str, x["formula"])) not in state["cache"]]
            probabilities = np.array(list(counts.values())) / len(formulas)
            result["snapshots"][snapshot] = {"probe_seed": probe_seed, "draws": len(formulas), "unique": len(counts),
                "within_probe_duplicate_rate": 1 - len(counts) / len(formulas),
                "unseen_vs_training_draws": len(new), "unseen_vs_training_unique": len({tuple(x["formula"]) for x in new}),
                "largest_formula_frequency": int(max(counts.values())), "token_entropy": float(np.mean(entropies)),
                "legal_normalized_token_entropy": float(np.mean(normalized)),
                "empirical_formula_entropy": float(-(probabilities * np.log(probabilities)).sum()),
                "mean_training_reward": float(np.mean([x["reward"] for x in scores])),
                "mean_unseen_training_reward": float(np.mean([x["reward"] for x in new])) if new else None,
                "counters": scorer.counters, "draws_and_scores": scores}
    result.update(wall_seconds=time.perf_counter() - started, cpu_seconds=time.process_time() - cpu, peak_rss_bytes=r.peak_bytes())
    save_json(target, result)
    return result


def evaluate(p, root, arm, seed):
    folder = Path(root) / f"{arm}-seed{seed}"
    selection = bound_selection(p, folder)
    target = folder / "development.json"
    if target.exists():
        result = read_json(target)
        if result["selection_id"] != selection["selection_id"] or digest(folder / "development-series.npz") != result["series_sha256"]:
            raise ValueError("Development evidence changed")
        return result
    result = {"protocol_id": p["protocol_id"], "selection_id": selection["selection_id"],
              "formula": selection["selected"]["formula"], "variants": {}, "reference_variants": {},
              "series_date": "label maturity (open[t+2]); absent dates remain NaN", "exploratory_only": True}
    arrays = {}
    started, cpu = time.perf_counter(), time.process_time()
    old = read_json(reference_file(p, "protocol.json"))
    with r.settings(p["config"]):
        for origin, protocol, variants in (("new", p, selection["variants"]), ("legacy", old, selection["reference_variants"])):
            scorer = JointScorer(r.panel_for(protocol, "development", sorted(protocol["roster"])), p["config"]["reward"])
            cohorts = {name: symbols for name, symbols in p["robustness"]["cohorts"].items()
                       if set(symbols) <= set(protocol["roster"])}
            baselines = scorer.baselines()
            outputs = result["variants" if origin == "new" else "reference_variants"]
            for name, variant in variants.items():
                outputs[name] = {}
                for k in TOP_K:
                    key = f"top{k}"
                    if len(variant["ranking"]) < k:
                        outputs[name][key] = {"status": "unavailable_insufficient_candidates", "required": k,
                                              "available": len(variant["ranking"])}
                        continue
                    formulas = [x["formula"] for x in variant["ranking"][:k]]
                    rows, series = scorer.ensemble(formulas)
                    scores = {}
                    for cohort, symbols in cohorts.items():
                        selected = [x for x in rows if x["symbol"] in symbols]
                        scores[cohort] = {"reward": aggregate(selected, p["config"]["reward"]["stability_penalty"]),
                            "assets": selected, "baselines": {b: aggregate([x for x in value["assets"] if x["symbol"] in symbols],
                                                           p["config"]["reward"]["stability_penalty"]) for b, value in baselines.items()}}
                    outputs[name][key] = {"status": "ok", "formulas": formulas, "cohorts": scores}
                    frame = pd.DataFrame({s: pd.Series(v["net"], index=v["dates"]) for s, v in series.items()}).sort_index()
                    prefix = f"{origin}_{name}_{key}"
                    arrays[prefix] = frame.to_numpy().T
                    arrays[prefix + "_symbols"] = np.array(frame.columns, dtype="U32")
                    arrays[prefix + "_dates"] = np.array(frame.index, dtype="U10")
            result[origin + "_counters"] = scorer.counters
            if origin == "new":
                returns = {}
                for panel in scorer.panels:
                    for i, symbol in enumerate(panel.symbols):
                        indices = torch.where(panel.score_mask[i])[0].numpy()
                        returns[symbol] = pd.Series(np.expm1(panel.labels[i, indices].numpy()), index=panel.dates[i, indices + 2])
                corr = pd.DataFrame(returns).corr(min_periods=p["config"]["reward"]["min_observations"])
                cross = corr.reindex(index=p["holdout_assets"], columns=p["training_assets"]).abs().to_numpy()
                finite = cross[np.isfinite(cross)]
                result["holdout_correlation"] = {"period": "2021-2023, after Selection", "date": "label end",
                    "mean": float(finite.mean()) if len(finite) else None, "maximum": float(finite.max()) if len(finite) else None,
                    "finite_pairs": len(finite), "independent_assets_claim": False}
    original = read_json(reference_file(p, f"{arm}-seed{seed}/development.json"))
    for previous, cohort in (("common", "legacy100_common"), ("asset_holdout", "legacy100_holdout")):
        actual = result["reference_variants"]["original"]["top1"]["cohorts"][cohort]["reward"]
        if not math.isclose(actual, original[previous]["score"]["reward"], abs_tol=1e-8, rel_tol=1e-8):
            raise ValueError("Legacy champion re-evaluation differs from original; stop comparison")
        expected = {x["symbol"]: x for x in original[previous]["score"]["assets"]}
        actual_rows = result["reference_variants"]["original"]["top1"]["cohorts"][cohort]["assets"]
        if set(expected) != {x["symbol"] for x in actual_rows} or any(
                x["status"] != expected[x["symbol"]]["status"] or not math.isclose(
                    x["score"], expected[x["symbol"]]["score"], abs_tol=1e-8, rel_tol=1e-8) for x in actual_rows):
            raise ValueError("Legacy per-asset evaluation drift")
    for name in ("common", "asset_holdout"):
        value = result["variants"]["full"]["top1"]["cohorts"][name]
        result[name] = {"score": {"reward": value["reward"], "assets": value["assets"]}, "counters": result["new_counters"]}
    # Publish series first and bind its bytes in the immutable result receipt.
    temporary = folder / "development-series.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(folder / "development-series.npz")
    result["series_sha256"] = digest(folder / "development-series.npz")
    result.update(wall_seconds=time.perf_counter() - started, cpu_seconds=time.process_time() - cpu, peak_rss_bytes=r.peak_bytes())
    save_json(target, result)
    return result
