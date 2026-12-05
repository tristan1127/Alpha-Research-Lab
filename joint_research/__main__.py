"""Owner-facing offline CLI: python -m joint_research --help."""
from .offline import enforce
enforce()

import argparse
import json
from pathlib import Path
import time

from data_pipeline.sources.common import encoded, read_json
from .runner import (benchmark, checked_protocol, freeze, inspect_results, panel_for,
                     peak_bytes, run_evaluation, run_selection, run_training, settings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze", help="Freeze data, rosters, code, model, reward and budgets before training")
    f.add_argument("--config", required=True)
    f.add_argument("--manifest", required=True)
    f.add_argument("--output", required=True)
    f.add_argument("--reference-protocols", nargs=3, metavar=("PILOT", "U32", "U128"),
                   help="Freeze Phase 5A-5 with these completed legacy protocols")
    f.add_argument("--analysis-config", help="JSON with independent sampling and statistical settings")
    for key in ("universe-size", "batch-size", "updates", "asset-batch-size", "threads", "formula-length"):
        f.add_argument("--" + key, type=int)
    f.add_argument("--seed", type=int)
    f.add_argument("--seeds", nargs="+", type=int)
    f.add_argument("--single-asset")
    f.add_argument("--device", choices=("cpu", "mps", "cuda", "auto"))
    f.add_argument("--model-config", help="JSON file with AlphaGPT constructor options")
    f.add_argument("--reward-config", help="JSON file with cost_bps, stability_penalty, min_observations")
    f.add_argument("--budget-formulas", type=int)
    f.add_argument("--budget-cells", type=int)
    for name in ("train", "resume", "select", "diagnose", "evaluate", "inspect", "report"):
        p = sub.add_parser(name)
        p.add_argument("--protocol", required=True)
        if name not in {"inspect", "report"}:
            p.add_argument("--arms", nargs="+", choices=list("ACDS"))
            p.add_argument("--seeds", nargs="+", type=int)
        if name in {"train", "resume"}:
            p.add_argument("--dry-run", action="store_true", help="Read only designated training panels; generate no formulas")
            p.add_argument("--stop-after", type=int, help="Pause at this committed batch, for resume acceptance")
        if name == "resume":
            p.add_argument("--checkpoint", help="Optional exact automatic checkpoint path; selects its arm/seed")
    b = sub.add_parser("benchmark", help="Fixed-formula CPU scoring acceptance, never search")
    b.add_argument("--manifest", required=True)
    b.add_argument("--output", required=True)
    for name, default in (("universe-size", 20), ("batch-size", 32), ("asset-batch-size", 20), ("repeats", 1), ("threads", 4)):
        b.add_argument("--" + name, type=int, default=default)
    h = sub.add_parser("summarize-legacy", help="Read completed Pilot/U32/U128 without modifying originals")
    h.add_argument("--protocols", nargs=3, required=True)
    h.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        c = read_json(Path(args.config).expanduser())
        for k in ("universe_size", "batch_size", "updates", "asset_batch_size", "threads", "formula_length", "single_asset", "device"):
            if getattr(args, k) is not None:
                c[k] = getattr(args, k)
        if args.seed is not None and args.seeds is not None:
            parser.error("Use --seed or --seeds")
        if args.seed is not None or args.seeds is not None:
            c["seeds"] = [args.seed] if args.seed is not None else args.seeds
        for k in ("model", "reward"):
            if getattr(args, k + "_config"):
                c[k] = read_json(Path(getattr(args, k + "_config")).expanduser())
        for arg, key in (("budget_formulas", "formula_attempts"), ("budget_cells", "formula_asset_time")):
            if getattr(args, arg) is not None:
                c.setdefault("budget", {})[key] = getattr(args, arg)
        if args.analysis_config and not args.reference_protocols:
            parser.error("--analysis-config requires --reference-protocols")
        result = freeze(args.manifest, c, args.output, references=args.reference_protocols,
                        analysis=read_json(Path(args.analysis_config).expanduser()) if args.analysis_config else None)
        print(json.dumps({"protocol": str(Path(args.output).expanduser() / "protocol.json"), "protocol_id": result["protocol_id"],
                          "training_assets": result["training_assets"], "holdout_assets": result["holdout_assets"]}))
        return
    if args.command == "summarize-legacy":
        from .report import summarize_legacy
        print(json.dumps(summarize_legacy(args.protocols, args.output)["aggregate"], ensure_ascii=False, indent=2))
        return
    if args.command == "benchmark":
        print(json.dumps(benchmark(args.manifest, args.output, universe_size=args.universe_size,
                                   batch_size=args.batch_size, asset_batch_size=args.asset_batch_size,
                                   repeats=args.repeats, threads=args.threads)))
        return
    protocol_path = Path(args.protocol).expanduser().resolve()
    p, root = checked_protocol(protocol_path), protocol_path.parent
    if args.command == "inspect":
        print(json.dumps(inspect_results(p, root), ensure_ascii=False, indent=2))
        return
    if args.command == "report":
        from .report import scaling_report
        result = scaling_report(p, root)
        print(json.dumps({"report": str(root / "robustness-report.json"), "contrasts": len(result["contrasts"])}))
        return
    arms, seeds = args.arms or p["config"]["arms"], args.seeds or p["config"]["seeds"]
    if getattr(args, "checkpoint", None):
        checkpoint = Path(args.checkpoint).expanduser().resolve()
        matches = [(a, s) for a in p["config"]["arms"] for s in p["config"]["seeds"]
                   if checkpoint == root / f"{a}-seed{s}" / "checkpoint.pt"]
        if len(matches) != 1:
            parser.error("Checkpoint must belong to this frozen run")
        arms, seeds = [matches[0][0]], [matches[0][1]]
    if not set(arms) <= set(p["config"]["arms"]) or not set(seeds) <= set(p["config"]["seeds"]):
        parser.error("Arm/seed not preregistered")
    panels = {}
    for arm in arms:
        if args.command in {"train", "resume"}:
            key = "single" if arm == "S" else "joint"
            if key not in panels:
                roster = [p["config"]["single_asset"]] if arm == "S" else p["training_assets"]
                start, cpu = time.perf_counter(), time.process_time()
                with settings(p["config"]):
                    panels[key] = panel_for(p, "training", roster)
                receipt = {"stage": "training", "group": key, "assets": len(roster), "dry_run": args.dry_run,
                           "wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu,
                           "peak_rss_bytes": peak_bytes()}
                with (root / "panel-loads.jsonl").open("ab") as stream:
                    stream.write(encoded(receipt))
                print(json.dumps({"panel_load": receipt}), flush=True)
            if args.dry_run:
                print(json.dumps({"arm": arm, "assets": sum(len(v.symbols) for v in panels[key]),
                                  "common_observations": {s: int(n) for v in panels[key] for s, n in zip(v.symbols, v.score_mask.sum(1))},
                                  "config": p["config"], "dry_run": True}))
                continue
        for seed in seeds:
            if args.command in {"train", "resume"}:
                resume = args.command == "resume" and ((root / f"{arm}-seed{seed}/checkpoint.pt").exists() or args.checkpoint is not None)
                result = run_training(p, root, arm, seed, resume=resume, stop_after=args.stop_after, panels=panels[key])
                if result["status"] == "paused_at_batch_boundary" or result.get("stop_requested"):
                    inspect_results(p, root)
                    if result.get("stop_requested"):
                        raise SystemExit(130)  # Stop owner shell loops after a graceful signal.
                    return
            elif args.command == "select":
                run_selection(p, root, arm, seed)
            elif args.command == "diagnose":
                from .scaling import diagnose
                diagnose(p, root, arm, seed)
            elif args.command == "evaluate":
                run_evaluation(p, root, arm, seed)
    if not getattr(args, "dry_run", False):
        inspect_results(p, root)


if __name__ == "__main__":
    main()
