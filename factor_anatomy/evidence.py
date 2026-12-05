"""Frozen evidence inventory and fail-closed, read-only historical preflight."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from data_pipeline.sources.common import digest, fingerprint, read_json, save_json
from data_pipeline.sources.datasets import checked_manifest, verify_id
from joint_research import runner as r
from joint_research.features import ALLOWED_IDS, FEATURE_VERSION, STAGE_END
from joint_research.scaling import FINISHED
from model_core.vocab import FORMULA_VOCAB
from .formulas import decode

SCHEMA = "phase5a6_factor_anatomy_v1"
DEFAULTS = {"top_k": [1, 5, 20], "methods": ["equal", "deduplicated", "cluster"],
            "correlation_threshold": .9, "minimum_overlap": 128, "minimum_cross_section": 5,
            "block_lengths": [20, 60], "bootstrap_replicates": 2000, "bootstrap_seed": 5606,
            "threads": 4, "market_proxy": "legacy U32 Training/Selection fixed equal-weight assets; complete aligned dates",
            "primary_family_size": 10}


def code_binding():
    return {"core": r.source_hash(), "anatomy": fingerprint({p.name: digest(p)
                for p in sorted(Path(__file__).parent.glob('*.py'))}), "libraries": r.libraries()}


def output_dir(path, inputs=()):
    target = Path(path).expanduser().resolve()
    for parent in (target, *target.parents):
        protocol = parent/'protocol.json'
        if protocol.exists() and read_json(protocol).get('schema') != SCHEMA:
            raise ValueError("Never write inside a historical experiment")
    for source in inputs:
        folder = Path(source).expanduser().resolve().parent
        if target.is_relative_to(folder) or folder.is_relative_to(target):
            raise ValueError("Diagnostic output must be disjoint from historical evidence")
    if target.is_dir() and any(target.iterdir()) and not (target/'protocol.json').exists():
        raise ValueError("Use a new empty directory or the frozen anatomy run")
    return r.output_dir(target)


def sources(paths):
    found = {}
    def visit(path):
        path = Path(path).expanduser().resolve()
        if path in found:
            return
        p = read_json(path)
        verify_id(p, "protocol_id")
        if (p["schema"] not in {r.PROTOCOL, "phase5a5_asset_scaling_v1"} or p["stage_ends"] != STAGE_END
                or p["feature_version"] != FEATURE_VERSION or p["vocab_version"] != FORMULA_VOCAB.version
                or p["allowed_tokens"] != list(ALLOWED_IDS) or not p["exploratory_only"]):
            raise ValueError("Unapproved reference semantics or time boundaries")
        if set(p["config"]["arms"]) != set("ACDS") or len(p["config"]["seeds"]) > 16:
            raise ValueError("All paired A/C/D/S arms and at most 16 frozen seeds required")
        r.config_checked(p["config"])
        _, m = checked_manifest(p["manifest"])
        if digest(p["manifest"]) != p["manifest_sha256"] or m["provider"] != "stooq":
            raise ValueError("Reference manifest changed or unsupported source")
        if (set(p["training_assets"]) != set(p["selection_assets"])
                or set(p["training_assets"]) & set(p["holdout_assets"])
                or set(p["roster"]) != set(p["training_assets"]) | set(p["holdout_assets"])):
            raise ValueError("Reference asset roles inconsistent")
        found[path] = p
        for ref in p.get("robustness", {}).get("references", {}).values():
            visit(ref["path"])
            for name, expected in ref["files"].items():
                if digest(Path(ref["path"]).parent / name) != expected:
                    raise ValueError(f"Frozen upstream evidence changed: {name}")
    for path in paths:
        visit(path)
    return found


def cell_inputs(path, p, arm, seed):
    folder = path.parent / f"{arm}-seed{seed}"
    summary, selection, development = (read_json(folder / f"{name}.json") for name in ("summary", "selection", "development"))
    verify_id(selection, "selection_id")
    if (summary["status"] not in FINISHED or summary["arm"] != arm or summary["seed"] != seed
            or any(x["protocol_id"] != p["protocol_id"] for x in (summary, selection, development))
            or selection["training_checkpoint_sha256"] != digest(folder / "checkpoint.pt")
            or development["selection_id"] != selection["selection_id"]):
        raise ValueError("Incomplete or unbound historical cell")
    state = r.read_checkpoint(folder / "checkpoint.pt", p, arm, seed)
    if (state["status"] not in FINISHED or len(state["cache"]) != state["counters"]["scorer_calls"]
            or r.weight_hash(state["policy"]["model"]) != summary["final_weights"]
            or state["final_weights"] != summary["final_weights"]):
        raise ValueError("Checkpoint, candidate cache or model weights changed")
    if arm in "CD" and summary["initial_weights"] != summary["final_weights"]:
        raise ValueError("Frozen/random control unexpectedly trained")
    def validate_tensors(value):
        if isinstance(value, torch.Tensor):
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError("Nonfinite saved model/optimizer state")
        elif isinstance(value, dict):
            for child in value.values():
                validate_tensors(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                validate_tensors(child)
    validate_tensors(state["policy"])
    for i, (key, row) in enumerate(state["cache"].items(), 1):
        decode(row["formula"])
        if (key != ','.join(map(str, row["formula"])) or not np.isfinite(row["reward"])
                or row.get("scorer_call_index", i) != i):
            raise ValueError("Candidate chronology, tokens or reward changed")
    for view in selection.get('variants', {'original':{'ranking':selection['shortlist']}}).values():
        for row in view['ranking']:
            decode(row['formula'])
            if ','.join(map(str,row['formula'])) not in state['cache'] or not np.isfinite(row['reward']):
                raise ValueError("Frozen shortlist is not from the existing training cache")
    logs = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
    if logs != state["logs"]:
        raise ValueError("Committed progress differs from checkpoint")
    diagnostic = None
    if "robustness" in p:
        diagnostic = read_json(folder / "sampling-diagnostic.json")
        if any(diagnostic[k] != selection[k] for k in ("protocol_id", "selection_id", "training_checkpoint_sha256")):
            raise ValueError("Sampling diagnostic binding changed")
        for snapshot in diagnostic["snapshots"].values():
            if snapshot["draws"] != len(snapshot["draws_and_scores"]):
                raise ValueError("Incomplete independent sampling evidence")
            for row in snapshot["draws_and_scores"]:
                decode(row["formula"])
        series_file = folder / "development-series.npz"
        if digest(series_file) != development["series_sha256"]:
            raise ValueError("Historical evaluation series changed")
        with np.load(series_file, allow_pickle=False) as archive:
            for name in archive.files:
                if name.endswith("_dates"):
                    days = archive[name]
                    if (days >= "2024-01-01").any() or (days < "2021-01-01").any() or len(np.unique(days)) != len(days):
                        raise ValueError("Invalid or sealed archived dates")
            for name in archive.files:
                values = archive[name]
                if values.dtype.kind == 'f' and np.isinf(values).any():
                    raise ValueError("Infinite archived return series")
        for item in selection["budget_match"]["inputs"]:
            if digest(item["checkpoint"]) != item["sha256"]:
                raise ValueError("Historical matched budget binding changed")
    return state, selection, development, diagnostic


def audit(paths, *, load_training=False):
    start, cpu = time.perf_counter(), time.process_time()
    studies, inventory, totals = [], {}, Counter()
    all_sources = sources(paths)
    for path, p in all_sources.items():
        counts, probes = Counter(), []
        # Every artifact is read in full. Only already-produced experiment trees;
        # no raw archives, SPY bundle or future partitions are discovered here.
        for file in sorted(path.parent.rglob('*')):
            if not file.is_file():
                continue
            if not file.resolve().is_relative_to(path.parent) or file.is_symlink():
                raise ValueError("Evidence tree contains an escaping link")
            inventory[str(file)] = digest(file)
            if file.suffix == '.json':
                read_json(file)
            elif file.suffix in {'.jsonl', '.md', '.csv', '.log'}:
                content = file.read_text()
                if file.suffix == '.jsonl':
                    for line in content.splitlines():
                        json.loads(line)
        inventory[p["manifest"]] = digest(p["manifest"])
        for arm in p["config"]["arms"]:
            for seed in p["config"]["seeds"]:
                state, selection, development, diagnostic = cell_inputs(path, p, arm, seed)
                counts['cells'] += 1
                counts['cached_formulas'] += len(state['cache'])
                counts['model_tensors'] += len(state['policy']['model'])
                if diagnostic:
                    probes.append({"arm": arm, "seed": seed, "snapshots": {k: {n: v for n, v in x.items() if n != 'draws_and_scores'}
                                   for k, x in diagnostic['snapshots'].items()}})
        studies.append({"name": path.parent.name, "path": str(path), "protocol_id": p["protocol_id"],
                        "updates": p["config"]["updates"], "seeds": p["config"]["seeds"],
                        "training_assets": len(p["training_assets"]), "holdout_assets": len(p["holdout_assets"]),
                        **counts, "sampling": probes})
        totals.update(counts)
    training = None
    if load_training:
        p = max(all_sources.values(), key=lambda x: len(x["training_assets"]))
        with r.settings({**p['config'], 'device': 'cpu'}):
            loaded = time.perf_counter()
            panels = r.panel_for(p, 'training', p['training_assets'])
            training = {"assets": len(p['training_assets']), "stage": "training", "end": "2017-12-31",
                        "minimum_common_observations": min(int(v) for panel in panels for v in panel.score_mask.sum(1)),
                        "load_seconds": time.perf_counter()-loaded,
                        "source_protocol": p['protocol_id'], "candidate_evaluations": 0, "optimizer_steps": 0}
    return {"schema": SCHEMA, "kind": "read_only_preflight", "studies": studies, "totals": dict(totals),
            "files": inventory, "training_panel": training, "code": code_binding(),
            "wall_seconds": time.perf_counter()-start, "cpu_seconds": time.process_time()-cpu,
            "peak_rss_bytes": r.peak_bytes(), "formal_research_executed": False}


def views(path, p, selection):
    if "robustness" not in p:
        return {"original": {"protocol": p, "ranking": sorted(selection['shortlist'], key=lambda x: (-x['reward'], x['formula'])),
                             "selection_assets": p['selection_assets'], "origin": "self"}}
    ref = p['robustness']['references'][p['robustness']['reference_dose']]
    old = read_json(ref['path'])
    result = {name: {"protocol": p, "ranking": x['ranking'], "selection_assets":
                    old['selection_assets'] if name == 'matched_common' else p['selection_assets'], "origin": "self"}
              for name, x in selection['variants'].items()}
    result.update({f"reference_{name}": {"protocol": old, "ranking": x['ranking'],
                    "selection_assets": old['selection_assets'], "origin": "reference_duplicate_not_independent"}
                   for name, x in selection['reference_variants'].items()})
    return result


def freeze(paths, output, config=None):
    settings = {**DEFAULTS, **(config or {})}
    if set(settings) != set(DEFAULTS) or any(settings[k] != DEFAULTS[k] for k in DEFAULTS if k not in
                                          {'bootstrap_replicates', 'threads', 'minimum_overlap', 'minimum_cross_section'}):
        raise ValueError("Prespecified methods/thresholds/hypotheses cannot be changed")
    for key in ('bootstrap_replicates', 'threads', 'minimum_overlap', 'minimum_cross_section'):
        if type(settings[key]) is not int or settings[key] < (2 if key.startswith('minimum') else 1):
            raise ValueError("Invalid diagnostic configuration")
    if settings['threads'] > 16:
        raise ValueError("CPU thread budget exceeded")
    all_sources = sources(paths)
    root = output_dir(output, all_sources)
    if any(root.iterdir()):
        raise FileExistsError("Freeze requires a new empty private directory")
    inventory = audit(paths)
    scaling = [(path, p) for path, p in all_sources.items() if 'robustness' in p]
    if len(scaling) != 2 or len({p['config']['updates'] for _, p in scaling}) != 2:
        raise ValueError("Supply both completed scaling doses; upstream studies are included automatically")
    scaling.sort(key=lambda item: item[1]['config']['updates'])
    low, high = (p for _, p in scaling)
    if any(low[k] != high[k] for k in ('training_assets', 'holdout_assets', 'selection_assets')) or low['config']['seeds'] != high['config']['seeds']:
        raise ValueError("Dose pairing changed")
    market = read_json(low['robustness']['references']['u32']['path'])
    protocol = {"schema": SCHEMA, "config": settings, "code": code_binding(), "sources": inventory['studies'],
                "files": inventory['files'], "scaling_sources": [path.parent.name for path, _ in scaling],
                "market": {"manifest": market['manifest'], "symbols": market['selection_assets'],
                           "protocol": market, "risk_free": "zero convention; no excess-return/CAPM claim"},
                "git_commit": subprocess.check_output(['git','rev-parse','HEAD'], cwd=r.ROOT, text=True).strip(),
                "source_audit_sha256": fingerprint(inventory),
                "stage_ends": STAGE_END, "exploratory_only": True,
                "signal_scope": "all frozen shortlists in every view; all cache/probe formulas decoded, no new candidates",
                "development": "2021-2023 repeatedly exposed, not new independent OOS",
                "primary_hypotheses": ["H1: scaled A vs C/D Top20 Selection position effective rank (2 doses × 2 controls)",
                    "H2: scaled A deduplicated/cluster Top20 vs equal Top20 Development legacy-common portfolio mean (2 × 2)",
                    "H3: scaled A equal Top1 vs fixed-long Selection-beta-adjusted Development legacy-common mean (2)"]}
    protocol['protocol_id'] = fingerprint(protocol)
    save_json(root/'protocol.json', protocol)
    save_json(root/'source-audit.json', inventory)
    return protocol


def checked(path):
    p = read_json(path)
    verify_id(p, 'protocol_id')
    if p['schema'] != SCHEMA or p['code'] != code_binding() or p['stage_ends'] != STAGE_END:
        raise ValueError("Diagnostic code/environment/temporal binding changed; use frozen checkout")
    if fingerprint(read_json(Path(path).parent/'source-audit.json')) != p['source_audit_sha256']:
        raise ValueError("Source audit changed")
    for file, expected in p['files'].items():
        if digest(file) != expected:
            raise ValueError(f"Historical evidence changed: {file}")
    return p
