"""Small synthetic end-to-end Phase 5A-5 checks; no owner data or formal training."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from data_pipeline.sources.common import digest, fingerprint
from joint_research import runner as r
from joint_research import scaling as s
from joint_research import report
from joint_research.scoring import JointScorer, score_positions
from tests.unit.test_joint_research import dataset, tiny_config, ids, assert_nested_equal, limited_threads


def cli(*args, succeeds=True):
    value = subprocess.run([sys.executable, "-m", "joint_research", *map(str, args)],
                           cwd=r.ROOT, capture_output=True, text=True, timeout=120,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert (value.returncode == 0) == succeeds, value.stderr[-4000:]
    return value


def test_scaling_offline_cli_end_to_end(dataset, tmp_path):
    # Two tiny completed reference doses; Pilot reuses the lower dose fixture.
    refs = []
    for dose in (2, 3):
        root = tmp_path / f"old{dose}"
        cfg = tmp_path / f"old{dose}.json"
        cfg.write_text(json.dumps(tiny_config(universe_size=2, batch_size=16, shortlist=32,
                                             updates=dose, seeds=[42, 43])))
        cli("freeze", "--config", cfg, "--manifest", dataset, "--output", root)
        for command in ("train", "select", "evaluate"):
            cli(command, "--protocol", root / "protocol.json")
        refs.append(root / "protocol.json")
    originals = {str(path): digest(path) for ref in refs for path in ref.parent.rglob("*") if path.is_file()}
    cfg = tmp_path / "new.json"
    cfg.write_text(json.dumps(tiny_config(batch_size=16, shortlist=32, updates=2, seeds=[42, 43])))
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps({"probe_samples": 8, "bootstrap_replicates": 19}))
    root = tmp_path / "new"
    cli("freeze", "--config", cfg, "--manifest", dataset, "--output", root,
        "--reference-protocols", refs[0], refs[0], refs[1], "--analysis-config", analysis)
    protocol = root / "protocol.json"
    p, old = r.checked_protocol(protocol), json.loads(refs[0].read_text())
    assert set(old["training_assets"]) <= set(p["training_assets"])
    assert set(old["holdout_assets"]) <= set(p["holdout_assets"])
    assert not set(p["training_assets"]) & set(p["holdout_assets"])
    assert p["robustness"]["cohorts"]["legacy100_common"] == old["training_assets"]
    cli("train", "--protocol", protocol, "--dry-run")
    assert not list(root.rglob("*.pt"))
    cli("train", "--protocol", protocol, "--arms", "A", "--seeds", "42", "--stop-after", "1")
    cli("select", "--protocol", protocol, "--arms", "A", "--seeds", "42", succeeds=False)
    cli("resume", "--protocol", protocol)
    baseline = tmp_path / "continuous"
    r.run_training(p, baseline, "A", 42)
    continuous = r.read_checkpoint(baseline / "A-seed42/checkpoint.pt", p, "A", 42)
    resumed = r.read_checkpoint(root / "A-seed42/checkpoint.pt", p, "A", 42)
    assert_nested_equal(continuous["policy"], resumed["policy"])
    assert continuous["cache"] == resumed["cache"]
    assert continuous["counters"] == resumed["counters"]
    # Fixed S task must reproduce the old mechanism despite the larger universe.
    a = r.read_checkpoint(root / "S-seed42/checkpoint.pt", p, "S", 42)
    b = r.read_checkpoint(refs[0].parent / "S-seed42/checkpoint.pt", old, "S", 42)
    assert_nested_equal(a["policy"], b["policy"])
    hashes = {str(path): digest(path) for path in root.rglob("checkpoint.pt")}
    for command in ("select", "diagnose", "evaluate", "report", "inspect"):
        cli(command, "--protocol", protocol)
    assert hashes == {path: digest(path) for path in hashes}
    selection = json.loads((root / "A-seed42/selection.json").read_text())
    count = min(x["scorer_calls"] for x in selection["budget_match"]["inputs"])
    assert selection["budget_match"]["committed_calls_per_arm"] == count
    assert selection["variants"]["matched_common"]["actual_scorer_prefix"] == count
    development = json.loads((root / "A-seed42/development.json").read_text())
    assert development["variants"]["full"]["top20"]["status"] == "ok"
    for arm in "CD":
        probe = json.loads((root / f"{arm}-seed42/sampling-diagnostic.json").read_text())
        assert probe["snapshots"]["initial"] == probe["snapshots"]["final"]
    summary = json.loads((root / "robustness-report.json").read_text())
    assert len(summary["contrasts"]) == 42
    assert all(x["status"] == "ok" for x in summary["contrasts"])
    for contrast in summary["contrasts"]:
        assert contrast["paired"]["n"] == 2
        assert contrast["synchronized_blocks"]["20"]["replicates"] == 19
    cli("summarize-legacy", "--protocols", refs[0], refs[0], refs[1], "--output", tmp_path / "summary")
    assert len(json.loads((tmp_path / "summary/legacy-summary.json").read_text())["per_seed"]) == 24
    assert originals == {path: digest(path) for path in originals}
    # Interrupted post-training orchestration can safely re-enter completed units.
    cli("resume", "--protocol", protocol, "--checkpoint", root / "A-seed42/checkpoint.pt")
    for command in ("select", "diagnose", "evaluate"):
        cli(command, "--protocol", protocol, "--arms", "A", "--seeds", "42")
    assert hashes == {path: digest(path) for path in hashes}
    # Frozen reference mutations must fail closed even when a selection exists.
    ref_checkpoint = refs[0].parent / "D-seed42/checkpoint.pt"
    with ref_checkpoint.open("ab") as stream:
        stream.write(b"changed")
    cli("evaluate", "--protocol", protocol, "--arms", "A", "--seeds", "42", succeeds=False)


def test_equal_signal_combination_costs_and_invalidity(dataset):
    panels = r.load_panels(dataset, ["AAA.US"], "development")
    scorer = JointScorer(panels)
    positive, negative = ids("RET20"), ids("RET20", "NEG")
    rows, series = scorer.ensemble([positive, negative])
    assert rows[0]["score"] == 0 and rows[0]["mean_turnover"] == 0
    assert np.array_equal(series["AAA.US"]["net"], np.zeros(rows[0]["observations"]))
    # Mean individual scores would charge both sides; the net signal is flat.
    assert (scorer.score(positive)["reward"] + scorer.score(negative)["reward"]) / 2 < 0
    p = panels[0]
    valid = torch.ones_like(p.score_mask)
    valid[0, torch.where(p.score_mask[0])[0][0]] = False
    out = {}
    bad = score_positions(torch.ones_like(p.labels), valid, p, scorer.config, series=out)
    assert bad[0]["score"] == -5 and np.isnan(out["AAA.US"]["net"]).all()
    with pytest.raises(ValueError, match="distinct"):
        scorer.ensemble([positive, positive])


def test_actual_budget_prefix_is_chronological_not_best():
    cache = {str(i): {"formula": [i], "reward": float(i)} for i in range(8)}
    class IdentityScorer:
        def score(self, formula):
            return cache[str(formula[0])]
    result = s.ranked_selection(IdentityScorer(), {"cache": cache}, 3, 32)
    assert [x["formula"] for x in result["ranking"]] == [[2], [1], [0]]


def test_paired_and_synchronized_statistics():
    pair = report.paired([3, 4], [1, 2], [42, 43], replicates=19)
    assert pair["mean"] == 2 and pair["exact_sign_flip_p_two_sided"] == .5
    assert pair["seed_bootstrap_ci95"] == [2, 2]
    rng = np.random.default_rng(9)
    values = rng.normal(.001, .01, (3, 2, 100))
    values[:, 0, ::11] = np.nan
    values[:, 1, :] = np.nan  # Invalid assets retain their fixed penalty.
    kwargs = {"block_lengths": [5, 20], "replicates": 71, "seed": 5505,
              "reward": {"min_observations": 20, "stability_penalty": 0.}}
    blocks = report.synchronized_blocks(values, values.copy(), **kwargs)
    assert all(v["seed_and_time_ci95"] == [0, 0] and v["time_only_ci95"] == [0, 0] for v in blocks.values())
    other = values * -.5
    first = report.synchronized_blocks(values, other, **kwargs)
    swapped = report.synchronized_blocks(other, values, **kwargs)
    for length in first:
        np.testing.assert_allclose(first[length]["seed_and_time_ci95"], -np.array(swapped[length]["seed_and_time_ci95"])[::-1], atol=1e-12)
    with pytest.raises(ValueError, match="paired"):
        report.paired([1, 2], [2, 3], [42, 42])


def test_offline_guard_blocks_dns_network_and_children(tmp_path):
    script = """
from joint_research.offline import enforce
enforce()
import socket, subprocess
for action in (lambda: socket.getaddrinfo('example.com', 443),
               lambda: socket.socket().connect(('127.0.0.1', 9)),
               lambda: subprocess.run(['curl', 'https://example.com'])):
    try:
        action()
    except (RuntimeError, PermissionError):
        pass
    else:
        raise AssertionError('Network/child operation escaped offline guard')
"""
    value = subprocess.run([sys.executable, "-c", script], cwd=r.ROOT, capture_output=True, text=True, timeout=20)
    assert value.returncode == 0, value.stderr
