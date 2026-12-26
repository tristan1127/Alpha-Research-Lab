"""Offline checks for feature and artifact contracts and pruning boundaries."""
import builtins
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from config import Config
from data_pipeline.data_manager import MT5DataManager
from data_pipeline.validation import assert_training_only, training_fold
from model_core import features, vm
from model_core.config import ModelConfig
from model_core.vocab import (
    FORMULA_VOCAB, VOCAB_VERSION, FeatureSchemaError, FormulaVocab,
    VocabVersionMismatchError, artifact_versions, load_strategy_file, verify_checkpoint_vocabulary,
)


def test_default_feature_and_vm_contract(monkeypatch):
    close = torch.linspace(90, 110, 250).repeat(2, 1)
    raw = {"open": close, "close": close, "high": close + 1, "low": close - 1,
           "volume": torch.ones_like(close)}
    feat = features.MT5FeatureEngineer.compute_features(raw)
    assert feat.shape == (2, 65, 250)
    assert features.FEATURE_NAMES == FORMULA_VOCAB.feature_names
    assert ModelConfig.INPUT_DIM == features.MT5FeatureEngineer.INPUT_DIM == 65
    assert FORMULA_VOCAB.feature_count == FORMULA_VOCAB.operator_offset == 65
    assert len(FORMULA_VOCAB.operator_names) == 62
    assert FORMULA_VOCAB.size == 127
    assert VOCAB_VERSION == "v9217a2c0d91a"
    assert FORMULA_VOCAB.token_names[65] == "ADD"

    machine = vm.StackVM()
    torch.testing.assert_close(machine.execute(torch.tensor([0, 1, 65]), feat),
                               machine._normalize_output(feat[:, 0] + feat[:, 1]))
    for bad in (feat[:, :20], feat[:, 0], torch.zeros(2, 66, 250)):
        with pytest.raises(FeatureSchemaError, match=r"Expected features"):
            machine.execute([0], bad)
    for bad in (-1, True, torch.tensor(True), 1.5, "1", 127):
        assert machine.execute([bad], feat) is None

    specs = features.FEATURE_REGISTRY.feature_specs
    monkeypatch.setattr(features.FEATURE_REGISTRY, "_feature_specs", [*reversed(specs)])
    with pytest.raises(FeatureSchemaError, match="registry order"):
        features.MT5FeatureEngineer.compute_features(raw)
    monkeypatch.setattr(vm, "OPS_CONFIG", vm.OPS_CONFIG[::-1])
    with pytest.raises(FeatureSchemaError, match="operator order"):
        vm.StackVM()


@pytest.mark.parametrize("source", ["import", "compute"])
def test_feature_import_error_propagates(monkeypatch, source):
    manager = object.__new__(MT5DataManager)
    manager._raw_dict = {"open": torch.ones(1, 250)}
    manager._symbols = ["EXAMPLE"]

    def missing_feature(*args):
        raise ImportError("missing feature dependency")

    if source == "import":
        original = builtins.__import__

        def import_feature(name, *args, **kwargs):
            if name == "model_core.features":
                missing_feature()
            return original(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", import_feature)
    else:
        monkeypatch.setattr(features.MT5FeatureEngineer, "compute_features", missing_feature)
    with pytest.raises(ImportError, match="missing feature dependency"):
        _ = manager.feat_tensor


def test_allowlist_changes_ids_and_rejects_invalid_names(tmp_path, monkeypatch):
    monkeypatch.setattr(features, "__file__", str(tmp_path / "model_core" / "features.py"))
    path = tmp_path / "active_features.json"
    assert features._load_active_feature_allowlist() is None
    path.write_text(json.dumps({"active_features": ["RSI14", "RET5"]}))
    names = features._load_active_feature_allowlist()
    selected = tuple(name for name in features.FEATURE_NAMES if name in names)
    pruned = FormulaVocab(selected, FORMULA_VOCAB.operator_names)
    assert pruned.feature_names == ("RET5", "RSI14")
    assert pruned.operator_offset == 2 and pruned.token_names[2] == "ADD"
    with pytest.raises(VocabVersionMismatchError):
        pruned.verify(VOCAB_VERSION)
    for bad in ([], ["RET", "RET"], ["RET", "TYPO"], "RET"):
        path.write_text(json.dumps({"active_features": bad}))
        with pytest.raises(ValueError):
            features._load_active_feature_allowlist()


@pytest.mark.parametrize("tokens", [[-1], [True], [0.0], ["0"], [127], []])
def test_current_version_rejects_invalid_token_ids(tmp_path, tokens):
    path = tmp_path / "strategy.json"
    path.write_text(json.dumps({**artifact_versions(), "formula": tokens}))
    with pytest.raises(ValueError, match="integer token IDs"):
        load_strategy_file(path)


@pytest.mark.parametrize("mode", ["explicit", "single", "default"])
def test_cli_rejects_legacy_before_data_loading(tmp_path, monkeypatch, mode, capsys):
    from tools import run_backtest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Config, "SYMBOLS", ["EXAMPLE"])
    path = tmp_path / "strategies" / "best_EXAMPLE.json"
    path.parent.mkdir()
    path.write_text(json.dumps([0]))
    argv = ["run_backtest.py", "--data-file", str(path)]
    if mode == "explicit":
        argv.extend(["--strategy-file", str(path)])
    elif mode == "single":
        monkeypatch.setattr(Config, "STRATEGY_FILE", str(path))
        argv.append("--single")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(run_backtest, "ParquetDataManager",
                        lambda *args: pytest.fail("incompatible strategy reached data loading"))

    with pytest.raises(SystemExit) as exc:
        run_backtest.main()
    assert "词表版本不匹配" in str(exc.value) + capsys.readouterr().out
    path.write_text(json.dumps({**artifact_versions(), "formula": [], "formula_tokens": [0]}))
    assert run_backtest.load_strategy(path)["formula"] == [0]


def test_web_rejects_legacy_inspection_export_and_sync(tmp_path, monkeypatch):
    from web import app, progress, realtime_manager, strategy_file

    monkeypatch.setattr(progress, "STRATEGIES_DIR", tmp_path)
    monkeypatch.setattr(strategy_file, "STRATEGIES_DIR", tmp_path)
    monkeypatch.setattr(strategy_file, "checkpoint_glob",
                        lambda _: pytest.fail("incompatible strategy was a sync candidate"))
    path = tmp_path / "best_EXAMPLE.json"
    legacy = b'{"formula":[0],"best_score":9,"vocab_version":"old"}'
    path.write_bytes(legacy)

    with pytest.raises(VocabVersionMismatchError):
        strategy_file.inspect_strategy_file(str(path))
    with pytest.raises(VocabVersionMismatchError):
        realtime_manager._load_strategy_meta(str(path))
    with pytest.raises(VocabVersionMismatchError):
        strategy_file.sync_best_strategy_for_symbol("EXAMPLE")
    with pytest.raises(app.HTTPException) as exc:
        app.api_export_strategy("EXAMPLE")
    assert exc.value.status_code == 400
    assert progress.list_strategies() == []
    assert path.read_bytes() == legacy


def test_checkpoint_replay_and_web_import_validate_before_replacement(tmp_path, monkeypatch):
    from model_core.engine import AlphaEngine
    from web import training_package

    with pytest.raises(ValueError, match="integer token IDs"):
        verify_checkpoint_vocabulary({**artifact_versions(),
                                      "elite_pool": [(2., 1, [-1], 0)]})
    checkpoint_path = tmp_path / "replay.pt"
    torch.save({"research_protocol": "offline_research_v1",
                "holdout_start": "2024-01-01", **artifact_versions(),
                "elite_pool": [(2., 1, [-1], 0)]}, checkpoint_path)
    engine = object.__new__(AlphaEngine)
    engine.holdout_start = "2024-01-01"
    with pytest.raises(ValueError, match="integer token IDs"):
        engine.load_checkpoint(str(checkpoint_path))

    monkeypatch.setattr(training_package, "PROJECT_ROOT", tmp_path)
    old = tmp_path / "checkpoints" / "ckpt_EXAMPLE_step_0017.pt"
    old.parent.mkdir()
    old.write_bytes(b"existing checkpoint")
    name = "ckpt_EXAMPLE_step_0001.pt"
    checkpoint = io.BytesIO()
    torch.save({"vocab_version": "old", "best_formula": [0]}, checkpoint)
    with pytest.raises(VocabVersionMismatchError):
        training_package.import_training_package(checkpoint.getvalue(), name)
    assert old.read_bytes() == b"existing checkpoint"
    assert not (tmp_path / "research_runs").exists()

    checkpoint = io.BytesIO()
    torch.save({**artifact_versions(), "best_formula": [0]}, checkpoint)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"format": "alphamaster_training_v1",
                    "symbol": "EXAMPLE", "checkpoint": f"checkpoints/{name}"}))
        zf.writestr(f"checkpoints/{name}", checkpoint.getvalue())
        zf.writestr("strategies/best_EXAMPLE.json", json.dumps({"formula": [0]}))
    with pytest.raises(VocabVersionMismatchError):
        training_package.import_training_package(archive.getvalue(), "training.zip")
    assert old.read_bytes() == b"existing checkpoint"
    assert not (tmp_path / "research_runs").exists()


def test_training_package_round_trip_accepts_normalized_checkpoint_name(tmp_path, monkeypatch):
    from web import training_package

    name = "ckpt_TEST_cash_step_0001.pt"
    original = tmp_path / name
    torch.save({**artifact_versions(), "best_formula": [0], "step": 1}, original)
    monkeypatch.setattr(training_package, "PROJECT_ROOT", tmp_path / "imported")
    monkeypatch.setattr(training_package, "_history_path", lambda _: tmp_path / "no_history.json")
    monkeypatch.setattr(training_package, "_load_strategy",
                        lambda _: {**artifact_versions(), "formula": [0]})
    monkeypatch.setattr(training_package, "checkpoint_glob", lambda _: [original])
    package, filename = training_package.build_training_export_zip("TEST.cash")
    monkeypatch.setattr(training_package, "checkpoint_glob", lambda _: [])
    result = training_package.import_training_package(package, filename, "TEST.cash")
    assert result["installed"] == [f"checkpoints/{name}", "strategies/best_TEST.cash.json"]
    artifact_dir = Path(result["artifact_dir"])
    assert artifact_dir.parent == tmp_path / "imported" / "research_runs"
    assert (artifact_dir / "checkpoints" / name).read_bytes() == original.read_bytes()
    assert load_strategy_file(artifact_dir / "strategies" / "best_TEST.cash.json")["formula"] == [0]


def test_development_role_and_path_are_validated_before_hashing(tmp_path, monkeypatch):
    import research

    monkeypatch.setattr(research, "sha256", lambda _: pytest.fail("invalid file must not be opened"))
    for path in ("final_holdout/TEST_H1.parquet", "train_validation/TEST_H1.parquet"):
        metadata = (tmp_path / path).with_suffix(".manifest.json")
        metadata.parent.mkdir(exist_ok=True)
        metadata.write_text(json.dumps({"role": "final_holdout", "protocol": research.PROTOCOL}))
        manifest = {"protocol": research.PROTOCOL,
                    "partitions": {"train_validation": {"path": path, "sha256": "unused"}}}
        with pytest.raises(ValueError):
            research.checked_partition(tmp_path, manifest, "train_validation")
    for role in ("validation", "final_holdout"):
        with pytest.raises(ValueError, match="cannot be passed to Training"):
            assert_training_only(SimpleNamespace(role=role))


def test_pruning_scores_and_correlation_are_invariant_to_future_ohlcv(tmp_path, monkeypatch):
    from tools import prune_features as pruning
    from research import PROTOCOL, sha256

    n = 400
    fold = training_fold(n, ModelConfig.WF_GAP)
    end = fold["train_end"]
    time = 1672531200 + np.arange(n) * 3600
    price = 100 + np.arange(n) * .05 + np.sin(np.arange(n) / 7)
    captured = []
    original_score, original_prune = pruning.score_all, pruning.prune

    def score(candidates, target, **kwargs):
        assert target.shape == (1, end) and kwargs["horizon"] == 2
        assert (target[:, -2:] == 0).all()
        rows = original_score(candidates, target, **kwargs)
        captured.append((target.clone(), rows))
        return rows

    def prune(rows, candidates, **kwargs):
        assert all(value.shape == (1, end - 2) for value in candidates.values())
        result = original_prune(rows, candidates, **kwargs)
        captured.append(result)
        return result

    monkeypatch.setattr(pruning, "score_all", score)
    monkeypatch.setattr(pruning, "prune", prune)
    monkeypatch.setattr(pruning, "_FEATURE_DEFS", [
        ("RET", "trend", lambda raw: raw["close"]),
        ("RET5", "trend", lambda raw: -raw["close"]),
    ])
    for scenario, scale in (("a", 1), ("b", 3)):
        root = tmp_path / scenario
        path = root / "train_validation" / "TEST_H1.parquet"
        path.parent.mkdir(parents=True)
        prices = price.copy()
        prices[end:] *= scale
        pd.DataFrame({"time": time, "open": prices, "close": prices,
                      "high": prices + 1, "low": prices - 1, "volume": 10.}).to_parquet(path)
        path.with_suffix(".manifest.json").write_text(
            json.dumps({"role": "train_validation", "protocol": PROTOCOL}))
        (root / "manifest.json").write_text(json.dumps({
            "protocol": PROTOCOL,
            "holdout_start": "2024-01-01",
            "train_validation_fold": fold,
            "partitions": {"train_validation": {"path": path.relative_to(root).as_posix(),
                                                "sha256": sha256(path)}},
        }))
        monkeypatch.setattr(pruning, "OUTPUT", root / "selected.json")
        monkeypatch.setattr(sys, "argv", ["prune_features.py", "--experiment", str(root)])
        pruning.main()

    torch.testing.assert_close(captured[0][0], captured[2][0], rtol=0, atol=0)
    assert captured[0][1] == captured[2][1]
    assert captured[1] == captured[3]
    expected = np.log(price[end - 1] / price[end - 2])
    assert captured[0][0][0, -3].item() == pytest.approx(expected)

    path = tmp_path / "a" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["train_validation_fold"]["train_end"] = fold["val_start"] + 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="frozen Train/Validation fold"):
        pruning.load_training_inputs(path.parent)
