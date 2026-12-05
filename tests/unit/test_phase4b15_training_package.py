"""Web archive compatibility and failed-import preservation on temporary files."""
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest
import torch

from model_core.vocab import artifact_versions
from web import progress, strategy_file, training_package, training_manager


SYMBOL = "TEST.cash"
CKPT = "checkpoints/ckpt_TEST_cash_step_0007.pt"
STRAT = f"strategies/best_{SYMBOL}.json"
HISTORY = f"training_history_{SYMBOL}.json"


def checkpoint(step, formula):
    buffer = io.BytesIO()
    score = 2. if formula else -float("inf")
    torch.save({**artifact_versions(), "step": step, "best_formula": formula,
                "best_score": score, "training_history": {"step": [step - 1], "best_score": [score]}},
               buffer)
    return buffer.getvalue()


def package(*, formula, history=None):
    data = checkpoint(7, formula)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(CKPT, data)
        archive.writestr(STRAT, json.dumps({"symbol": SYMBOL, **artifact_versions(),
                                          "formula": formula, "best_score": 2.}))
        if history is not None:
            archive.writestr(HISTORY, json.dumps(history))
        archive.writestr("manifest.json", json.dumps({
            "format": "alphamaster_training_v1", "symbol": SYMBOL, "checkpoint": CKPT, "step": 7,
        }))
    return buffer.getvalue()


@pytest.fixture
def previous_run(tmp_path, monkeypatch):
    monkeypatch.setattr(training_package, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(progress, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(progress, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(progress, "STRATEGIES_DIR", tmp_path / "strategies")
    run = tmp_path / "research_runs" / "run_previous"
    run.mkdir(parents=True)
    marker = run / "web_run.json"
    marker.write_text(json.dumps({"symbol": SYMBOL, "steps": 20}))
    os.utime(marker, (1600000000, 1600000000))
    job = SimpleNamespace(symbol=SYMBOL, artifact_dir=str(run),
                          state=training_manager.JobState.COMPLETED)
    monkeypatch.setattr(training_manager.training_manager, "_job", job)
    originals = {
        run / "checkpoints/ckpt_TEST.cash_step_0017.pt": checkpoint(17, [0]),
        run / STRAT: json.dumps({**artifact_versions(), "formula": [0]}).encode(),
        run / HISTORY: b'{"step":[16]}',
        tmp_path / CKPT: b"existing legacy checkpoint",
        tmp_path / STRAT: b"existing legacy strategy",
    }
    for path, data in originals.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return run, job, originals


@pytest.mark.parametrize("format", ["pt", "zip"])
@pytest.mark.parametrize("failure", ["write", "publish"])
def test_import_failure_preserves_every_existing_artifact(tmp_path, monkeypatch, previous_run,
                                                          format, failure):
    previous, _, originals = previous_run
    rename, write_bytes = Path.rename, Path.write_bytes

    def fail_rename(path, destination):
        if path.name.startswith(".import_"):
            assert (path / CKPT).exists()
            raise OSError("publish fault")
        return rename(path, destination)

    def fail_write(path, data):
        if any(part.startswith(".import_") for part in path.parts):
            raise OSError("write fault")
        return write_bytes(path, data)

    if failure == "write":
        monkeypatch.setattr(Path, "write_bytes", fail_write)
    else:
        monkeypatch.setattr(Path, "rename", fail_rename)
    data, name = (checkpoint(7, [1]), Path(CKPT).name) if format == "pt" else (package(formula=[1]), "train.zip")

    with pytest.raises(OSError, match=f"{failure} fault"):
        training_package.import_training_package(data, name, SYMBOL)
    assert progress.research_artifact_root(SYMBOL) == previous
    assert list((tmp_path / "research_runs").iterdir()) == [previous]
    for path, data in originals.items():
        assert path.read_bytes() == data


@pytest.mark.parametrize("format", ["pt", "zip"])
def test_import_snapshot_is_visible_and_retains_the_previous_run(previous_run, format):
    previous, job, originals = previous_run
    data, name = (checkpoint(7, [1]), Path(CKPT).name) if format == "pt" else (package(formula=[1]), "train.zip")
    result = training_package.import_training_package(data, name, SYMBOL)
    new = Path(result["artifact_dir"])
    assert result["symbol"] == SYMBOL and result["step"] == 7
    assert new.parent == previous.parent and new != previous
    assert (new / CKPT).is_file()
    assert progress.research_artifact_root(SYMBOL) == new
    assert progress.get_symbol_progress(SYMBOL).current_step == 7
    assert progress.get_symbol_progress(SYMBOL).best_formula == [1]
    for path, data in originals.items():
        assert path.read_bytes() == data

    job.state = training_manager.JobState.RUNNING
    assert progress.research_artifact_root(SYMBOL) == previous


def test_current_no_champion_placeholder_allows_checkpoint_export_and_import(previous_run):
    from fastapi.responses import JSONResponse
    from web.app import api_symbol

    run, _, _ = previous_run
    (run / "checkpoints/ckpt_TEST.cash_step_0017.pt").write_bytes(checkpoint(17, None))
    (run / STRAT).write_text(json.dumps({**artifact_versions(), "formula": None}))
    with pytest.raises(ValueError, match="integer token IDs"):
        strategy_file.inspect_strategy_file(str(run / STRAT))
    assert strategy_file.sync_best_strategy_for_symbol(SYMBOL) is None

    data, _ = training_package.build_training_export_zip(SYMBOL)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert "checkpoints/ckpt_TEST.cash_step_0017.pt" in archive.namelist()
        assert STRAT not in archive.namelist()
    result = training_package.import_training_package(package(formula=None), "old_export.zip", SYMBOL)
    assert result["installed"] == [CKPT]
    payload = json.loads(JSONResponse(api_symbol(SYMBOL)).body)
    assert payload["best_formula"] is None and payload["best_score"] is None
    assert payload["history"]["best_score"] == [None]


@pytest.mark.parametrize("history", [[], {"step": 17}, {"best_score": 2.}])
def test_invalid_import_history_is_rejected_before_publication(previous_run, history):
    old, _, originals = previous_run
    with pytest.raises(ValueError, match="JSON"):
        training_package.import_training_package(package(formula=[1], history=history), "train.zip", SYMBOL)
    assert progress.research_artifact_root(SYMBOL) == old
    assert list(old.parent.iterdir()) == [old]
    for path, data in originals.items():
        assert path.read_bytes() == data
