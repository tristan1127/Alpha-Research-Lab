import json
from pathlib import Path
import subprocess
import sys

from model_core.config import ModelConfig
from model_core.vocab import artifact_versions
from tests.unit.test_research_isolation import frame


def test_web_training_uses_new_artifact_directory_and_progress(tmp_path, monkeypatch):
    import web.training_manager as manager_module
    import web.progress as progress
    import web.strategy_file as strategy
    calls = []

    class Process:
        pid = 123
        exit_code = None
        def __init__(self, cmd, **kwargs): calls.append((cmd, kwargs))
        def poll(self): return self.exit_code

    monkeypatch.setattr(manager_module.subprocess, "Popen", Process)
    monkeypatch.setattr(manager_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(manager_module, "LOG_DIR", tmp_path)
    monkeypatch.setattr(progress, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(progress, "STRATEGIES_DIR", tmp_path / "strategies")
    monkeypatch.setattr(progress, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(strategy, "STRATEGIES_DIR", tmp_path / "strategies")
    monkeypatch.setattr(ModelConfig, "TRAIN_STEPS", 2)
    monkeypatch.setattr(ModelConfig, "BATCH_SIZE", 8)
    manager = manager_module.TrainingManager()
    monkeypatch.setattr(manager_module, "training_manager", manager)
    monkeypatch.setattr(manager, "_record_session_time", lambda: None)
    old = tmp_path / "strategies/best_TEST.json"
    old.parent.mkdir()
    old.write_text('{"formula": [0], "best_score": 999}')
    source = tmp_path / "TEST_D1.parquet"
    data = frame()
    data[data.time < 1704067200].to_parquet(source)
    job = manager.start(str(source), "TEST", "D1")
    run = Path(job.artifact_dir)
    assert calls[0][1]["cwd"] == run
    assert Path(calls[0][0][2]) == tmp_path / "tools/train_file.py"
    metadata = json.loads((run / "web_run.json").read_text())
    assert {key: metadata[key] for key in artifact_versions()} == artifact_versions()
    assert calls[0][0][-4:] == ["--steps", "2", "--batch-size", "8"]
    (run / "strategies").mkdir()
    (run / "strategies/best_TEST.json").write_text(json.dumps({
        "symbol": "TEST", "formula": [0], "best_score": 2, **artifact_versions(),
        "data_file": str(source),
    }))
    (run / "training_history_TEST.json").write_text(json.dumps({"step": [0, 1], "best_score": [1, 2]}))
    result = progress.get_symbol_progress("TEST")
    assert result.current_step == result.train_steps == 2
    assert result.best_score == 2
    assert progress.get_strategy_for_export("TEST")["best_score"] == 2
    strategy.sync_best_strategy_for_symbol("TEST")
    manager._proc.exit_code = 0
    assert manager.status()["job"]["state"] == "completed"
    second = manager.start(str(source), "TEST", "D1", from_scratch=True)
    assert second.artifact_dir != str(run)
    assert old.read_text() == '{"formula": [0], "best_score": 999}'
    assert (run / "strategies/best_TEST.json").exists()
    manager._log_fp.close()


def test_web_worker_two_step_training_is_offline_and_isolated(tmp_path):
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "SMOKE_D1.parquet"
    data = frame()
    data[data.time < 1704067200].to_parquet(source)
    run = tmp_path / "isolated_run"
    run.mkdir()
    result = subprocess.run([
        sys.executable, str(root / "tools/train_file.py"), "--data-file", str(source),
        "--steps", "2", "--batch-size", "8", "--from-scratch",
    ], cwd=run, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert (run / "strategies/best_SMOKE.json").exists()
    assert (run / "checkpoints/ckpt_SMOKE_step_0002.pt").exists()
    assert not (tmp_path / "strategies").exists()
