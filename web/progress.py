"""Read training progress from checkpoints and strategy files."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model_core.config import ModelConfig
from model_core.vocab import (
    FORMULA_VOCAB, load_strategy_file, load_versioned_checkpoint, verify_artifact_versions, verify_strategy_artifact,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
STRATEGIES_DIR = PROJECT_ROOT / "strategies"


def research_artifact_root(symbol: str) -> Path | None:
    """Locate the current Web run or an imported snapshot for this symbol."""
    from web.training_manager import JobState, training_manager
    from web.settings import load_settings

    runs = (PROJECT_ROOT / "research_runs").resolve()
    job = training_manager._job
    job_root = Path(job.artifact_dir) if job and job.symbol == symbol and job.artifact_dir else None
    candidate = job_root
    if candidate is None:
        saved = load_settings().get("last_strategy_file")
        candidate = Path(saved).parent.parent if saved else None

    def marker_time(marker: Path) -> int:
        if not marker.resolve().is_relative_to(runs):
            return -1
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("symbol") == symbol:
                return marker.stat().st_mtime_ns
        except (OSError, ValueError):
            pass
        return -1

    current_time = marker_time(candidate / "web_run.json") if candidate else -1
    if current_time < 0:
        candidate = None
    if candidate is not None and candidate == job_root and job.state == JobState.RUNNING:
        return candidate

    markers = runs.glob("import_*/training_import.json")
    newest = max(((marker_time(marker), marker.parent) for marker in markers),
                 key=lambda entry: entry[0], default=(-1, None))
    return newest[1] if newest[0] > current_time else candidate


def _safe_symbol_tag(symbol: str) -> str:
    return symbol.replace(".", "_")


def checkpoint_glob(symbol: str) -> list[Path]:
    root = research_artifact_root(symbol)
    directory = root / "checkpoints" if root else CHECKPOINT_DIR
    tag = _safe_symbol_tag(symbol)
    patterns = [
        f"ckpt_{symbol}_step_*.pt",
        f"ckpt_{tag}_step_*.pt",
    ]
    found: list[Path] = []
    for pattern in patterns:
        found.extend(directory.glob(pattern))
    return sorted(set(found), key=lambda p: p.stat().st_mtime)


def _step_from_name(path: Path) -> int:
    m = re.search(r"_step_(\d+)\.pt$", path.name)
    return int(m.group(1)) if m else 0


@dataclass
class SymbolProgress:
    symbol: str
    train_steps: int
    current_step: int
    best_score: float | None
    best_formula: list[int] | None
    formula_decoded: str | None
    has_strategy: bool
    strategy_score: float | None
    checkpoint_path: str | None
    checkpoint_mtime: float | None
    history: dict[str, Any] | None

    @property
    def progress_pct(self) -> float:
        if self.train_steps <= 0:
            return 0.0
        return min(100.0, 100.0 * self.current_step / self.train_steps)

    @property
    def status(self) -> str:
        if self.current_step >= self.train_steps and self.has_strategy:
            return "completed"
        if self.current_step > 0:
            return "in_progress"
        if self.has_strategy:
            return "strategy_only"
        return "idle"


_ckpt_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def invalidate_checkpoint_cache() -> None:
    _ckpt_cache.clear()


def _load_checkpoint_meta(path: Path) -> dict[str, Any]:
    mtime = path.stat().st_mtime
    key = str(path)
    cached = _ckpt_cache.get(key)
    if cached and cached[0] == mtime:
        return cached[1]

    ckpt = load_versioned_checkpoint(path)
    meta = {
        "step": int(ckpt.get("step", _step_from_name(path))),
        "best_score": ckpt.get("best_score"),
        "best_formula": ckpt.get("best_formula"),
        "training_history": ckpt.get("training_history") or {},
    }
    _ckpt_cache[key] = (mtime, meta)
    return meta


def _decode_formula(tokens: list[int] | None) -> str | None:
    if not tokens:
        return None
    names = FORMULA_VOCAB.token_names
    try:
        return " → ".join(names[t] for t in tokens)
    except (IndexError, TypeError):
        return str(tokens)


def _finite_score(score: float | None) -> float | None:
    return score if score is None or math.isfinite(score) else None


def _verify_training_strategy(data) -> dict[str, Any] | None:
    # The training writer emits an explicit null before it has a champion.
    if (isinstance(data, dict) and "formula" in data and data["formula"] is None
            and data.get("formula_tokens") is None):
        verify_artifact_versions(data)
        return None
    return verify_strategy_artifact(data)


def _load_strategy(symbol: str) -> dict[str, Any] | None:
    root = research_artifact_root(symbol)
    path = (root / "strategies" if root else STRATEGIES_DIR) / f"best_{symbol}.json"
    try:
        return _verify_training_strategy(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None


def _pick_training_history(
    file_history: dict[str, Any] | None,
    ckpt_history: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """取步数更多的那份历史，避免旧 checkpoint 覆盖较新的 json 曲线。"""
    if not file_history and not ckpt_history:
        return None
    if not file_history:
        return ckpt_history
    if not ckpt_history:
        return file_history
    file_n = len(file_history.get("step") or [])
    ckpt_n = len(ckpt_history.get("step") or [])
    return file_history if file_n >= ckpt_n else ckpt_history


def get_symbol_progress(symbol: str) -> SymbolProgress:
    train_steps = ModelConfig.TRAIN_STEPS
    root = research_artifact_root(symbol) or PROJECT_ROOT
    if (root / "web_run.json").exists():
        train_steps = int(json.loads((root / "web_run.json").read_text())["steps"])
    try:
        strategy = _load_strategy(symbol)
    except (ValueError, OSError):
        strategy = None
    ckpts = checkpoint_glob(symbol)

    current_step = 0
    best_score = None
    best_formula = None
    history: dict[str, Any] | None = None
    ckpt_path: str | None = None
    ckpt_mtime: float | None = None

    hist_file = root / f"training_history_{symbol}.json"
    file_history: dict[str, Any] | None = None
    if hist_file.exists():
        try:
            file_history = json.loads(hist_file.read_text(encoding="utf-8"))
            steps = file_history.get("step") or []
            if steps:
                # history 存的是 0 起算的训练步索引，展示与日志 [N/5000] 对齐用 N
                current_step = max(current_step, int(steps[-1]) + 1)
            bests = file_history.get("best_score") or []
            if bests and bests[-1] is not None:
                best_score = float(bests[-1])
            history = file_history
        except (AttributeError, OSError, TypeError, ValueError):
            file_history = None

    if ckpts:
        latest = ckpts[-1]
        ckpt_path = str(latest.relative_to(PROJECT_ROOT)).replace("\\", "/")
        ckpt_mtime = latest.stat().st_mtime
        try:
            meta = _load_checkpoint_meta(latest)
            current_step = max(current_step, int(meta["step"]))
            if meta.get("best_score") is not None:
                best_score = float(meta["best_score"])
            best_formula = meta.get("best_formula")
            history = _pick_training_history(file_history, meta.get("training_history"))
        except Exception:
            current_step = max(current_step, _step_from_name(latest))

    if strategy:
        if best_score is None and strategy.get("best_score") is not None:
            best_score = float(strategy["best_score"])
        if best_formula is None and strategy.get("formula"):
            best_formula = strategy["formula"]

    if history is not None:
        history = {
            name: [_finite_score(value) if isinstance(value, float) else value for value in values]
            if isinstance(values, list) else values
            for name, values in history.items()
        }
    strategy_score = strategy.get("best_score") if strategy else None
    return SymbolProgress(
        symbol=symbol,
        train_steps=train_steps,
        current_step=current_step,
        best_score=_finite_score(best_score),
        best_formula=best_formula,
        formula_decoded=_decode_formula(best_formula),
        has_strategy=strategy is not None,
        strategy_score=_finite_score(float(strategy_score)) if strategy_score is not None else None,
        checkpoint_path=ckpt_path,
        checkpoint_mtime=ckpt_mtime,
        history=history,
    )


def get_strategy_for_export(symbol: str) -> dict[str, Any]:
    data = _load_strategy(symbol)
    if not data:
        raise FileNotFoundError(f"未找到 {symbol} 的策略，请先完成训练")
    out = dict(data)
    formula = out.get("formula")
    if formula and not out.get("formula_decoded"):
        out["formula_decoded"] = _decode_formula(formula)
    return out


def build_strategy_export_filename(
    symbol: str,
    step: int,
    score: float | None,
) -> str:
    """e.g. strategy_ADAUSD_step0084_score2.4021.json"""
    safe = symbol.replace(".", "_")
    step_part = f"step{max(0, int(step)):04d}"
    if score is not None:
        return f"strategy_{safe}_{step_part}_score{float(score):.4f}.json"
    return f"strategy_{safe}_{step_part}.json"


def list_strategies() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not STRATEGIES_DIR.exists():
        return rows
    for path in sorted(STRATEGIES_DIR.glob("best_*.json")):
        try:
            data = load_strategy_file(path)
        except (ValueError, OSError):
            continue
        formula = data.get("formula")
        rows.append({
            "file": path.name,
            "symbol": data.get("symbol") or path.stem.replace("best_", "", 1),
            "timeframe": data.get("timeframe"),
            "best_score": data.get("best_score"),
            "formula_decoded": data.get("formula_decoded") or _decode_formula(formula),
            "train_steps": data.get("train_steps"),
            "mode": data.get("mode"),
        })
    return rows
