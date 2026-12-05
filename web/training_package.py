"""Export / import training checkpoints as portable zip packages."""
from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from model_core.vocab import load_versioned_checkpoint
from web.progress import (
    PROJECT_ROOT,
    _decode_formula,
    _load_strategy,
    _safe_symbol_tag,
    _verify_training_strategy,
    checkpoint_glob,
    invalidate_checkpoint_cache,
    research_artifact_root,
)

_CKPT_NAME_RE = re.compile(r"^ckpt_(.+)_step_(\d+)\.pt$", re.IGNORECASE)


def _history_path(symbol: str) -> Path:
    return (research_artifact_root(symbol) or PROJECT_ROOT) / f"training_history_{symbol}.json"


def _symbol_from_ckpt_name(name: str) -> str | None:
    m = _CKPT_NAME_RE.match(Path(name).name)
    return m.group(1) if m else None


def _checkpoint_metadata(source: Path | io.BytesIO) -> dict[str, Any]:
    ckpt = load_versioned_checkpoint(source)
    step = int(ckpt.get("step", 0))
    symbol = ckpt.get("symbol")
    return {"step": step, "symbol": symbol, "best_score": ckpt.get("best_score")}


def build_training_export_zip(symbol: str) -> tuple[bytes, str]:
    ckpts = checkpoint_glob(symbol)
    if not ckpts:
        raise FileNotFoundError(f"未找到 {symbol} 的训练检查点，请先训练并保存 checkpoint")

    latest = ckpts[-1]
    _checkpoint_metadata(latest)

    strategy = _load_strategy(symbol)
    history_path = _history_path(symbol)

    step = int(re.search(r"_step_(\d+)\.pt$", latest.name).group(1))
    safe = symbol.replace(".", "_")
    zip_name = f"training_{safe}_step{step:04d}.zip"

    manifest = {
        "format": "alphamaster_training_v1",
        "symbol": symbol,
        "step": step,
        "checkpoint": f"checkpoints/{latest.name}",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "files": [f"checkpoints/{latest.name}"],
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(latest, f"checkpoints/{latest.name}")

        if strategy:
            strat_name = f"strategies/best_{symbol}.json"
            payload = dict(strategy)
            if payload.get("formula") and not payload.get("formula_decoded"):
                payload["formula_decoded"] = _decode_formula(payload["formula"])
            zf.writestr(strat_name, json.dumps(payload, ensure_ascii=False, indent=2))
            manifest["files"].append(strat_name)

        if history_path.exists():
            hist_name = f"training_history_{symbol}.json"
            zf.write(history_path, hist_name)
            manifest["files"].append(hist_name)

        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    return buf.getvalue(), zip_name


def _publish_import(symbol: str, step: int, files: dict[str, bytes]) -> dict[str, Any]:
    runs = PROJECT_ROOT / "research_runs"
    runs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".import_", dir=runs) as directory:
        staging = Path(directory)
        for member, data in files.items():
            dest = staging / member
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        (staging / "training_import.json").write_text(
            json.dumps({"symbol": symbol, "step": step}), encoding="utf-8"
        )
        published = staging.with_name(staging.name.removeprefix("."))
        staging.rename(published)
    return {"symbol": symbol, "step": step, "installed": list(files),
            "artifact_dir": str(published.resolve())}


def import_training_package(
    content: bytes,
    filename: str,
    expected_symbol: str | None = None,
) -> dict[str, Any]:
    name = Path(filename).name.lower()
    if name.endswith(".zip"):
        try:
            result = _import_zip(content, expected_symbol)
        except zipfile.BadZipFile as exc:
            raise ValueError("训练包 ZIP 损坏") from exc
    elif name.endswith(".pt"):
        result = _import_pt(content, filename, expected_symbol)
    else:
        raise ValueError("仅支持 .zip 训练包或 .pt 检查点文件")

    invalidate_checkpoint_cache()
    return {
        "ok": True,
        **result,
        "message": f"已导入 {result['symbol']} 的训练快照（step {result['step']}）",
    }


def _import_zip(content: bytes, expected_symbol: str | None) -> dict[str, Any]:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if "manifest.json" not in names:
            raise ValueError("训练包缺少 manifest.json")
        if len(names) != len(set(names)):
            raise ValueError("训练包含重复文件")

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if not isinstance(manifest, dict) or manifest.get("format") != "alphamaster_training_v1":
            raise ValueError("不支持的训练包格式")

        symbol = manifest.get("symbol") or ""
        ckpt_rel = manifest.get("checkpoint", "")
        if not isinstance(symbol, str) or not symbol or not isinstance(ckpt_rel, str):
            raise ValueError("训练包 manifest 不完整")

        if expected_symbol and symbol != expected_symbol:
            raise ValueError(
                f"训练包品种为 {symbol}，与当前选择的 {expected_symbol} 不一致"
            )

        if ckpt_rel not in names or not ckpt_rel.endswith(".pt"):
            raise ValueError("训练包缺少 manifest 指定的检查点")
        history_name = f"training_history_{symbol}.json"
        strategy_name = f"strategies/best_{symbol}.json"
        files = {}
        for member in names:
            if member == "manifest.json":
                continue
            path = Path(member)
            if path.is_absolute() or ".." in path.parts or member != path.as_posix():
                raise ValueError(f"无效的训练包路径 {member}")
            data = zf.read(member)
            if member.endswith(".pt") and path.parent == Path("checkpoints"):
                if _symbol_from_ckpt_name(member) not in (symbol, _safe_symbol_tag(symbol)):
                    raise ValueError(f"训练包检查点品种不符 {member}")
                _checkpoint_metadata(io.BytesIO(data))
            elif member == strategy_name:
                if _verify_training_strategy(json.loads(data)) is None:
                    continue
            elif member == history_name:
                history = json.loads(data)
                if not isinstance(history, dict) or any(
                    history.get(key) is not None and not isinstance(history[key], list)
                    for key in ("step", "best_score")
                ):
                    raise ValueError("训练包历史必须是包含曲线列表的 JSON 对象")
            else:
                raise ValueError(f"无效的训练包文件 {member}")
            files[member] = data
        step = int(manifest.get("step") or 0)

    return _publish_import(symbol, step, files)


def _import_pt(content: bytes, filename: str, expected_symbol: str | None) -> dict[str, Any]:
    ckpt_name = Path(filename).name
    symbol = _symbol_from_ckpt_name(ckpt_name)
    if not symbol:
        raise ValueError(f"无法从文件名识别品种: {ckpt_name}（须为 ckpt_品种_step_XXXX.pt）")

    if expected_symbol and symbol not in (expected_symbol, _safe_symbol_tag(expected_symbol)):
        raise ValueError(
            f"检查点品种为 {symbol}，与当前选择的 {expected_symbol} 不一致"
        )

    meta = _checkpoint_metadata(io.BytesIO(content))
    return _publish_import(expected_symbol or symbol, meta["step"], {f"checkpoints/{ckpt_name}": content})
