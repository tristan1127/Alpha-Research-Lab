"""Synthetic-only V1 endpoints inside the existing loopback console."""
import hashlib
from pathlib import Path

from fastapi import APIRouter, HTTPException

from data_pipeline.sources.common import encoded
from research_platform.demo import load_report, run_demo, source_identity

router = APIRouter(prefix="/api/v1")
DEMO_ROOT = Path(__file__).resolve().parents[1] / "research_runs/web/v1-synthetic"


def demo_directory():
    # Keep reports from earlier source versions; never rewrite their frozen config.
    version = hashlib.sha256(encoded(source_identity())).hexdigest()[:16]
    return DEMO_ROOT / version


@router.get("/report")
def report():
    directory = demo_directory()
    if not (directory / "report.json").exists():
        return {"status": "not_run", "scope": "synthetic_only"}
    try:
        return load_report(directory)
    except (ValueError, OSError, KeyError) as exc:
        raise HTTPException(409, "Demo report failed integrity verification; inspect the local run.") from exc


@router.post("/demo")
def demo():
    try:
        return run_demo(demo_directory(), resume=True)
    except (ValueError, OSError) as exc:
        raise HTTPException(409, str(exc)) from exc
