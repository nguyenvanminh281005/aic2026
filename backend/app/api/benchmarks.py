"""Latest benchmark report written by scripts/run_benchmark.py."""

import json

from fastapi import APIRouter, HTTPException

from backend.app.core.config import settings

router = APIRouter(tags=["benchmarks"])


@router.get("/benchmarks")
def benchmark_report() -> dict:
    path = settings.DATA_DIR / "benchmarks" / "report.json"
    if not path.is_file():
        raise HTTPException(404, "No benchmark report yet; run backend/scripts/run_benchmark.py")
    return json.loads(path.read_text(encoding="utf-8"))
