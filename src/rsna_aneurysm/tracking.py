"""実験結果の記録（experiments/results.jsonl に1行ずつ追記）。"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_RESULTS = Path("experiments/results.jsonl")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def log_result(
    *,
    experiment: str,
    cv_score: float | None,
    fold_scores: list[float] | None = None,
    label_aucs: dict[str, float] | None = None,
    config: dict[str, Any] | None = None,
    runtime_sec: float | None = None,
    status: str = "ok",
    notes: str = "",
    results_path: Path = DEFAULT_RESULTS,
) -> dict[str, Any]:
    """status: "ok" / "failed" / "suspicious"（CVが急に跳ねたなど、確認が必要なもの）"""
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    dirty = _git("status", "--porcelain")
    record = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "experiment": experiment,
        "status": status,
        "cv_score": cv_score,
        "fold_scores": fold_scores,
        "label_aucs": label_aucs,
        "runtime_sec": runtime_sec,
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": None if dirty is None else bool(dirty),
        "config": config,
        "notes": notes,
    }
    with results_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_results(results_path: Path = DEFAULT_RESULTS) -> list[dict[str, Any]]:
    results_path = Path(results_path)
    if not results_path.exists():
        return []
    return [
        json.loads(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
