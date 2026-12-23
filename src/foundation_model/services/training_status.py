"""Read-only training status: the lock, the runs on disk, their approvals and their results.

Nothing here can start, resume or change training.  A run directory holds ``metrics.jsonl``
while it trains and ``training_summary.json`` once it has finished.  A run counts as *active*
when it has no summary yet and its metrics changed in the last ten minutes.  Starting a run
still needs everything ``docs/TRAINING_GUIDE.md`` lists, including an owner-signed approval
record for that exact run and configuration.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

__all__ = ["ENABLE_FLAGS", "LOCKED_MESSAGE", "find_run_dirs", "lock_status", "run_metrics", "run_report", "training_status"]

LOCKED_MESSAGE = "TRAINING LOCKED: Explicit owner approval is required. No training has been started."
ENABLE_FLAGS = ("TRAINING_ENABLED", "TOKENIZER_TRAINING_ENABLED", "DATASET_DOWNLOAD_ENABLED", "RL_ENABLED",
                "DISTRIBUTED_TRAINING_ENABLED")
ACTIVE_SECONDS = 600


def lock_status() -> dict[str, Any]:
    flags = {name: os.environ.get(name, "") == "true" for name in ENABLE_FLAGS}
    hard = os.environ.get("FM_TRAINING_HARD_LOCK", "") not in ("", "0")
    return {"locked": hard or not flags["TRAINING_ENABLED"], "hard_lock": hard, "flags": flags,
            "message": LOCKED_MESSAGE, "requires": "an owner-signed approval record for the exact run and configuration "
                                                  "(docs/TRAINING_GUIDE.md)"}


def find_run_dirs(extra: list[Path] | None = None) -> list[Path]:
    """Run directories under ``$ASBLE_RUNS_DIR``, ``./artifacts/runs`` and the repository's own."""
    roots: list[Path] = list(extra or [])
    if os.environ.get("ASBLE_RUNS_DIR"):
        roots.append(Path(os.environ["ASBLE_RUNS_DIR"]).expanduser())
    roots.append(Path.cwd() / "artifacts" / "runs")
    roots.append(Path(__file__).resolve().parents[3] / "artifacts" / "runs")
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        for child in sorted(resolved.iterdir()):
            if child.is_dir() and ((child / "metrics.jsonl").exists() or (child / "training_summary.json").exists()):
                found.append(child)
    return found


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _approval(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir.parent / f"{run_dir.name}.approval.yaml"
    if not path.is_file():
        return None
    try:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a broken record is reported as unreadable
        return {"file": path.name, "readable": False}
    if not isinstance(data, dict):
        return {"file": path.name, "readable": False}
    return {"file": path.name, "readable": True, "approved": bool(data.get("approved")),
            "approved_at": str(data.get("approved_at") or ""), "expires_at": str(data.get("expires_at") or ""),
            "stage": data.get("stage"), "config_sha256": data.get("config_sha256")}


def run_metrics(run_dir: Path, *, last: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with open(run_dir / "metrics.jsonl", encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    rows.append(item)
    except OSError:
        return []
    return rows[-last:] if last else rows


def run_report(run_dir: Path) -> dict[str, Any]:
    summary = _read_json(run_dir / "training_summary.json")
    metrics_path = run_dir / "metrics.jsonl"
    try:
        changed = metrics_path.stat().st_mtime
    except OSError:
        changed = None
    active = summary is None and changed is not None and time.time() - changed < ACTIVE_SECONDS
    checkpoints = sorted(p.name for p in (run_dir / "checkpoints").iterdir()) if (run_dir / "checkpoints").is_dir() else []
    report: dict[str, Any] = {"run_id": run_dir.name, "path": str(run_dir), "state": "active" if active else
                              ("finished" if summary else "stopped (no summary)"), "checkpoints": checkpoints,
                              "approval": _approval(run_dir)}
    if summary:
        for key in ("stage", "steps_completed", "tokens_seen", "stopped_because", "started_at", "finished_at",
                    "last_loss", "best_eval_loss", "mean_tokens_per_second", "warnings"):
            if key in summary:
                report[key] = summary[key]
        for key in ("best_checkpoint", "final_checkpoint", "original_checkpoint"):
            if summary.get(key):
                report[key] = Path(str(summary[key])).name
    else:
        tail = run_metrics(run_dir, last=1)
        if tail:
            report["last_metrics"] = tail[-1]
    return report


def training_status(extra: list[Path] | None = None) -> dict[str, Any]:
    runs = [run_report(d) for d in find_run_dirs(extra)]
    return {"lock": lock_status(), "runs": runs, "active_runs": [r["run_id"] for r in runs if r["state"] == "active"],
            "note": "read-only: this reports runs; it cannot start, resume or change one"}
