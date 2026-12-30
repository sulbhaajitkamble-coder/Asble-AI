"""Saved ``asble bench`` results, to compare machines, models and program versions.

``asble bench --save`` appends one line of JSON to ``bench_history.jsonl`` in the Asble home:
when, which machine (its name, processor, threads, memory and system), which program, Python and
PyTorch versions, which model, precision and adapter, the token counts and the speeds measured.
It holds no prompt or answer text: the benchmark reads a fixed English sample, and only the
number of tokens is kept.  ``asble bench --history`` lists the saved results.

A result is compared with the last saved one that matches it: the same machine name, model,
precision, adapter and thread count.  Speeds measured while other programs ran are slower, and
the comparison says only what was measured, not why it changed.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["HISTORY_FILE", "SAME", "describe_change", "history_path", "load", "matching", "previous", "record",
           "save"]

HISTORY_FILE = "bench_history.jsonl"
SAME = ("machine_name", "model", "precision", "adapter", "threads")  # what a comparison holds fixed


def history_path(home: Path) -> Path:
    return Path(home) / HISTORY_FILE


def record(measured: dict[str, Any], *, model: Any, host: Any, threads: int, label: str | None = None,
           when: datetime | None = None) -> dict[str, Any]:
    """One history entry for a measurement of ``model`` (a loaded model) on ``host`` (``system.Machine``)."""
    from foundation_model import __version__

    torch_version = None
    with contextlib.suppress(Exception):
        import torch

        torch_version = str(torch.__version__)
    adapter = model.adapter or {}
    return {
        "time": (when or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "machine_name": label or platform.node() or "this computer",
        "machine": {"system": host.system, "cpu": host.cpu, "cores": host.cores,
                    "memory_total_bytes": host.memory_total, "features": list(host.features)},
        "asble_version": __version__,
        "python": platform.python_version(),
        "torch": torch_version,
        "model": model.name,
        "precision": model.precision,
        "adapter": adapter.get("name"),
        "threads": int(threads),
        **{key: measured[key] for key in ("prompt_tokens", "new_tokens", "written_tokens", "reading_seconds",
                                          "writing_seconds", "reading_tokens_per_second",
                                          "writing_tokens_per_second")},
        "peak_memory_bytes": measured.get("peak_memory_bytes"),  # the process's most, model loaded (None: unknown)
        "estimated_memory_bytes": measured.get("estimated_memory_bytes"),  # the server's estimate, same conversation
    }


def save(home: Path, entry: dict[str, Any]) -> Path:
    """Append ``entry`` to the history (readable by this user only) and return the file."""
    path = history_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    return path


def load(home: Path) -> list[dict[str, Any]]:
    """The saved results, oldest first.  A line that is not a JSON object is skipped, so one broken
    line (a disk that filled up while it was written) does not hide the others."""
    try:
        lines = history_path(home).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    entries = []
    for line in lines:
        with contextlib.suppress(ValueError):
            value = json.loads(line)
            if isinstance(value, dict):
                entries.append(value)
    return entries


def matching(entries: Iterable[dict[str, Any]], model: str | None = None,
             machine: str | None = None) -> list[dict[str, Any]]:
    return [e for e in entries if (model is None or e.get("model") == model)
            and (machine is None or e.get("machine_name") == machine)]


def newest(entries: Iterable[dict[str, Any]], model: str, precision: str | None = None) -> dict[str, Any] | None:
    """The last saved result for ``model``, at ``precision`` unless that is None or ``auto`` (a profile
    that lets the memory free at load time choose), or None when there is none."""
    found = None
    for candidate in entries:
        if candidate.get("model") == model and (precision in (None, "auto") or candidate.get("precision") == precision):
            found = candidate
    return found


def summary(entry: dict[str, Any]) -> dict[str, Any]:
    """What a profile listing shows of a saved result: the two speeds and how and where they were measured."""
    return {key: entry.get(key) for key in ("reading_tokens_per_second", "writing_tokens_per_second", "precision",
                                            "adapter", "threads", "machine_name", "time")}


def previous(entries: Iterable[dict[str, Any]], entry: dict[str, Any]) -> dict[str, Any] | None:
    """The last saved result measured like ``entry`` (see ``SAME``), or None."""
    found = None
    for candidate in entries:
        if candidate is not entry and all(candidate.get(k) == entry.get(k) for k in SAME):
            found = candidate
    return found


def describe_change(entry: dict[str, Any], before: dict[str, Any]) -> str:
    """How ``entry``'s speeds compare with ``before``'s, in words."""
    parts = []
    for key, name in (("reading_tokens_per_second", "reading"), ("writing_tokens_per_second", "writing")):
        new, old = entry.get(key), before.get(key)
        if isinstance(new, (int, float)) and isinstance(old, (int, float)) and old > 0:
            parts.append(f"{name} {(new - old) / old * 100:+.0f}%")
    when = str(before.get("time", "?"))[:16].replace("T", " ")
    version = before.get("asble_version")
    same_version = version == entry.get("asble_version")
    return (f"{', '.join(parts) or 'no comparable speeds'} against the result saved {when} UTC"
            + ("" if same_version else f" with version {version}"))
