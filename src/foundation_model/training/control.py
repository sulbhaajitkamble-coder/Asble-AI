"""Stopping a training run gracefully: a stop-file request plus SIGINT/SIGTERM handling.

``fm train stop --output-dir DIR`` (or :func:`request_stop`) writes ``DIR/STOP``.  A running
trainer checks for it after every optimizer step, saves a checkpoint and finishes with
``stopped_because: stop_requested``.  The first SIGINT or SIGTERM does the same; a second one
restores the previous handler and re-raises the signal, for an operator who wants to kill
the process now (the newest complete checkpoint stays usable: checkpoints are written to a
temporary directory and renamed only when complete).

A stop request left over from an earlier process is archived when a run starts rather than
obeyed, so a stopped run can be resumed without manual cleanup.
"""

from __future__ import annotations

import json
import signal
import threading
from pathlib import Path
from types import FrameType
from typing import Any

from foundation_model.core.metadata import utc_now_iso

STOP_FILE = "STOP"


def request_stop(output_dir: str | Path, reason: str = "") -> Path:
    root = Path(output_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} does not exist; pass the run's output_dir")
    path = root / STOP_FILE
    path.write_text(json.dumps({"requested_at": utc_now_iso(), "reason": reason}) + "\n", encoding="utf-8")
    return path


def pending_stop_request(output_dir: str | Path) -> dict[str, Any] | None:
    path = Path(output_dir) / STOP_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    except json.JSONDecodeError:
        data = {}
    return data if isinstance(data, dict) else {}


class StopController:
    """Watches for a stop file and termination signals during one training process."""

    def __init__(self, output_dir: str | Path, *, handle_signals: bool = True) -> None:
        self.output_dir = Path(output_dir)
        self.handle_signals = handle_signals
        self.signal_name: str | None = None
        self.archived: str | None = None
        self._previous: dict[int, Any] = {}

    def start(self) -> StopController:
        stale = self.output_dir / STOP_FILE
        if stale.is_file():
            target = self.output_dir / f"{STOP_FILE}.{utc_now_iso().replace(':', '')}.archived"
            stale.rename(target)
            self.archived = target.name
        if self.handle_signals and threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                self._previous[signum] = signal.signal(signum, self._on_signal)
        return self

    def _on_signal(self, signum: int, _frame: FrameType | None) -> None:
        if self.signal_name is not None:  # second signal: stop waiting for a graceful exit
            self.close()
            signal.raise_signal(signum)
            return
        self.signal_name = signal.Signals(signum).name

    def stop_reason(self) -> str | None:
        if self.signal_name is not None:
            return f"stop_requested:{self.signal_name}"
        if (self.output_dir / STOP_FILE).is_file():
            return "stop_requested:stop_file"
        return None

    def close(self) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._previous.clear()

    def __enter__(self) -> StopController:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = ["STOP_FILE", "StopController", "pending_stop_request", "request_stop"]
