"""The audit log: security-relevant events, one JSON line each, never a secret or prompt text.

``server/audit/audit.jsonl`` (0600), rotated at 5 MB (``audit.1.jsonl`` ... ``audit.5.jsonl``).
Events include server start and stop, rejected keys (with the client address and the first
characters of what was sent, never the whole key), key creation and revocation (``asble server
keys create`` and ``revoke``), model loads, profile changes, router changes, external requests, the
kill switch, and tool calls (``tool_call``: the tool and what was decided, never the arguments or the
result; ``asble tools log`` lists them).  An entry names the API key involved as ``key_name``: a field called ``key``, like
every field whose name says it could hold a secret, is dropped.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from foundation_model.services.paths import private_dir

__all__ = ["AuditLog", "redact"]

_SECRET_FIELDS = {"token", "key", "api_key", "authorization", "password", "secret", "hf_token", "content", "prompt",
                  "messages"}
ROTATE_BYTES = 5 * 1024 * 1024
KEEP = 5


def redact(fields: dict[str, Any]) -> dict[str, Any]:
    """Drop every field whose name says it could hold a secret or a conversation."""
    return {k: v for k, v in fields.items() if k.lower() not in _SECRET_FIELDS}


class AuditLog:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / "audit.jsonl"
        self._lock = threading.Lock()

    def event(self, kind: str, **fields: Any) -> None:
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": kind, **redact(fields)}
        line = json.dumps(entry, sort_keys=True, default=str) + "\n"
        with self._lock:
            private_dir(self.directory)
            self._rotate()
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(line)

    def _rotate(self) -> None:
        try:
            if self.path.stat().st_size < ROTATE_BYTES:
                return
        except FileNotFoundError:
            return
        for index in range(KEEP - 1, 0, -1):
            older = self.directory / f"audit.{index}.jsonl"
            if older.exists():
                os.replace(older, self.directory / f"audit.{index + 1}.jsonl")
        os.replace(self.path, self.directory / "audit.1.jsonl")

    def tail(self, count: int = 50) -> list[dict[str, Any]]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        out = []
        for line in lines[-count:]:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out
