"""The audit log: security-relevant events, one JSON line each, never a secret or prompt text.

``server/audit/audit.jsonl`` (0600), rotated at 5 MB (``audit.1.jsonl`` ... ``audit.5.jsonl``).
Events include server start and stop, rejected keys (with the client address and the first
characters of what was sent, never the whole key), addresses blocked after repeated failures
(``address_blocked``), key creation and revocation (``asble server
keys create`` and ``revoke``), model loads, profile changes, router changes, external requests, the
kill switch, and tool calls (``tool_call``: the tool and what was decided, never the arguments or the
result; ``asble tools log`` lists them).  An entry names the API key involved as ``key_name``: a field called ``key``, like
every field whose name says it could hold a secret, is dropped.  Events written while the server
answers a request carry its ``request_id``, the value of the response's ``X-Request-ID`` header.

:meth:`AuditLog.search` reads the current file and the rotated ones, newest first, and filters by
event kind, time (``since``) and key name; ``asble server logs`` and the admin API use it.

:meth:`AuditLog.prune` removes events older than a number of days (the server's
``audit_retention_days``; 0, the default, keeps them).  Writing, rotating and pruning hold a lock on
``audit.lock`` as well as the in-process one, because the ``asble server keys`` commands write here
from another process while the server runs.
"""

from __future__ import annotations

import calendar
import contextlib
import json
import os
import re
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from foundation_model.services.paths import (
    PlatformError,
    append_private_line,
    file_lock,
    private_dir,
    write_private_text,
)

__all__ = ["AuditLog", "check_kinds", "parse_since", "redact"]

_SECRET_FIELDS = {"token", "key", "api_key", "authorization", "password", "secret", "hf_token", "content", "prompt",
                  "messages"}
ROTATE_BYTES = 5 * 1024 * 1024
KEEP = 5
_TS = "%Y-%m-%dT%H:%M:%SZ"
_AGO = re.compile(r"(\d{1,6})([mhdw])")
_KIND = re.compile(r"[a-z][a-z0-9_]{0,39}")


def _seconds(text: Any) -> float | None:
    try:
        return float(calendar.timegm(time.strptime(str(text), _TS)))
    except ValueError:
        return None


def parse_since(text: str, *, now: float | None = None) -> float:
    """The start of a search: ``30m``, ``12h``, ``1d`` or ``2w`` back from now, a UTC date
    (``2026-12-24``: the start of that day) or a UTC time (``2026-12-24T18:00:00Z``).  Unix seconds."""
    value = text.strip()
    ago = _AGO.fullmatch(value)
    if ago:
        current = time.time() if now is None else now
        return current - int(ago.group(1)) * {"m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}[ago.group(2)]
    for pattern in ("%Y-%m-%d", _TS):
        try:
            return float(calendar.timegm(time.strptime(value, pattern)))
        except ValueError:
            continue
    raise PlatformError(f"--since {text!r}: use 30m, 12h, 1d or 2w back from now, a UTC date such as 2026-12-24, "
                        "or a UTC time such as 2026-12-24T18:00:00Z")


def check_kinds(kinds: Iterable[str] | None) -> set[str] | None:
    """Event kinds to search for, checked (lower-case letters, digits and ``_``), or None for all."""
    wanted = {k.strip() for k in kinds or () if k.strip()}
    bad = sorted(k for k in wanted if not _KIND.fullmatch(k))
    if bad:
        raise PlatformError(f"not an event kind: {', '.join(bad)} (for example auth_failed or key_created)")
    return wanted or None


def _line_time(line: str) -> float | None:
    """The Unix time of one log line, or None when it has none that can be read."""
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return _seconds(event.get("ts")) if isinstance(event, dict) else None


def _newest_time(path: Path) -> float | None:
    """The time of a log file's newest readable event, else its modification time; None if it does
    not exist."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        modified = path.stat().st_mtime
    except FileNotFoundError:
        return None
    for line in reversed(lines):
        when = _line_time(line)
        if when is not None:
            return when
    return modified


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
            with file_lock(self.path):
                self._rotate()
                append_private_line(self.path, line)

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

    def prune(self, keep_days: float, *, now: float | None = None) -> dict[str, int]:
        """Remove the events older than ``keep_days`` days, and return how many rotated files were
        deleted and how many events were dropped from the current file.

        A rotated file is deleted once its newest event is older (a file without a readable time, once
        its modification time is).  In the current file, the older events at its start are dropped: the
        file is rewritten, mode 0600, and replaces the old one in one step.  A line without a readable
        time ends that run of older events, so it is kept.  0 keeps everything (rotation still keeps at
        most five rotated files)."""
        removed = {"files": 0, "events": 0}
        if keep_days <= 0:
            return removed
        cutoff = (time.time() if now is None else now) - float(keep_days) * 86400
        with self._lock:
            if not self.directory.is_dir():
                return removed
            with file_lock(self.path):
                for path in self.files()[1:]:
                    newest = _newest_time(path)
                    if newest is not None and newest < cutoff:
                        with contextlib.suppress(FileNotFoundError):
                            path.unlink()
                        removed["files"] += 1
                try:
                    lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
                except FileNotFoundError:
                    lines = []
                older = 0
                for line in lines:
                    when = _line_time(line)
                    if when is None or when >= cutoff:
                        break
                    older += 1
                if older:
                    write_private_text(self.path, "".join(lines[older:]))
                    removed["events"] = older
        return removed

    def tail(self, count: int = 50) -> list[dict[str, Any]]:
        """The latest ``count`` events, oldest first (reading on into the rotated files when needed)."""
        return self.search(limit=count)

    def files(self) -> list[Path]:
        """The log's files, newest first: ``audit.jsonl``, then ``audit.1.jsonl`` to ``audit.5.jsonl``."""
        return [self.path] + [self.directory / f"audit.{index}.jsonl" for index in range(1, KEEP + 1)]

    def search(self, *, kinds: Iterable[str] | None = None, since: float | None = None, key_name: str | None = None,
               limit: int = 50) -> list[dict[str, Any]]:
        """The newest ``limit`` events that match, oldest first.  ``kinds`` keeps those events (None: all),
        ``since`` (Unix seconds) those written then or later, and ``key_name`` those naming that key.
        A rotated file whose newest event is older than ``since`` ends the search: older files are older still."""
        wanted = check_kinds(kinds)
        limit = max(1, int(limit))
        found: list[dict[str, Any]] = []
        for path in self.files():
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except FileNotFoundError:
                continue
            newest: float | None = None
            for line in reversed(lines):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # a line cut short by a crash
                if not isinstance(event, dict):
                    continue
                when = _seconds(event.get("ts"))
                if newest is None and when is not None:
                    newest = when
                if since is not None and (when is None or when < since):
                    continue
                if wanted is not None and event.get("event") not in wanted:
                    continue
                if key_name is not None and event.get("key_name") != key_name:
                    continue
                found.append(event)
                if len(found) >= limit:
                    return found[::-1]
            if since is not None and newest is not None and newest < since:
                break
        return found[::-1]
