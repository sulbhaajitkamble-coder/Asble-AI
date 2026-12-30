"""The audit log: security-relevant events, one JSON line each, never a secret or prompt text.

``server/audit/audit.jsonl`` (0600), rotated at 5 MB (``audit.1.jsonl`` ... ``audit.5.jsonl``).
Events include server start and stop, rejected keys (with the client address and the first
characters of what was sent, never the whole key), addresses blocked after repeated failures
(``address_blocked``), key creation and revocation (``asble server
keys create`` and ``revoke``), model loads, profile changes, router changes, external requests, the
kill switch, tool calls (``tool_call``: the tool and what was decided, never the arguments or the
result; ``asble tools log`` lists them), and changes made with commands on the server itself
(``admin_command``, :func:`admin_command`).  An entry names the API key involved as ``key_name``: a field called ``key``, like
every field whose name says it could hold a secret, is dropped.  Events written while the server
answers a request carry its ``request_id``, the value of the response's ``X-Request-ID`` header.

:meth:`AuditLog.search` reads the current file and the rotated ones, newest first, and filters by
event kind, time (``since``) and key name; ``asble server logs`` and the admin API use it.

:meth:`AuditLog.prune` removes events older than a number of days (the server's
``audit_retention_days``; 0, the default, keeps them).  Writing, rotating and pruning hold a lock on
``audit.lock`` as well as the in-process one, because the ``asble server keys`` commands write here
from another process while the server runs.

Each line carries ``prev``, the SHA-256 of the line written before it (its bytes as stored, without the
line break; ``null`` on the log's first line), also across rotated files.  Changing, removing or adding
a line therefore breaks the chain at the next line, and :meth:`AuditLog.verify` (``asble server logs
verify``) finds where.  It cannot see the end of the log cut off, or the whole log rewritten by someone
who also recomputes the hashes: for that, note the newest line's hash (``verify`` prints it), and a later
``verify --head HASH`` checks that the line is still there, which pins every line up to it.
:meth:`AuditLog.export` writes the lines of a period to a file, byte for byte, so that the excerpt's
chain can be checked too.  :meth:`AuditLog.search` leaves ``prev`` out of the events it returns.

With the server setting ``audit_journal`` (off by default) each event is also sent to the system
journal (journald), with the same fields: ``journalctl -t asble`` lists them, ``journalctl
ASBLE_EVENT=key_created`` one kind.  ``ASBLE_PREV`` is an independent copy of the chain.  The copy goes through journald's own socket with its native
protocol, without waiting: the file stays the record, and a copy that journald does not take at once
(or a machine without journald) is skipped.  An :class:`AuditLog` made without ``journal=`` reads the
setting from the server settings beside its folder (``server/server.json``), so the ``asble server
keys`` commands copy their events too.
"""

from __future__ import annotations

import calendar
import contextlib
import hashlib
import json
import os
import re
import socket
import struct
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.services.paths import (
    Home,
    PlatformError,
    append_private_line,
    file_lock,
    private_dir,
    write_private_text,
)

__all__ = ["CHAIN_FIELD", "JOURNAL_SOCKET", "AuditLog", "ChainCheck", "actor", "admin_command", "check_chain",
           "check_kinds", "journal_datagram", "line_hash", "parse_since", "parse_until", "redact"]

_SECRET_FIELDS = {"token", "key", "api_key", "authorization", "password", "secret", "hf_token", "content", "prompt",
                  "messages"}
ROTATE_BYTES = 5 * 1024 * 1024
KEEP = 5
_TS = "%Y-%m-%dT%H:%M:%SZ"
_AGO = re.compile(r"(\d{1,6})([mhdw])")
_KIND = re.compile(r"[a-z][a-z0-9_]{0,39}")
JOURNAL_SOCKET = "/run/systemd/journal/socket"
JOURNAL_IDENTIFIER = "asble"
# journald priorities: 4 warning for what may be an attack or a failure, 5 notice for the rest
_WARNING_EVENTS = {"auth_failed", "address_blocked", "scope_denied", "preload_failed"}
_FIELD = re.compile(r"[^A-Z0-9_]")
CHAIN_FIELD = "prev"  # each line: the SHA-256 of the line before it
_HASH = re.compile(r"[0-9a-f]{64}")
# the chain field of a line cut short, if it got that far: "prev": "<64 hex>" or "prev": null
_CUT_PREV = re.compile(rb'"prev": (?:"([0-9a-f]{64})"|(null))[,}]')
_BLOCK = 8192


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


def parse_until(text: str, *, now: float | None = None) -> float:
    """The end of a period, included: as :func:`parse_since`, but a UTC date means the end of that day
    (``2026-12-31``: up to 2026-12-31T23:59:59Z)."""
    end = parse_since(text, now=now)
    with contextlib.suppress(ValueError):
        time.strptime(text.strip(), "%Y-%m-%d")
        return end + 86400 - 1
    return end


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


def _first_entry(lines: list[bytes]) -> dict[str, Any]:
    """The first of ``lines`` that is a JSON object, or {}."""
    for raw in lines:
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        if isinstance(entry, dict):
            return entry
    return {}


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


def line_hash(raw: bytes) -> str:
    """The SHA-256 of one log line as it is stored (its bytes, without the line break), in hex: what the
    next line carries as ``prev``."""
    return hashlib.sha256(raw).hexdigest()


def _lines(data: bytes) -> list[bytes]:
    """A log file's lines, without their line breaks; a last line cut short (no line break) is kept."""
    if not data:
        return []
    lines = data.split(b"\n")
    if data.endswith(b"\n"):
        lines.pop()
    return lines


def _last_line(path: Path) -> bytes | None:
    """The last line of ``path`` as stored, without its line break (one cut short by a crash as it is),
    read from the end of the file; None when the file does not exist or is empty."""
    try:
        with open(path, "rb") as handle:
            end = handle.seek(0, os.SEEK_END)
            if end == 0:
                return None
            handle.seek(end - 1)
            stop = end - 1 if handle.read(1) == b"\n" else end
            tail = b""
            position = stop
            while position > 0:
                step = min(_BLOCK, position)
                position -= step
                handle.seek(position)
                tail = handle.read(step) + tail
                cut = tail.rfind(b"\n")
                if cut >= 0:
                    return tail[cut + 1:]
            return tail
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def _read_lock(path: Path) -> Iterator[None]:
    """A shared lock on the log's lock file while it is read, so that no event is half written meanwhile.
    A lock file that does not exist is not created: a file that root creates in the server's folder would
    keep the server from writing its log."""
    try:
        import fcntl
    except ImportError:  # Windows: the server runs on Linux
        yield
        return
    with contextlib.ExitStack() as stack:
        try:
            handle = stack.enter_context(open(path, "rb"))
        except OSError:  # no lock file yet: no server has written here
            handle = None
        if handle is not None:
            fcntl.flock(handle, fcntl.LOCK_SH)
            stack.callback(fcntl.flock, handle, fcntl.LOCK_UN)
        yield


@dataclass
class ChainCheck:
    """What :func:`check_chain` found in a log, or in an exported part of one."""

    files: list[str] = field(default_factory=list)  # oldest first
    events: int = 0  # lines read
    unchained: int = 0  # lines at the start written before the chain began (an earlier version)
    damaged: list[dict[str, Any]] = field(default_factory=list)  # lines that are not a JSON object
    breaks: list[dict[str, Any]] = field(default_factory=list)  # lines that do not follow the line before
    start: str = "empty"  # empty, log_start, after_missing or unchained: how the oldest line begins
    first_ts: str | None = None
    last_ts: str | None = None
    head: str | None = None  # the newest line's hash
    noted: dict[str, Any] | None = None  # with head=: {"hash", "found", "file", "line"}

    @property
    def ok(self) -> bool:
        """No break, something to check, and the noted line (if any) found."""
        return bool(self.events) and not self.breaks and (self.noted is None or bool(self.noted["found"]))

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "files": self.files, "events": self.events, "unchained": self.unchained,
                "damaged": self.damaged, "breaks": self.breaks, "start": self.start, "first_ts": self.first_ts,
                "last_ts": self.last_ts, "head": self.head, "noted": self.noted}


MAX_REPORTED = 50  # breaks and damaged lines listed (all are counted)


def check_chain(sources: Iterable[tuple[str, bytes]], *, head: str | None = None) -> ChainCheck:
    """Check the chain of ``sources``, ``(name, bytes)`` of each file, oldest first: every line's ``prev``
    must be the hash of the line before it.  ``head``: the hash of a line noted earlier, which must still
    be there."""
    noted = (head or "").strip().lower() or None
    if noted is not None and not _HASH.fullmatch(noted):
        raise PlatformError(f"--head {head!r}: give the 64 hex characters that verify printed as the newest "
                            "line's hash")
    check = ChainCheck(noted=None if noted is None else {"hash": noted, "found": False, "file": None, "line": None})
    previous: str | None = None  # the hash of the line before
    chained = False  # a line with a chain field has been seen
    breaks = 0
    damaged = 0

    def broken(name: str, number: int, entry: dict[str, Any], reason: str) -> None:
        nonlocal breaks
        breaks += 1
        if len(check.breaks) < MAX_REPORTED:
            check.breaks.append({"file": name, "line": number, "ts": entry.get("ts"), "event": entry.get("event"),
                                 "reason": reason})

    for name, data in sources:
        check.files.append(name)
        for number, raw in enumerate(_lines(data), 1):
            here = line_hash(raw)
            first = check.events == 0
            check.events += 1
            if check.noted is not None and here == noted and not check.noted["found"]:
                check.noted.update(found=True, file=name, line=number)
            try:
                entry = json.loads(raw)
            except ValueError:
                entry = None
            if not isinstance(entry, dict):
                # A line cut short by a crash (the next line follows it) or one damaged by hand (the next
                # line does not).  Its own link is checked if its chain field can still be read.
                damaged += 1
                if len(check.damaged) < MAX_REPORTED:
                    check.damaged.append({"file": name, "line": number})
                found = _CUT_PREV.search(raw)
                if found and chained and previous is not None and found.group(1) not in (None, previous):
                    broken(name, number, {}, "does not follow the line before it: that line or this one was "
                           "changed, or lines between them were removed or added")
                if first:
                    check.start = "after_missing" if found and found.group(1) else "log_start" if found else \
                        "unchained"
                chained = chained or found is not None
                previous = here
                continue
            if entry.get("ts") is not None:
                check.first_ts = check.first_ts or str(entry.get("ts"))
                check.last_ts = str(entry.get("ts"))
            if CHAIN_FIELD not in entry:
                if chained:
                    broken(name, number, entry, "has no chain field, though the lines before it have one: it was "
                           "added or edited by hand")
                else:
                    check.unchained += 1
                    if first:
                        check.start = "unchained"
                previous = here
                continue
            link = entry.get(CHAIN_FIELD)
            if first:
                check.start = "log_start" if link is None else "after_missing"
            elif link is None:
                broken(name, number, entry, "starts a new chain: the lines before it are not the ones it was "
                       "written after")
            elif link != previous:
                broken(name, number, entry, "does not follow the line before it: that line or this one was "
                       "changed, or lines between them were removed or added")
            chained = True
            previous = here
    check.head = previous
    if breaks > len(check.breaks):
        check.breaks.append({"file": None, "line": None, "ts": None, "event": None,
                             "reason": f"and {breaks - len(check.breaks)} more"})
    if damaged > len(check.damaged):
        check.damaged.append({"file": None, "line": None, "more": damaged - len(check.damaged)})
    return check


def redact(fields: dict[str, Any]) -> dict[str, Any]:
    """Drop every field whose name says it could hold a secret or a conversation."""
    return {k: v for k, v in fields.items() if k.lower() not in _SECRET_FIELDS}


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)


def journal_datagram(entry: dict[str, Any]) -> bytes:
    """An audit entry in journald's native protocol: ``MESSAGE`` (one readable line, without the chain's
    hash), ``PRIORITY``, ``SYSLOG_IDENTIFIER=asble``, ``ASBLE_EVENT`` and one ``ASBLE_<NAME>`` field per
    entry field (``ASBLE_PREV`` among them).  A value
    with a line break is written with its length first, as the protocol asks."""
    kind = str(entry.get("event", ""))
    details = {k: v for k, v in sorted(entry.items()) if k not in ("event", "ts")}
    summary = " ".join(f"{k}={' '.join(_text(v).split())[:200]}" for k, v in details.items()
                       if k != CHAIN_FIELD)  # the hash is in ASBLE_PREV, not in the readable line
    fields = [("MESSAGE", f"asble audit: {kind}" + (f" {summary}" if summary else "")),
              ("PRIORITY", "4" if kind in _WARNING_EVENTS else "5"), ("SYSLOG_IDENTIFIER", JOURNAL_IDENTIFIER),
              ("ASBLE_EVENT", kind), ("ASBLE_TS", str(entry.get("ts", "")))]
    for name, value in details.items():
        fields.append((("ASBLE_" + _FIELD.sub("_", name.upper()))[:64], _text(value)))
    out = bytearray()
    for name, value in fields:
        data = value.encode("utf-8", "replace")
        if b"\n" in data:
            out += name.encode("ascii") + b"\n" + struct.pack("<Q", len(data)) + data + b"\n"
        else:
            out += name.encode("ascii") + b"=" + data + b"\n"
    return bytes(out)


def _send_to_journal(entry: dict[str, Any], address: str) -> bool:
    """Send one entry to journald without waiting; False when it was not taken (no journald, a full queue)."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.setblocking(False)
            sock.sendto(journal_datagram(entry), address)
        return True
    except OSError:
        return False


def _journal_setting(directory: Path) -> bool:
    """The server's ``audit_journal`` setting, read from ``server.json`` beside the audit folder."""
    try:
        data = json.loads((directory.parent / "server.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("audit_journal") is True


class AuditLog:
    def __init__(self, directory: Path, *, journal: bool | None = None, journal_socket: str = JOURNAL_SOCKET) -> None:
        """``journal``: also send each event to the system journal; None reads the server's ``audit_journal``."""
        self.directory = directory
        self.path = directory / "audit.jsonl"
        self._lock = threading.Lock()
        self.journal = _journal_setting(directory) if journal is None else journal
        self.journal_socket = journal_socket
        self.journal_skipped = 0  # copies journald did not take

    def event(self, kind: str, **fields: Any) -> None:
        with self._lock:
            private_dir(self.directory)
            with file_lock(self.path):
                self._rotate()
                # the chain field comes last, so that no caller's field can take its place
                entry = {"ts": time.strftime(_TS, time.gmtime()), "event": kind, **redact(fields),
                         CHAIN_FIELD: self._head()}
                line = json.dumps(entry, sort_keys=True, default=str) + "\n"
                append_private_line(self.path, line)
        if self.journal and not _send_to_journal(json.loads(line), self.journal_socket):
            self.journal_skipped += 1

    def _head(self) -> str | None:
        """The hash of the newest line: the last line of the newest file that has one (after a rotation,
        the file just rotated); None for a log with no line."""
        for path in self.files():
            raw = _last_line(path)
            if raw is not None:
                return line_hash(raw)
        return None

    def read_files(self) -> list[tuple[str, bytes]]:
        """The log's files that exist, oldest first, as ``(name, bytes)``, read while no event is being
        written."""
        found: list[tuple[str, bytes]] = []
        with self._lock, _read_lock(self.path.with_suffix(".lock")):
            for path in reversed(self.files()):
                try:
                    found.append((path.name, path.read_bytes()))
                except FileNotFoundError:
                    continue
        return found

    def verify(self, *, head: str | None = None) -> ChainCheck:
        """Check the chain through the rotated files and the current one (:func:`check_chain`)."""
        return check_chain(self.read_files(), head=head)

    def export(self, out: Path, *, since: float | None = None, until: float | None = None) -> dict[str, Any]:
        """Write the events from ``since`` to ``until`` (Unix seconds, both included; None: from the first
        or to the last) to ``out``, which must not exist, mode 0600, line for line as they are in the log, so
        that the excerpt's chain can be checked.  Every line between the first and the last event of the
        period is kept, also one whose time cannot be read, so that none is missing from the chain."""
        rows = [(raw, _line_time(raw.decode("utf-8", "replace"))) for _name, data in self.read_files()
                for raw in _lines(data)]
        def from_since(when: float | None) -> bool:
            return when is not None and (since is None or when >= since)

        def to_until(when: float | None) -> bool:
            return when is not None and (until is None or when <= until)

        start = next((i for i, (_raw, when) in enumerate(rows) if from_since(when)), None)
        end = next((i for i in range(len(rows) - 1, -1, -1) if to_until(rows[i][1])), None)
        if start is None or end is None or start > end:
            raise PlatformError("no audit event in that period")
        chosen = [raw for raw, _when in rows[start:end + 1]]
        try:
            fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        except FileExistsError as exc:
            raise PlatformError(f"{out} already exists; choose another name (an export never replaces a file)") \
                from exc
        except OSError as exc:
            raise PlatformError(f"cannot write {out}: {exc} (on the Asble server, root's asble commands run as the "
                                "server's own account: write to a folder it can write, such as /tmp)") from exc
        with os.fdopen(fd, "wb") as handle:
            handle.write(b"\n".join(chosen) + b"\n")
        first, last = _first_entry(chosen), _first_entry(chosen[::-1])
        return {"path": str(out), "events": len(chosen), "first_ts": first.get("ts"), "last_ts": last.get("ts"),
                "follows": first.get(CHAIN_FIELD), "head": line_hash(chosen[-1])}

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
                event.pop(CHAIN_FIELD, None)  # for checking the file (verify), not for reading events
                found.append(event)
                if len(found) >= limit:
                    return found[::-1]
            if since is not None and newest is not None and newest < since:
                break
        return found[::-1]


# ---------------------------------------------------------------------------------- commands on the server
def _effective_uid() -> int | None:
    """This process's effective user id (None on Windows)."""
    geteuid = getattr(os, "geteuid", None)
    return geteuid() if geteuid is not None else None


def _account_name(uid: int) -> str | None:
    try:
        import pwd
    except ImportError:  # Windows
        return None
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return None


def actor() -> dict[str, str]:
    """Who runs this command, as far as this machine can tell: ``user``, the account it runs as; ``login``,
    the account logged in at its terminal, when that is another one (on the Asble server, root's
    ``asble`` commands run as the server's own account); ``sudo_user``, the account that ran sudo, from
    sudo's own variable.  Anyone who can run the command can also set that variable: it is a hint."""
    found: dict[str, str] = {}
    uid = _effective_uid()
    user = _account_name(uid) if uid is not None else None
    if user is None:
        import getpass

        with contextlib.suppress(OSError, KeyError, ImportError):
            user = getpass.getuser()
    if user:
        found["user"] = user
    with contextlib.suppress(OSError):  # no terminal (a timer, a pipe from a service)
        login = os.getlogin()
        if login and login != user:
            found["login"] = login
    sudo_user = os.environ.get("SUDO_USER", "").strip()
    if sudo_user:
        found["sudo_user"] = sudo_user
    return found


def _owner(path: Path) -> int | None:
    """The user id that owns ``path``, or the nearest folder above it that exists."""
    for candidate in (path, *path.parents):
        try:
            return candidate.stat().st_uid
        except FileNotFoundError:
            continue
        except OSError:
            return None
    return None


def admin_command(home: Home, action: str, **fields: Any) -> str | None:
    """Record a change made with a command on this machine (``action``, such as ``profile use``, and
    ``fields``) as an ``admin_command`` event in the audit log, with who ran it (:func:`actor`), when
    ``home`` holds a server's files (``server/``); a home that runs no server gets no log.  The fields
    are names and counts: callers never pass a setting's value, a URL or a token.

    Returns None, or why nothing was recorded, as a sentence for the user.  Root does not write into a log
    that belongs to another account (the server's): a file it created there, the log or a rotated one,
    would keep the server from writing its log."""
    if not home.server_dir.is_dir():
        return None
    log = AuditLog(home.audit_dir)
    if _effective_uid() == 0:
        owner = _owner(log.path)
        if owner is not None and owner != 0:
            name = _account_name(owner) or f"user {owner}"
            return (f"this change was not recorded in the audit log: {home.audit_dir} belongs to {name}, and a file "
                    f"that root writes there would keep the server from writing its log; run the command as {name} "
                    "(on the Asble server, the asble command does that for root)")
    try:
        log.event("admin_command", **{"action": action, **fields, **actor()})
    except OSError as exc:
        return f"this change was not recorded in the audit log: {exc}"
    return None
