"""The audit log's hash chain (backlog 321, tamper evidence) and exporting a period of it (backlog 327)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services import audit as audit_module
from foundation_model.services.audit import (
    CHAIN_FIELD,
    AuditLog,
    check_chain,
    line_hash,
    parse_since,
    parse_until,
)
from foundation_model.services.paths import Home, PlatformError, file_lock

SRC = Path(__file__).resolve().parents[2] / "src"


def _raw(log: AuditLog) -> list[bytes]:
    return log.path.read_bytes().splitlines()


def _chained(path: Path, entries: list[dict[str, Any]], *, prev: str | None = None) -> list[bytes]:
    """Write ``entries`` to ``path`` as the log writes them, chained from ``prev``; their lines."""
    lines: list[bytes] = []
    for entry in entries:
        raw = json.dumps({**entry, CHAIN_FIELD: prev}, sort_keys=True).encode("utf-8")
        lines.append(raw)
        prev = line_hash(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(raw + b"\n" for raw in lines))
    return lines


def _days(*days: str) -> list[dict[str, Any]]:
    return [{"ts": f"2026-12-{day}T12:00:00Z", "event": "key_created", "key_name": f"key-{day}"} for day in days]


def test_each_line_carries_the_hash_of_the_line_before_it(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.event("server_started")
    log.event("key_created", key_name="laptop", prev="0" * 64)  # a caller cannot set the chain field
    log.event("auth_failed", client="203.0.113.7", sent="nothing")
    lines = _raw(log)
    entries = [json.loads(raw) for raw in lines]
    assert entries[0][CHAIN_FIELD] is None
    assert entries[1][CHAIN_FIELD] == line_hash(lines[0]) and entries[2][CHAIN_FIELD] == line_hash(lines[1])
    assert all(CHAIN_FIELD not in event for event in log.search(limit=10))  # reading events leaves it out
    check = log.verify()
    assert check.ok and check.events == 3 and check.start == "log_start" and check.head == line_hash(lines[2])


def _edit(lines: list[bytes], how: str) -> tuple[list[bytes], int]:
    """``lines`` changed one way, and the line number where the chain must break."""
    changed = list(lines)
    if how == "changed":
        changed[2] = changed[2].replace(b"key-03", b"key-99")
        return changed, 4
    if how == "removed":
        del changed[2]
        return changed, 3
    if how == "added":
        changed.insert(2, json.dumps({"ts": "2026-12-03T13:00:00Z", "event": "key_revoked"}).encode())
        return changed, 3
    if how == "copied":
        changed.insert(3, changed[1])
        return changed, 4
    if how == "swapped":
        changed[1], changed[2] = changed[2], changed[1]
        return changed, 2
    raise AssertionError(how)


@pytest.mark.parametrize("how", ["changed", "removed", "added", "copied", "swapped"])
def test_changing_removing_or_adding_one_line_breaks_the_chain(tmp_path: Path, how: str) -> None:
    log = AuditLog(tmp_path / "audit")
    lines = _chained(log.path, _days("01", "02", "03", "04", "05"))
    assert log.verify().ok
    changed, where = _edit(lines, how)
    log.path.write_bytes(b"".join(raw + b"\n" for raw in changed))
    check = log.verify()
    assert not check.ok and check.breaks[0]["file"] == "audit.jsonl" and check.breaks[0]["line"] == where
    assert check.breaks[0]["reason"].startswith(("does not follow", "has no chain field"))


def test_the_chain_runs_through_rotated_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_module, "ROTATE_BYTES", 400)
    log = AuditLog(tmp_path / "audit")
    for number in range(12):
        log.event("key_created", key_name=f"key-{number}")
    files = [path.name for path in log.files() if path.exists()]
    assert len(files) >= 3
    first_of_current = json.loads(_raw(log)[0])
    assert first_of_current[CHAIN_FIELD] == line_hash((log.directory / "audit.1.jsonl").read_bytes().splitlines()[-1])
    check = log.verify()
    assert check.ok and check.events == 12 and check.files == files[::-1] and check.start == "log_start"
    for number in range(12, 40):  # rotation now drops the oldest file
        log.event("key_created", key_name=f"key-{number}")
    check = log.verify()
    assert check.ok and check.start == "after_missing" and check.events < 40
    middle = log.directory / "audit.2.jsonl"
    middle.write_bytes(middle.read_bytes().replace(b"key-", b"kex-", 1))
    check = log.verify()
    assert not check.ok and check.breaks[0]["file"] == "audit.2.jsonl" and check.breaks[0]["line"] == 2


def test_lines_from_before_the_chain_and_a_line_cut_short_by_a_crash(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.directory.mkdir(parents=True)
    old = [json.dumps(entry).encode() for entry in _days("01", "02")]
    log.path.write_bytes(b"".join(raw + b"\n" for raw in old))
    log.event("server_started")
    assert json.loads(_raw(log)[2])[CHAIN_FIELD] == line_hash(old[1])  # the chain covers the last older line
    check = log.verify()
    assert check.ok and check.unchained == 2 and check.start == "unchained"
    with open(log.path, "ab") as handle:  # a write cut short by a crash
        handle.write(b'{"event": "key_created", "key_name": "lap')
    log.event("key_created", key_name="laptop")
    check = log.verify()
    assert check.ok and check.damaged == [{"file": "audit.jsonl", "line": 4}] and check.events == 5
    lines = _raw(log)
    lines[1] = b"not an event"  # an older line damaged by hand: the chain covers the last of them
    log.path.write_bytes(b"".join(raw + b"\n" for raw in lines))
    check = log.verify()
    assert not check.ok and check.breaks[0]["line"] == 3
    lines = _raw(log)
    lines.insert(4, b'{"cut": ')  # a damaged line added between two events
    log.path.write_bytes(b"".join(raw + b"\n" for raw in lines))
    assert [b["line"] for b in log.verify().breaks] == [3, 6]
    lines[0] = b"not an event either"  # lines 1 and 2 are damaged now: the times come from the lines that have one
    log.path.write_bytes(b"".join(raw + b"\n" for raw in lines))
    assert log.verify().first_ts == json.loads(lines[2])["ts"]


def test_a_noted_hash_shows_a_log_cut_short_or_rewritten_whole(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    lines = _chained(log.path, _days("01", "02", "03"))
    noted = log.verify().head
    assert noted == line_hash(lines[-1])
    log.event("key_revoked", key_name="key-01")
    check = log.verify(head=noted)
    assert check.ok and check.noted == {"hash": noted, "found": True, "file": "audit.jsonl", "line": 3}
    log.path.write_bytes(b"".join(raw + b"\n" for raw in lines[:2]))  # cut short: the chain alone cannot tell
    assert log.verify().ok
    check = log.verify(head=noted)
    assert not check.ok and check.noted is not None and not check.noted["found"]
    entries = _days("01", "02", "03")
    entries[0]["key_name"] = "someone-else"  # changed, and every hash after it written again
    _chained(log.path, entries)
    assert log.verify().ok and not log.verify(head=noted).ok
    with pytest.raises(PlatformError, match="64 hex characters"):
        log.verify(head="abc")


def test_retention_keeps_the_rest_of_the_chain_checkable(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    _chained(log.path, _days("01", "02", "20", "21"))
    now = parse_since("2026-12-22")
    assert log.prune(7, now=now) == {"files": 0, "events": 2}
    check = log.verify()
    assert check.ok and check.events == 2 and check.start == "after_missing"
    log.event("retention_applied", audit_events_removed=2)
    assert log.verify().ok


@pytest.mark.skipif(os.name == "nt", reason="the lock between processes is POSIX")
def test_writers_in_several_processes_keep_one_chain(tmp_path: Path) -> None:
    directory = tmp_path / "audit"
    script = textwrap.dedent(f"""
        import sys
        from pathlib import Path
        from foundation_model.services.audit import AuditLog
        log = AuditLog(Path({str(directory)!r}), journal=False)
        for number in range(40):
            log.event("key_created", key_name=f"{{sys.argv[1]}}-{{number}}")
    """)
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    writers = [subprocess.Popen([sys.executable, "-c", script, f"w{n}"], env=env) for n in range(3)]
    assert [writer.wait(120) for writer in writers] == [0, 0, 0]
    check = AuditLog(directory).verify()
    assert check.ok and check.events == 120 and not check.damaged


def test_the_last_line_is_read_from_the_end_of_the_file(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    assert audit_module._last_line(path) is None
    path.write_bytes(b"")
    assert audit_module._last_line(path) is None
    long = b"x" * (3 * audit_module._BLOCK + 17)
    path.write_bytes(b"first\n" + long + b"\n")
    assert audit_module._last_line(path) == long
    path.write_bytes(b"first\n" + long)  # cut short: no line break
    assert audit_module._last_line(path) == long
    path.write_bytes(long + b"\n")
    assert audit_module._last_line(path) == long
    path.write_bytes(b"\n")
    assert audit_module._last_line(path) == b""


def test_until_includes_a_whole_day() -> None:
    assert parse_until("2026-12-31") == parse_since("2027-01-01") - 1
    assert parse_until("2026-12-31T18:00:00Z") == parse_since("2026-12-31T18:00:00Z")
    now = parse_since("2026-12-25T12:00:00Z")
    assert parse_until("1d", now=now) == now - 86400


def test_an_export_holds_the_lines_of_its_period_byte_for_byte(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    entries = _days("01", "02", "03", "04")
    entries.insert(2, {"event": "cut", "ts": "no time"})  # kept: between two events of the period
    lines = _chained(log.path, entries)
    out = tmp_path / "december.jsonl"
    result = log.export(out, since=parse_since("2026-12-02"), until=parse_until("2026-12-03"))
    assert out.read_bytes() == b"".join(raw + b"\n" for raw in lines[1:4])
    assert result["events"] == 3 and result["first_ts"] == "2026-12-02T12:00:00Z"
    assert result["last_ts"] == "2026-12-03T12:00:00Z" and result["follows"] == line_hash(lines[0])
    assert result["head"] == line_hash(lines[3])
    if os.name != "nt":
        assert out.stat().st_mode & 0o777 == 0o600
    check = check_chain([(out.name, out.read_bytes())])
    assert check.ok and check.start == "after_missing" and check.events == 3
    with pytest.raises(PlatformError, match="already exists"):
        log.export(out)
    with pytest.raises(PlatformError, match="no audit event in that period"):
        log.export(tmp_path / "none.jsonl", since=parse_since("2027-01-01"))
    whole = log.export(tmp_path / "all.jsonl")
    assert whole["events"] == 5 and whole["follows"] is None


def test_the_commands_verify_and_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "asble")
    home.server_dir.mkdir(parents=True)
    log = AuditLog(home.audit_dir)
    lines = _chained(log.path, _days("01", "02", "03"))
    root = str(home.root)
    assert dispatch(["server", "logs", "verify", "--home", root]) == 0
    out = capsys.readouterr().out
    assert out.startswith("The chain is intact: 3 lines, 2026-12-01T12:00:00Z to 2026-12-03T12:00:00Z")
    assert f"Newest line's hash: {line_hash(lines[2])}" in out and "--head" in out
    assert dispatch(["server", "logs", "--home", root, "verify", "--json"]) == 0  # options before the word stay
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["events"] == 3 and report["where"] == str(home.audit_dir)
    exported = tmp_path / "part.jsonl"
    assert dispatch(["server", "logs", "export", str(exported), "--since", "2026-12-02", "--home", root]) == 0
    out = capsys.readouterr().out
    assert "wrote 2 events" in out and f"asble server logs verify {exported}" in out
    assert json.loads(_raw(log)[-1])["action"] == "server logs export"  # the export is recorded
    assert dispatch(["server", "logs", "verify", str(exported)]) == 0
    assert "follows the line before the period" in capsys.readouterr().out
    changed = _raw(log)
    changed[0] = changed[0].replace(b"key-01", b"key-07")
    log.path.write_bytes(b"".join(raw + b"\n" for raw in changed))
    assert dispatch(["server", "logs", "verify", "--home", root]) == 1
    out = capsys.readouterr().out
    assert out.startswith("The chain is BROKEN in 1 place") and "audit.jsonl line 2" in out and "Keep it" not in out
    assert dispatch(["server", "logs", "verify", "--head", line_hash(lines[2]), "--home", root]) == 1
    assert dispatch(["server", "logs", "-n", "1", "--home", root]) == 0  # reading the events still works
    assert "admin_command" in capsys.readouterr().out
    empty = Home(tmp_path / "empty")
    assert dispatch(["server", "logs", "verify", "--home", str(empty.root)]) == 1
    assert "There is no audit event" in capsys.readouterr().out


def test_verify_waits_for_a_writer_and_never_creates_the_lock_file(tmp_path: Path) -> None:
    directory = tmp_path / "audit"
    directory.mkdir()
    (directory / "audit.jsonl").write_bytes(b"")
    AuditLog(directory).verify()
    assert not (directory / "audit.lock").exists()  # root must not leave files in the server's folder
    AuditLog(directory).event("server_started")
    if os.name == "nt":
        return
    done = threading.Event()
    results: list[bool] = []

    def check() -> None:
        results.append(AuditLog(directory).verify().ok)  # another open of the lock file, as another process has
        done.set()

    with file_lock(directory / "audit.jsonl"):  # a writer in the middle of a write
        reader = threading.Thread(target=check)
        reader.start()
        assert not done.wait(0.3)
    reader.join(5)
    assert done.is_set() and results == [True]
