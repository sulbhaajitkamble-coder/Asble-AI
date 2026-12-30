"""Retention for usage records (backlog PRIVACY-010) and for the audit log (AUDIT-014)."""

from __future__ import annotations

import calendar
import json
import os
import socket
import stat
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from foundation_model.services import serverctl
from foundation_model.services.api import PlatformSettings, ServerContext
from foundation_model.services.audit import AuditLog
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home, PlatformError, file_lock
from foundation_model.services.usage import UsageLedger, UsageRecord


def _utc(text: str) -> float:
    return float(calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M:%SZ")))


def _event(when: str, kind: str = "auth_failed") -> str:
    return json.dumps({"ts": when, "event": kind}) + "\n"


def _months(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.suffix == ".jsonl")


def test_usage_retention_keeps_the_newest_months_and_always_the_current_one(tmp_path: Path) -> None:
    ledger = UsageLedger(tmp_path / "usage")
    december = _utc("2026-12-15T12:00:00Z")
    for month in ("2026-08", "2026-09", "2026-10", "2026-11"):
        ledger.record(UsageRecord("r-" + month, "laptop", "qwen3-4b", "vps", 200, ts=_utc(f"{month}-10T00:00:00Z")))
    ledger.record(UsageRecord("r-paid", "laptop", "remote", "external", 200, cost_usd=0.5,
                              ts=_utc("2026-11-20T00:00:00Z")))
    ledger.record(UsageRecord("r-now", "laptop", "remote", "external", 200, cost_usd=0.25, ts=december))
    (ledger.directory / "notes.jsonl").write_text("{}\n", encoding="utf-8")  # not a month: never touched
    (ledger.directory / "2026-13.jsonl").write_text("{}\n", encoding="utf-8")
    assert ledger.prune(0, now=december) == []
    assert ledger.spent_usd("2026-11") == 0.5  # cached, then the month goes
    assert ledger.prune(3, now=december) == ["2026-08", "2026-09"]
    assert _months(ledger.directory) == ["2026-10.jsonl", "2026-11.jsonl", "2026-12.jsonl", "2026-13.jsonl",
                                         "notes.jsonl"]
    assert ledger.prune(1, now=december) == ["2026-10", "2026-11"]
    assert ledger.records("2026-11") == []
    assert ledger.spent_usd("2026-11") == 0.0  # the cache went with the file
    assert ledger.spent_usd("2026-12") == 0.25  # the spending check still sees this month
    assert ledger.prune(1, now=december) == []
    assert ledger.prune(1, now=_utc("2027-01-01T00:00:00Z")) == ["2026-12"]
    assert UsageLedger(tmp_path / "missing").prune(2) == []


def test_audit_retention_drops_older_events_and_rotated_files(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.directory.mkdir()
    (log.directory / "audit.2.jsonl").write_text(_event("2026-10-20T00:00:00Z") + _event("2026-11-01T00:00:00Z"),
                                                 encoding="utf-8")
    (log.directory / "audit.1.jsonl").write_text(_event("2026-11-20T00:00:00Z") + _event("2026-12-01T00:00:00Z"),
                                                 encoding="utf-8")
    log.path.write_text(_event("2026-12-05T00:00:00Z", "server_started") + _event("2026-12-20T00:00:00Z")
                        + _event("2026-12-24T00:00:00Z", "key_created") + '{"ts": "2026-12-24T0', encoding="utf-8")
    now = _utc("2026-12-25T00:00:00Z")
    assert log.prune(0, now=now) == {"files": 0, "events": 0}
    assert log.prune(30, now=now) == {"files": 1, "events": 0}  # audit.2's newest event is from 1 November
    assert not (log.directory / "audit.2.jsonl").exists()
    assert (log.directory / "audit.1.jsonl").exists()  # its newest event, 1 December, is within 30 days
    assert log.prune(10, now=now) == {"files": 1, "events": 1}
    assert not (log.directory / "audit.1.jsonl").exists()
    assert log.path.read_text(encoding="utf-8") == (_event("2026-12-20T00:00:00Z")
                                                    + _event("2026-12-24T00:00:00Z", "key_created")
                                                    + '{"ts": "2026-12-24T0')  # the cut line stays
    if os.name != "nt":
        assert stat.S_IMODE(log.path.stat().st_mode) == 0o600
    assert [e["event"] for e in log.search(limit=10)] == ["auth_failed", "key_created"]
    log.event("server_stopped")
    assert log.search(limit=10)[-1]["event"] == "server_stopped"
    assert AuditLog(tmp_path / "missing").prune(5) == {"files": 0, "events": 0}


def test_audit_retention_stops_at_a_line_without_a_time(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.directory.mkdir()
    lines = "not json\n" + _event("2026-01-01T00:00:00Z") + _event("2026-12-24T00:00:00Z")
    log.path.write_text(lines, encoding="utf-8")
    assert log.prune(30, now=_utc("2026-12-25T00:00:00Z")) == {"files": 0, "events": 0}
    assert log.path.read_text(encoding="utf-8") == lines


def test_an_undated_rotated_file_goes_by_its_modification_time(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit")
    log.directory.mkdir()
    rotated = log.directory / "audit.1.jsonl"
    rotated.write_text("cut short\n", encoding="utf-8")
    now = time.time()
    assert log.prune(30, now=now) == {"files": 0, "events": 0}
    os.utime(rotated, (now - 40 * 86400, now - 40 * 86400))
    assert log.prune(30, now=now) == {"files": 1, "events": 0}
    assert not rotated.exists()


def test_a_second_writer_waits_while_the_log_is_pruned(tmp_path: Path) -> None:
    """``asble server keys`` writes to the log from another process: writes and pruning share a lock."""
    directory = tmp_path / "audit"
    directory.mkdir()
    other = AuditLog(directory)  # its own open of the lock file, as another process would have
    written = threading.Event()

    def write() -> None:
        other.event("key_created", key_name="laptop")
        written.set()

    with file_lock(directory / "audit.jsonl"):
        writer = threading.Thread(target=write)
        writer.start()
        assert not written.wait(0.3)
    writer.join(5)
    assert written.is_set()
    assert AuditLog(directory).search(limit=5)[-1]["key_name"] == "laptop"


@pytest.mark.parametrize("name, value", [
    ("usage_retention_months", -1), ("usage_retention_months", True), ("usage_retention_months", 1.5),
    ("usage_retention_months", 1201), ("audit_retention_days", -3), ("audit_retention_days", 36501),
    ("audit_retention_days", "30"),
])
def test_the_retention_settings_are_checked(name: str, value: Any) -> None:
    with pytest.raises(PlatformError, match=name):
        PlatformSettings(**{name: value}).validate()


def test_the_retention_settings_default_to_keeping_everything() -> None:
    settings = PlatformSettings().validate()
    assert (settings.usage_retention_months, settings.audit_retention_days) == (0, 0)
    assert PlatformSettings(usage_retention_months=12, audit_retention_days=90).validate()


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


def _old_state(home: Home) -> None:
    home.usage_dir.mkdir(parents=True, exist_ok=True)
    (home.usage_dir / "2020-01.jsonl").write_text(json.dumps({"request_id": "old", "ts": 1.0}) + "\n",
                                                  encoding="utf-8")
    home.audit_dir.mkdir(parents=True, exist_ok=True)
    (home.audit_dir / "audit.jsonl").write_text(_event("2020-01-02T00:00:00Z"), encoding="utf-8")


def test_apply_retention_records_what_went(home: Home) -> None:
    _old_state(home)
    ctx = ServerContext(home, PlatformSettings(usage_retention_months=2, audit_retention_days=30, preload=False,
                                               location_label="vps"))
    ctx.usage.record(UsageRecord("now", "laptop", "qwen3-4b", "vps", 200))
    assert serverctl.apply_retention(ctx) == {"usage_months_removed": ["2020-01"], "audit_files_removed": 0,
                                              "audit_events_removed": 1}
    assert not (home.usage_dir / "2020-01.jsonl").exists()
    events = ctx.audit.search(limit=10)
    assert [e["event"] for e in events] == ["retention_applied"]
    assert events[0]["usage_months_removed"] == ["2020-01"]
    assert serverctl.apply_retention(ctx) == {"usage_months_removed": [], "audit_files_removed": 0,
                                              "audit_events_removed": 0}
    assert len(ctx.audit.search(kinds=["retention_applied"], limit=10)) == 1  # nothing went: nothing recorded
    assert len(ctx.usage.records()) == 1


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.mark.parametrize("retain", [True, False])
def test_the_server_applies_retention_when_it_starts(home: Home, monkeypatch: pytest.MonkeyPatch,
                                                     retain: bool) -> None:
    _old_state(home)
    KeyStore(home.keys_path).create("owner", ["admin"])
    watching: list[threading.Event] = []

    class _Server:
        should_exit = False

        def run(self) -> None:  # stands in for uvicorn: returns at once
            pass

    monkeypatch.setattr(serverctl, "asble_server", lambda config, on_stop: _Server())
    monkeypatch.setattr(serverctl, "watch_retention", lambda ctx, stop, every=0: watching.append(stop))
    overrides = {"port": _free_port(), "preload": False, "location_label": "vps"}
    if retain:
        overrides.update(usage_retention_months=1, audit_retention_days=7)
    assert serverctl.run_server(home, overrides=overrides) == 0
    events = [e["event"] for e in AuditLog(home.audit_dir).search(limit=10)]
    if retain:
        assert not (home.usage_dir / "2020-01.jsonl").exists()
        assert events == ["server_started", "retention_applied", "server_stopped"]  # the 2020 event went
        assert len(watching) == 1 and watching[0].is_set()  # the thread's stop is set when the server ends
    else:
        assert (home.usage_dir / "2020-01.jsonl").exists()
        assert events == ["auth_failed", "server_started", "server_stopped"]
        assert watching == []


def test_the_retention_thread_runs_until_it_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    stop = threading.Event()

    def apply(ctx: Any) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")  # reported, then tried again
        if len(calls) == 3:
            stop.set()
        return {}

    monkeypatch.setattr(serverctl, "apply_retention", apply)
    thread = threading.Thread(target=serverctl.watch_retention, args=(object(), stop, 0.01))
    thread.start()
    thread.join(5)
    assert not thread.is_alive()
    assert len(calls) == 3


def test_an_appended_line_never_joins_a_line_cut_short(tmp_path: Path) -> None:
    from foundation_model.services.paths import append_private_line

    path = tmp_path / "log.jsonl"
    append_private_line(path, '{"a": 1}\n')
    append_private_line(path, '{"b": 2}\n')
    assert path.read_text(encoding="utf-8") == '{"a": 1}\n{"b": 2}\n'
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"c": ')  # a crash in the middle of a write
    append_private_line(path, '{"d": 4}\n')
    assert path.read_text(encoding="utf-8").splitlines()[-2:] == ['{"c": ', '{"d": 4}']
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    ledger = UsageLedger(tmp_path / "usage")
    ledger.record(UsageRecord("one", "laptop", "qwen3-4b", "vps", 200))
    month_file = next(ledger.directory.glob("*.jsonl"))
    with open(month_file, "a", encoding="utf-8") as handle:
        handle.write('{"request_id": "cut')
    ledger.record(UsageRecord("two", "laptop", "qwen3-4b", "vps", 200))
    assert [r["request_id"] for r in ledger.records()] == ["one", "two"]
