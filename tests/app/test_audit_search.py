"""Searching the audit log (backlog 324), and request ids in the server's audit events (backlog 326)."""

from __future__ import annotations

import calendar
import json
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from foundation_model.app.groups import dispatch
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.audit import AuditLog, parse_since
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.remote import RemoteClient, RemoteConfig


def _utc(text: str) -> float:
    return float(calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M:%SZ")))


def _stamp(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def _write(path: Path, events: list[dict[str, Any]], *extra: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events) + "".join(extra), encoding="utf-8")


@pytest.fixture()
def rotated(tmp_path: Path) -> AuditLog:
    """A log with two rotated files: 2026-12-20 in audit.2, 12-22 in audit.1, 12-24 in the current file."""
    log = AuditLog(tmp_path / "audit")
    _write(log.directory / "audit.2.jsonl", [
        {"ts": "2026-12-20T10:00:00Z", "event": "auth_failed", "client": "203.0.113.7"},
        {"ts": "2026-12-20T11:00:00Z", "event": "key_created", "key_name": "laptop"}])
    _write(log.directory / "audit.1.jsonl", [
        {"ts": "2026-12-22T10:00:00Z", "event": "auth_failed", "key_name": "laptop", "sent": "the revoked key laptop"},
        {"ts": "2026-12-22T11:00:00Z", "event": "profile_selected", "key_name": "owner"}],
        '{"ts": "2026-12-22T12:00:00Z", "event": "cut short by a cra\n', "[1, 2]\n")
    _write(log.path, [
        {"ts": "2026-12-24T10:00:00Z", "event": "server_started"},
        {"ts": "2026-12-24T11:00:00Z", "event": "auth_failed", "client": "198.51.100.4"},
        {"ts": "no time at all", "event": "auth_failed"}])
    return log


def test_since_reads_durations_dates_and_times() -> None:
    now = _utc("2026-12-25T12:00:00Z")
    assert parse_since("30m", now=now) == now - 1800
    assert parse_since("12h", now=now) == now - 12 * 3600
    assert parse_since("1d", now=now) == now - 86400
    assert parse_since("2w", now=now) == now - 14 * 86400
    assert parse_since(" 2026-12-24 ", now=now) == _utc("2026-12-24T00:00:00Z")
    assert parse_since("2026-12-24T18:00:00Z", now=now) == _utc("2026-12-24T18:00:00Z")
    for junk in ("yesterday", "1", "1 d", "1y", "-1d", "2026-13-01", "2026-12-24 18:00"):
        with pytest.raises(PlatformError, match="use 30m, 12h, 1d or 2w"):
            parse_since(junk, now=now)


def test_search_reads_the_rotated_files_too(rotated: AuditLog) -> None:
    every = rotated.search(limit=100)
    assert [e["ts"] for e in every] == ["2026-12-20T10:00:00Z", "2026-12-20T11:00:00Z", "2026-12-22T10:00:00Z",
                                        "2026-12-22T11:00:00Z", "2026-12-24T10:00:00Z", "2026-12-24T11:00:00Z",
                                        "no time at all"]  # oldest first; the cut-short line and the list are skipped
    assert [e["ts"] for e in rotated.tail(3)] == ["2026-12-24T10:00:00Z", "2026-12-24T11:00:00Z", "no time at all"]
    assert rotated.tail(4)[0]["ts"] == "2026-12-22T11:00:00Z"  # on into the rotated file
    failed = rotated.search(kinds=["auth_failed"], limit=100)
    assert [e["ts"] for e in failed] == ["2026-12-20T10:00:00Z", "2026-12-22T10:00:00Z", "2026-12-24T11:00:00Z",
                                         "no time at all"]
    assert [e["ts"] for e in rotated.search(kinds=["auth_failed"], limit=2)] == ["2026-12-24T11:00:00Z",
                                                                                 "no time at all"]  # the newest two
    since = rotated.search(since=_utc("2026-12-22T10:30:00Z"), limit=100)
    assert [e["ts"] for e in since] == ["2026-12-22T11:00:00Z", "2026-12-24T10:00:00Z", "2026-12-24T11:00:00Z"]
    both = rotated.search(kinds=["auth_failed", "key_created"], since=_utc("2026-12-20T10:30:00Z"), limit=100)
    assert [e["event"] for e in both] == ["key_created", "auth_failed", "auth_failed"]
    assert [e["ts"] for e in rotated.search(key_name="laptop", limit=100)] == ["2026-12-20T11:00:00Z",
                                                                               "2026-12-22T10:00:00Z"]
    assert rotated.search(kinds=["admin_load"]) == [] and rotated.search(since=_utc("2027-01-01T00:00:00Z")) == []
    with pytest.raises(PlatformError, match="not an event kind: Auth Failed"):
        rotated.search(kinds=["Auth Failed"])
    assert AuditLog(rotated.directory.parent / "nowhere").search() == []


def test_a_search_since_a_time_stops_at_older_files(rotated: AuditLog, monkeypatch: pytest.MonkeyPatch) -> None:
    read: list[str] = []
    original = Path.read_text

    def spy(self: Path, *args: Any, **kwargs: Any) -> str:
        read.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    found = rotated.search(since=_utc("2026-12-23T00:00:00Z"), limit=100)
    assert [e["event"] for e in found] == ["server_started", "auth_failed"]
    assert read == ["audit.jsonl", "audit.1.jsonl"]  # audit.1 is older than the start: audit.2 is never read


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


def _client(home: Home) -> TestClient:
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False))
    return TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")


def test_server_events_carry_the_request_id_of_the_response(home: Home) -> None:
    store = KeyStore(home.keys_path)
    admin = store.create("owner", ["admin"])[1]
    chat = store.create("laptop", ["chat"])[1]
    client = _client(home)
    refused = client.get("/v1/models", headers={"authorization": "Bearer asb_" + "z" * 43})
    denied = client.post("/api/v1/server/models/unload", headers={"authorization": f"Bearer {chat}"})
    unloaded = client.post("/api/v1/server/models/unload",
                           headers={"authorization": f"Bearer {admin}", "x-request-id": "owner-call-0001"})
    chosen = client.post("/api/v1/server/profile", json={"profile": "light"},
                         headers={"authorization": f"Bearer {admin}"})
    assert (refused.status_code, denied.status_code, unloaded.status_code, chosen.status_code) == (401, 403, 200, 200)
    events = {e["event"]: e for e in AuditLog(home.audit_dir).tail(50)}
    assert events["auth_failed"]["request_id"] == refused.headers["x-request-id"]
    assert events["scope_denied"]["request_id"] == denied.headers["x-request-id"]
    assert events["admin_unload"]["request_id"] == "owner-call-0001" == unloaded.headers["x-request-id"]
    assert events["profile_selected"]["request_id"] == chosen.headers["x-request-id"]
    assert len({refused.headers["x-request-id"], denied.headers["x-request-id"], chosen.headers["x-request-id"]}) == 3


def test_the_audit_endpoint_filters_for_admin_keys_only(home: Home) -> None:
    store = KeyStore(home.keys_path)
    admin = {"authorization": f"Bearer {store.create('owner', ['admin'])[1]}"}
    chat = {"authorization": f"Bearer {store.create('laptop', ['chat'])[1]}"}
    client = _client(home)
    for _ in range(2):
        client.get("/v1/models", headers={"authorization": "Bearer not-a-key"})
    client.post("/api/v1/server/models/unload", headers=chat)
    assert client.get("/api/v1/server/audit?kind=auth_failed", headers=chat).status_code == 403
    failed = client.get("/api/v1/server/audit?kind=auth_failed&since=1h", headers=admin)
    assert failed.status_code == 200 and [e["event"] for e in failed.json()["events"]] == ["auth_failed"] * 2
    several = client.get("/api/v1/server/audit?kind=auth_failed&kind=scope_denied&count=3", headers=admin).json()
    # the newest three: the second failed key, the refused unload, and the refused look at the audit log itself
    assert [(e["event"], e.get("path")) for e in several["events"]] == [
        ("auth_failed", "/v1/models"), ("scope_denied", "/api/v1/server/models/unload"),
        ("scope_denied", "/api/v1/server/audit")]
    named = client.get("/api/v1/server/audit?key_name=laptop", headers=admin).json()["events"]
    assert named and all(e["key_name"] == "laptop" for e in named)
    later = client.get("/api/v1/server/audit?since=2999-01-01", headers=admin).json()
    assert later == {"events": []}
    for bad in ("since=yesterday", "kind=Not%20A%20Kind"):
        answer = client.get(f"/api/v1/server/audit?{bad}", headers=admin)
        assert answer.status_code == 400 and answer.json()["error"]["type"] == "invalid_request_error"


def test_server_logs_filters_on_the_command_line(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    log = AuditLog(home.audit_dir)
    log.event("auth_failed", client="203.0.113.7", sent="an unknown Asble key")
    log.event("key_created", key_name="laptop", key_id="0a1b2c3d", scopes=["chat"])
    log.event("profile_selected", key_name="owner", profile="light")
    root = str(home.root)
    assert dispatch(["server", "logs", "--kind", "auth_failed", "--since", "1d", "--home", root]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and "auth_failed" in lines[0] and "client=203.0.113.7" in lines[0]
    assert dispatch(["server", "logs", "--key", "laptop", "--json", "--home", root]) == 0
    assert [e["event"] for e in json.loads(capsys.readouterr().out)] == ["key_created"]
    assert dispatch(["server", "logs", "--kind", "admin_load", "--home", root]) == 0
    assert capsys.readouterr().out.strip() == "no event matches"
    assert dispatch(["server", "logs", "--since", "soon", "--home", root]) == 1
    assert "use 30m, 12h, 1d or 2w" in capsys.readouterr().err
    assert dispatch(["server", "logs", "-n", "2", "--home", root]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 2


def test_the_client_sends_the_filters() -> None:
    seen: list[httpx.URL] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json={"events": [{"ts": "2026-12-24T11:00:00Z", "event": "auth_failed"}]})

    client = RemoteClient(RemoteConfig(name="vps", url="http://127.0.0.1:8000"), "asb_" + "t" * 43,
                          transport=httpx.MockTransport(answer))
    events = client.audit(20, kinds=["auth_failed", "scope_denied"], since="1d", key_name="laptop")
    assert events == [{"ts": "2026-12-24T11:00:00Z", "event": "auth_failed"}]
    assert seen[0].path == "/api/v1/server/audit"
    assert urllib.parse.parse_qs(seen[0].query.decode()) == {"count": ["20"], "kind": ["auth_failed", "scope_denied"],
                                                             "since": ["1d"], "key_name": ["laptop"]}
    client.audit()
    assert urllib.parse.parse_qs(seen[1].query.decode()) == {"count": ["50"]}
