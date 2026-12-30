"""API keys with end dates, one-step rotation, and when each key was last used (backlog 238, 239, 244)."""

from __future__ import annotations

import calendar
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from foundation_model.app.groups import dispatch
from foundation_model.services import keys as keys_module
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.audit import AuditLog
from foundation_model.services.keys import KeyStore, parse_expiry, utc_seconds
from foundation_model.services.paths import Home, PlatformError
from foundation_model.services.security import audit as security_audit
from foundation_model.services.usage import UsageLedger, UsageRecord

LATER = "2999-01-01T00:00:00Z"  # a time after every end date these tests give
COMPLETION = {"prompt": "Once upon", "max_tokens": 1, "temperature": 0}


@pytest.fixture()
def home(tiny_store: Any) -> Home:
    return Home(tiny_store.home, store=tiny_store)


def _client(home: Home) -> TestClient:
    ctx = ServerContext(home, PlatformSettings(location_label="vps", preload=False))
    return TestClient(create_server_app(ctx), base_url="http://127.0.0.1:8000")


def _auth(token: str) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


def _utc(text: str) -> float:
    return float(calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M:%SZ")))


def test_end_dates_are_read_from_durations_dates_and_times() -> None:
    now = _utc("2027-01-31T12:00:00Z")
    assert parse_expiry("12h", now=now) == "2027-02-01T00:00:00Z"
    assert parse_expiry("30d", now=now) == "2027-03-02T12:00:00Z"
    assert parse_expiry("2w", now=now) == "2027-02-14T12:00:00Z"
    assert parse_expiry(" 2027-02-03 ", now=now) == "2027-02-03T00:00:00Z"  # the start of that day, UTC
    assert parse_expiry("2027-02-03T18:30:00Z", now=now) == "2027-02-03T18:30:00Z"
    for passed in ("2027-01-31", "2027-01-31T12:00:00Z", "0h"):
        with pytest.raises(PlatformError, match="has passed"):
            parse_expiry(passed, now=now)
    for junk in ("soon", "30", "3 days", "2027-02-30", "2027-02-03 18:30", "-1d", "1y"):
        with pytest.raises(PlatformError, match="use 12h, 30d or 2w"):
            parse_expiry(junk, now=now)


def test_a_key_ends_at_its_end_date(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = KeyStore(tmp_path / "keys.json")
    for bad in ("2020-01-01T00:00:00Z", "tomorrow"):
        with pytest.raises(PlatformError, match="not a later UTC time"):
            store.create("laptop", expires_at=bad)
    record, token = store.create("laptop", expires_at=parse_expiry("1h"))
    assert record.active and record.state == "active" and store.verify(token) == record
    assert record.public()["expires_at"] == record.expires_at and record.public()["state"] == "active"
    monkeypatch.setattr(keys_module, "_now", lambda: LATER)  # without changing the file: the cache must not hide it
    assert store.verify(token) is None and store.active() == []
    assert store.records()[0].state == "expired" and store.identify(token) == store.records()[0]
    assert store.identify("asb_" + "x" * 43) is None
    # an end date that cannot be read counts as passed (a hand-edited file fails closed)
    data = json.loads((tmp_path / "keys.json").read_text())
    data["keys"][0]["expires_at"] = "next tuesday"
    (tmp_path / "keys.json").write_text(json.dumps(data))
    monkeypatch.undo()
    assert store.verify(token) is None and store.records()[0].state == "expired"


def test_the_server_refuses_an_expired_key_with_its_end_date(home: Home, monkeypatch: pytest.MonkeyPatch) -> None:
    store = KeyStore(home.keys_path)
    temporary, token = store.create("visitor", expires_at=parse_expiry("2h"))
    revoked = store.create("old-laptop")[1]
    store.revoke("old-laptop")
    client = _client(home)
    assert client.get("/v1/models", headers=_auth(token)).status_code == 200
    monkeypatch.setattr(keys_module, "_now", lambda: LATER)
    refused = client.get("/v1/models", headers=_auth(token))
    assert refused.status_code == 401 and refused.headers["www-authenticate"] == "Bearer"
    assert refused.json()["error"]["code"] == "expired_api_key"
    assert temporary.expires_at in refused.json()["error"]["message"]
    gone = client.get("/v1/models", headers=_auth(revoked))
    assert gone.status_code == 401 and gone.json()["error"]["code"] == "invalid_api_key"  # nothing more for a revoked key
    unknown = client.get("/v1/models", headers=_auth("asb_" + "q" * 43))
    assert unknown.json()["error"]["code"] == "invalid_api_key"
    failures = [e for e in AuditLog(home.audit_dir).tail(20) if e["event"] == "auth_failed"]
    assert [(e.get("key_name"), e["sent"]) for e in failures] == [
        ("visitor", "the expired key visitor"), ("old-laptop", "the revoked key old-laptop"),
        (None, "an unknown Asble key")]
    text = (home.audit_dir / "audit.jsonl").read_text(encoding="utf-8")
    assert token not in text and revoked not in text


def test_rotation_replaces_a_key_in_one_write(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    store = KeyStore(tmp_path / "keys.json", audit=lambda kind, **fields: events.append((kind, fields)))
    old, old_token = store.create("laptop", ["chat", "admin"], note="my laptop", expires_at=parse_expiry("30d"))
    new, new_token, replaced = store.rotate("laptop")
    assert replaced.id == old.id and new.id != old.id and new_token != old_token
    assert (new.name, new.scopes, new.note, new.expires_at) == ("laptop", ["admin", "chat"], "my laptop", old.expires_at)
    assert store.verify(new_token) == new and store.verify(old_token) is None
    stored = {r.id: r for r in store.records()}
    assert stored[old.id].revoked_at == new.created_at and stored[old.id].extra == {"rotated_to": new.id}
    assert stored[new.id].extra == {"rotated_from": old.id} and stored[new.id].active
    assert events[-2:] == [
        ("key_created", {"key_name": "laptop", "key_id": new.id, "scopes": ["admin", "chat"], "rotated_from": old.id}),
        ("key_revoked", {"key_name": "laptop", "key_id": old.id, "rotated_to": new.id})]
    assert new_token not in repr(events) and old_token not in repr(events)
    later = parse_expiry("90d")
    third, _, _ = store.rotate(new.id, expires_at=later)  # by id, with a new end date
    assert third.expires_at == later
    with pytest.raises(PlatformError, match="no active key named 'phone'"):
        store.rotate("phone")
    assert len(store.records()) == 3


def test_an_expired_key_is_replaced_by_a_new_one_not_rotated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = KeyStore(tmp_path / "keys.json")
    old = store.create("visitor", expires_at=parse_expiry("1h"))[0]
    monkeypatch.setattr(keys_module, "_now", lambda: LATER)
    with pytest.raises(PlatformError, match=r"expired at .*asble server keys create visitor"):
        store.rotate("visitor")
    new = store.create("visitor")[0]  # allowed: the expired key is no longer active
    assert store.find("visitor") == new
    assert store.revoke("visitor").id == new.id  # revoking a name revokes the expired key with it
    assert all(r.revoked_at for r in store.records()) and old.id in {r.id for r in store.records()}


def test_last_use_comes_from_the_usage_ledger(tmp_path: Path) -> None:
    store = KeyStore(tmp_path / "keys.json")
    laptop, phone, unused = (store.create(name)[0] for name in ("laptop", "phone", "unused"))
    start = utc_seconds(laptop.created_at)
    ledger = UsageLedger(tmp_path / "usage")
    assert ledger.last_use(store.records(), utc_seconds) == {}  # no ledger yet

    def use(name: str, key_id: str, at: float) -> None:
        ledger.record(UsageRecord(request_id=f"r{at}", key=name, key_id=key_id, model="m", location="vps", status=200,
                                  ts=at))

    use("laptop", laptop.id, start + 10)
    use("laptop", laptop.id, start + 50)
    use("laptop", laptop.id, start + 20)  # lines need not be in order
    use("phone", "", start + 30)  # a line from before the ledger recorded key ids: matched by name
    use("someone", "", start + 40)  # a name no key has
    assert ledger.last_use(store.records(), utc_seconds) == {laptop.id: start + 50, phone.id: start + 30}
    # a key used only in an earlier month is still found, and a later month wins over an earlier one
    month_ago = start - 40 * 86400
    use("unused", unused.id, month_ago)
    use("laptop", laptop.id, month_ago)
    assert len(list((tmp_path / "usage").glob("*.jsonl"))) == 2
    found = ledger.last_use(store.records(), utc_seconds)
    assert found[unused.id] == month_ago and found[laptop.id] == start + 50
    (tmp_path / "usage" / "notes.jsonl").write_text("not a month\n")  # other files are left alone
    with (tmp_path / "usage" / f"{time.strftime('%Y-%m', time.gmtime(start))}.jsonl").open("a") as handle:
        handle.write('{"ts": "x"}\n{"cut short by a crash"\n')
    assert ledger.last_use(store.records(), utc_seconds) == found


def test_old_lines_go_to_the_key_that_had_the_name_then(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = KeyStore(tmp_path / "keys.json")
    monkeypatch.setattr(keys_module, "_now", lambda: "2026-01-01T00:00:00Z")
    first = store.create("laptop")[0]
    monkeypatch.setattr(keys_module, "_now", lambda: "2026-06-01T00:00:00Z")
    second, _, _ = store.rotate("laptop")
    monkeypatch.undo()
    rotated = _utc("2026-06-01T00:00:00Z")
    ledger = UsageLedger(tmp_path / "usage")

    def use(at: float, key_id: str = "") -> None:
        ledger.record(UsageRecord(request_id=f"r{at}", key="laptop", key_id=key_id, model="m", location="vps",
                                  status=200, ts=at))

    use(rotated - 3600)  # a line without a key id, from when only the first key had the name
    use(_utc("2025-12-01T00:00:00Z"))  # from before either key existed: neither key's
    assert ledger.last_use(store.records(), utc_seconds) == {first.id: rotated - 3600}
    use(rotated + 3600, second.id)
    assert ledger.last_use(store.records(), utc_seconds) == {first.id: rotated - 3600, second.id: rotated + 3600}


def test_key_commands_end_dates_rotation_and_last_use(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    root = str(home.root)
    assert dispatch(["server", "keys", "create", "laptop", "--expires", "30d", "--home", root]) == 0
    out = capsys.readouterr().out
    first = next(word for word in out.split() if word.startswith("asb_"))
    assert "until 20" in out and "shown only this once" in out
    assert dispatch(["server", "keys", "create", "phone", "--expires", "2020-01-01", "--home", root]) == 1
    assert "end date '2020-01-01' has passed" in capsys.readouterr().err
    client = _client(home)
    assert client.post("/v1/completions", json=COMPLETION, headers=_auth(first)).status_code == 200
    line = UsageLedger(home.usage_dir).records()[-1]
    assert line["key"] == "laptop" and line["key_id"] == KeyStore(home.keys_path).find("laptop").id  # type: ignore[union-attr]

    assert dispatch(["server", "keys", "list", "--json", "--home", root]) == 0
    (listed,) = json.loads(capsys.readouterr().out)
    assert listed["state"] == "active" and listed["expires_at"].startswith("20") and listed["last_used"]
    assert abs(_utc(listed["last_used"]) - time.time()) < 120 and "sha256" not in listed

    assert dispatch(["server", "keys", "rotate", "laptop", "--home", root]) == 0
    out = capsys.readouterr().out
    second = next(word for word in out.split() if word.startswith("asb_") and len(word) > 20)
    assert second != first and "was revoked" in out and "shown only this once" in out
    assert f"until {listed['expires_at']}" in out  # the end date carries over
    assert client.post("/v1/completions", json=COMPLETION, headers=_auth(first)).status_code == 401
    assert client.post("/v1/completions", json=COMPLETION, headers=_auth(second)).status_code == 200

    secret = home.root / "laptop.key"
    assert dispatch(["server", "keys", "rotate", "laptop", "--expires", "90d", "--output", str(secret),
                     "--home", root]) == 0
    out = capsys.readouterr().out
    third = secret.read_text().strip()
    assert third.startswith("asb_") and third not in out and third[:8] not in out
    assert f"The old key laptop ({second[:8]}…" in out  # the old key's start is shown, to tell it apart
    assert secret.stat().st_mode & 0o777 == 0o600

    assert dispatch(["server", "keys", "list", "--home", root]) == 0
    table = capsys.readouterr().out
    assert "last used" in table and "ends" in table
    rows = [row for row in table.splitlines() if row.startswith("laptop")]
    assert len(rows) == 3 and sum("revoked 20" in row for row in rows) == 2 and "no record" in rows[-1]
    assert first not in table and second not in table and third not in table
    events = [(e["event"], e.get("rotated_from"), e.get("rotated_to")) for e in AuditLog(home.audit_dir).tail(20)
              if e["event"] in ("key_created", "key_revoked")]
    assert [kind for kind, _, _ in events] == ["key_created", "key_created", "key_revoked", "key_created", "key_revoked"]
    assert events[1][1] and events[2][2] and events[1][1] != events[3][1]


def test_the_security_audit_warns_about_keys_that_end_soon(home: Home) -> None:
    store = KeyStore(home.keys_path)
    store.create("owner", ["admin"])
    store.create("visitor", expires_at=parse_expiry("2d"))
    ending = {c["check"]: c for c in security_audit(home)}["key end dates"]
    assert ending["status"] == "warn" and "visitor" in ending["detail"] and "owner" not in ending["detail"]
    assert ending["fix"] == "renew with: asble server keys rotate NAME --expires 90d"
    store.rotate("visitor", expires_at=parse_expiry("30d"))
    assert "key end dates" not in {c["check"] for c in security_audit(home)}
