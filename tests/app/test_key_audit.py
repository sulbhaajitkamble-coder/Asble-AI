"""Creating and revoking API keys is recorded in the audit log, and entries keep the key's name (never the key)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from foundation_model.app.groups import dispatch
from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app
from foundation_model.services.audit import AuditLog
from foundation_model.services.keys import KeyStore
from foundation_model.services.paths import Home, PlatformError


def test_the_key_store_reports_each_change_without_the_key(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    keys = KeyStore(tmp_path / "keys.json", audit=lambda kind, **fields: events.append((kind, fields)))
    record, token = keys.create("laptop", ["chat"], note="my laptop")
    assert events == [("key_created", {"key_name": "laptop", "key_id": record.id, "scopes": ["chat"]})]
    assert token not in repr(events) and record.sha256 not in repr(events) and record.hint not in repr(events)
    keys.revoke(record.id)
    assert events[-1] == ("key_revoked", {"key_name": "laptop", "key_id": record.id})
    with pytest.raises(PlatformError, match="no active key"):
        keys.revoke("laptop")  # already revoked: nothing changes, nothing is recorded
    assert len(events) == 2
    KeyStore(tmp_path / "keys.json").create("phone")  # without a callback, as before


def test_the_key_commands_write_audit_entries(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = Home(tmp_path / "home")
    assert dispatch(["server", "keys", "create", "laptop", "--home", str(home.root)]) == 0
    token = next(word for word in capsys.readouterr().out.split() if word.startswith("asb_"))
    assert dispatch(["server", "keys", "revoke", "laptop", "--home", str(home.root)]) == 0
    entries = AuditLog(home.audit_dir).tail(10)
    assert [(e["event"], e["key_name"], e["scopes"] if "scopes" in e else None) for e in entries] == [
        ("key_created", "laptop", ["chat"]), ("key_revoked", "laptop", None)]
    text = (home.audit_dir / "audit.jsonl").read_text(encoding="utf-8")
    assert token not in text and token[:8] not in text


def test_server_entries_name_the_key_that_acted(tiny_store: Any) -> None:
    home = Home(tiny_store.home, store=tiny_store)
    admin = KeyStore(home.keys_path).create("owner", ["admin"])[1]
    chat = KeyStore(home.keys_path).create("laptop", ["chat"])[1]
    client = TestClient(create_server_app(ServerContext(home, PlatformSettings(location_label="vps", preload=False))),
                        base_url="http://127.0.0.1:8000")
    assert client.post("/api/v1/server/models/unload", headers={"authorization": f"Bearer {admin}"}).status_code == 200
    denied = client.post("/api/v1/server/models/unload", headers={"authorization": f"Bearer {chat}"})
    assert denied.status_code == 403
    entries = {e["event"]: e for e in AuditLog(home.audit_dir).tail(20)}
    assert entries["admin_unload"]["key_name"] == "owner"
    assert entries["scope_denied"]["key_name"] == "laptop" and entries["scope_denied"]["scope"] == "admin"
    text = (home.audit_dir / "audit.jsonl").read_text(encoding="utf-8")
    assert admin not in text and chat not in text
