"""Automatic clean-up of saved conversations (backlog: automatic clean-up, opt-in): asble
conversations keep DAYS, asble conversations clean, and the clean-up when asble remote chat starts.
The conversations are fictional, and the server is a stand-in: no model runs."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from foundation_model.app import groups
from foundation_model.app.groups import dispatch
from foundation_model.services.paths import Home, PlatformError, read_json, write_json
from foundation_model.services.sessions import ConversationStore, keep_days, set_keep_days

NOW = time.time()
OLD = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW - 200 * 86_400))  # 200 days ago
RECENT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW - 86_400))  # yesterday


def _saved(store: ConversationStore, title: str, updated_at: str) -> str:
    conversation = store.new("office", title)
    conversation.messages = [{"role": "user", "content": title}]
    path = store.save(conversation)
    data = read_json(path, {})
    data["updated_at"] = updated_at
    write_json(path, data, private=True)
    return conversation.id


def _home(tmp_path: Path) -> tuple[Home, ConversationStore, dict[str, str]]:
    home = Home(tmp_path / "home")
    store = ConversationStore(home)
    ids = {"old": _saved(store, "Old trip", OLD), "older": _saved(store, "Old recipe", OLD),
           "recent": _saved(store, "This week", RECENT)}
    broken = store.directory / "20250101-000000-abcdef.json"
    broken.write_text("{not json", encoding="utf-8")
    os.utime(broken, (NOW - 300 * 86_400, NOW - 300 * 86_400))  # unreadable: its file's time counts
    outside = tmp_path / "outside.json"
    outside.write_text('{"updated_at": "2020-01-01T00:00:00Z"}', encoding="utf-8")
    os.symlink(outside, store.directory / "20200101-000000-abcdef.json")  # a link is never deleted through
    ids["broken"] = broken.stem
    return home, store, ids


def test_the_age_setting_is_off_by_default_and_checked(tmp_path: Path) -> None:
    home = Home(tmp_path / "home")
    assert keep_days(home) is None
    set_keep_days(home, 90)
    assert keep_days(home) == 90 and home.store.load_settings()["conversations_keep_days"] == 90
    set_keep_days(home, None)
    assert keep_days(home) is None and "conversations_keep_days" not in home.store.load_settings()
    for bad in (0, -1, 3651):
        with pytest.raises(PlatformError):
            set_keep_days(home, bad)
    home.store.save_settings({"conversations_keep_days": "90"})  # not a number: off, never a guess
    assert keep_days(home) is None


def test_old_conversations_are_found_and_deleted_except_the_spared(tmp_path: Path) -> None:
    _, store, ids = _home(tmp_path)
    old = store.older_than(90, now=NOW)
    assert [row["id"] for row in old] == [ids["broken"], *sorted([ids["old"], ids["older"]])]
    assert old[0]["unreadable"] is True and all(row["saved_at"] <= NOW - 90 * 86_400 for row in old)
    assert [row["id"] for row in store.older_than(0.5, now=NOW)][-1] == ids["recent"]
    removed = store.clean(90, now=NOW, spare=[ids["old"]])
    assert {row["id"] for row in removed} == {ids["older"], ids["broken"]}
    assert set(store.ids()) == {ids["old"], ids["recent"], "20200101-000000-abcdef"}
    assert (tmp_path / "outside.json").is_file()  # the linked file and its target are left


def test_the_keep_and_clean_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home, store, ids = _home(tmp_path)
    root = ["--home", str(home.root)]
    assert dispatch(["conversations", "keep", *root]) == 0
    assert "the automatic clean-up is off. To turn it on: asble conversations keep 90" in capsys.readouterr().out
    assert dispatch(["conversations", "clean", *root]) == 1
    assert "no age is set" in capsys.readouterr().err
    assert dispatch(["conversations", "keep", "90", *root]) == 0
    out = capsys.readouterr().out
    assert "not saved for 90 days are deleted when asble remote chat starts" in out
    assert "3 saved conversations are that old already" in out
    assert dispatch(["conversations", "clean", "--dry-run", *root]) == 0
    out = capsys.readouterr().out
    assert "Old trip" in out and "(unreadable)" in out and "This week" not in out and "--dry-run" in out
    assert dispatch(["conversations", "clean", *root]) == 0  # not a terminal: nothing without --yes
    assert "Nothing was deleted. To delete the 3 conversation(s) above, add --yes." in capsys.readouterr().out
    assert len(store.ids()) == 5
    assert dispatch(["conversations", "clean", "--yes", "--json", *root]) == 0
    assert set(store.ids()) == {ids["recent"], "20200101-000000-abcdef"}
    assert dispatch(["conversations", "clean", "--older-than", "0", *root]) == 1
    assert "--older-than is 1 to 3650 days" in capsys.readouterr().err
    for bad in ("abc", "4000"):
        assert dispatch(["conversations", "keep", bad, *root]) == 1
    capsys.readouterr()
    assert dispatch(["conversations", "keep", "off", "--json", *root]) == 0
    assert '"keep_days": null' in capsys.readouterr().out and keep_days(home) is None


class _FakeClient:
    config = SimpleNamespace(name="office", url="https://asble.example.org")

    def status(self) -> dict[str, Any]:
        return {"location": "vps", "selected_profile": "light", "model": {"context": 4096}}


def _chat_without_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(groups, "_remote_store", lambda args: SimpleNamespace(client=lambda server: _FakeClient()))

    def leave(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", leave)


def test_the_chat_cleans_up_when_it_starts_but_keeps_the_one_it_continues(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    home, store, ids = _home(tmp_path)
    _chat_without_server(monkeypatch)
    root = ["--home", str(home.root)]
    assert dispatch(["remote", "chat", *root]) == 0  # off by default: nothing is deleted
    assert len(store.ids()) == 5 and "automatic clean-up" not in capsys.readouterr().out
    set_keep_days(home, 90)
    assert dispatch(["remote", "chat", "--resume", ids["old"], *root]) == 0
    out = capsys.readouterr().out
    assert "(automatic clean-up: deleted 2 conversations not saved for 90 days or more" in out
    assert f"(continuing {ids['old']}" in out
    assert set(store.ids()) == {ids["old"], ids["recent"], "20200101-000000-abcdef"}
