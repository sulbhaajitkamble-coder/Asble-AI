"""asble conversations export --all: every saved conversation and the settings, in one private zip
archive (backlog: export my data).  The home here holds fictional conversations and settings only."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import zipfile
from pathlib import Path

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services import export as export_module
from foundation_model.services.export import EXPORT_FORMAT, export_user_data
from foundation_model.services.paths import Home, PlatformError, write_json
from foundation_model.services.sessions import ConversationStore

BROKEN_ID = "20261201-101500-abcdef"  # a conversation file that cannot be read


def _home_with_data(tmp_path: Path) -> tuple[Home, list[str]]:
    home = Home(tmp_path / "home")
    store = ConversationStore(home)
    ids = []
    for title, question, answer in (("Trip", "Plan a day in Lisbon", "Start at the castle."),
                                    ("Recipe", "A soup for four", "Leeks, potatoes and stock.")):
        conversation = store.new("office", title)
        conversation.messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        conversation.routes = [{"model": "qwen3-0.6b", "location": "vps"}]
        store.save(conversation)
        ids.append(conversation.id)
    (home.sessions_dir / f"{BROKEN_ID}.json").write_text("[1, 2", encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"id": "x", "messages": [{"role": "user", "content": "not this"}]}), encoding="utf-8")
    os.symlink(outside, home.sessions_dir / "20261202-101500-abcdef.json")  # a link is not followed
    write_json(home.profiles_path, {"selected": "light"})
    write_json(home.router_path, {"external_enabled": False})
    home.kill_switch_path.write_text("", encoding="utf-8")
    write_json(home.providers_path, {"providers": {"office": {"base_url": "https://llm.example.org/v1"}}})
    write_json(home.remotes_path, {"remotes": {"office": {"url": "https://asble.example.org"}}})
    write_json(home.store.settings_path, {"default_model": "qwen3-0.6b"})
    write_json(home.favorites_path, {"favorites": ["Qwen/Qwen3-0.6B"]})
    memory = home.root / "memory"
    memory.mkdir()
    write_json(memory / "documents.json", {"documents": [{"name": "notes.md"}]})
    (memory / "chunks.jsonl").write_text('{"text": "the garden gate sticks"}\n', encoding="utf-8")
    os.symlink(tmp_path / "outside.json", memory / "linked.json")
    home.store.history_path.write_text("hello\n", encoding="utf-8")
    (home.root / "bench_history.jsonl").write_text('{"model": "qwen3-0.6b"}\n', encoding="utf-8")
    home.credentials_dir.mkdir(mode=0o700)
    home.credential_path("office").write_text("office-token-for-tests", encoding="utf-8")
    home.server_dir.mkdir()
    write_json(home.keys_path, {"keys": []})
    return home, ids


def test_everything_is_in_one_private_archive_and_nothing_secret(tmp_path: Path) -> None:
    home, ids = _home_with_data(tmp_path)
    assert ConversationStore(home).ids() == sorted([*ids, BROKEN_ID, "20261202-101500-abcdef"])
    target = tmp_path / "mine.zip"
    summary = export_user_data(home, target)
    assert summary["path"] == str(target) and summary["counts"] == {"conversations": 3, "settings": 7, "memory": 2,
                                                                    "history": 2}
    assert summary["unreadable_conversations"] == [BROKEN_ID]
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert summary["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    with zipfile.ZipFile(target) as archive:
        names = set(archive.namelist())
        assert {f"conversations/{i}.{kind}" for i in ids for kind in ("json", "md")} <= names
        assert f"conversations/{BROKEN_ID}.json" in names and f"conversations/{BROKEN_ID}.md" not in names
        assert {"settings/profiles.json", "settings/router.json", "settings/router.disabled",
                "settings/providers.json", "settings/remotes.json", "settings/store-settings.json",
                "settings/favorites.json", "memory/documents.json", "memory/chunks.jsonl",
                "history/chat-input-history", "history/bench_history.jsonl", "README.txt",
                "asble-export.json"} <= names
        assert not any(n.startswith(("credentials", "server")) or "20261202" in n or "linked" in n for n in names)
        assert all(stat.S_IMODE(info.external_attr >> 16) == 0o600 for info in archive.infolist())
        everything = b"".join(archive.read(n) for n in names)
        assert b"office-token-for-tests" not in everything and b"not this" not in everything
        markdown = archive.read(f"conversations/{ids[0]}.md").decode()
        assert "## You" in markdown and "Plan a day in Lisbon" in markdown and "## qwen3-0.6b (vps)" in markdown
        manifest = json.loads(archive.read("asble-export.json"))
        assert manifest["format"] == EXPORT_FORMAT and manifest["counts"] == summary["counts"]
        listed = {f["path"]: f for f in manifest["files"]}
        assert set(listed) == names - {"asble-export.json"}
        assert all(hashlib.sha256(archive.read(n)).hexdigest() == f["sha256"] and len(archive.read(n)) == f["bytes"]
                   for n, f in listed.items())
        readme = archive.read("README.txt").decode()
        assert "3 saved conversations" in readme and "keep this file private" in readme and "keys and tokens" in readme


def test_an_existing_file_is_kept_and_a_failed_export_leaves_nothing(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    home, _ = _home_with_data(tmp_path)
    taken = tmp_path / "taken.zip"
    taken.write_bytes(b"mine")
    with pytest.raises(PlatformError, match="exists; nothing was written"):
        export_user_data(home, taken)
    assert taken.read_bytes() == b"mine"
    with pytest.raises(PlatformError, match="does not exist"):
        export_user_data(home, tmp_path / "no-such-folder" / "x.zip")
    folder = tmp_path / "exports"
    folder.mkdir()
    named = Path(export_user_data(home, folder)["path"])
    assert named.parent == folder and named.name.startswith("asble-export-") and named.suffix == ".zip"
    calls = []

    def failing(self: object, name: str, path: Path) -> None:
        calls.append(name)
        if len(calls) == 3:
            raise OSError("the disk is full")

    monkeypatch.setattr(export_module._Writer, "add_file", failing)
    with pytest.raises(OSError, match="disk is full"):
        export_user_data(home, tmp_path / "cut-short.zip")
    assert not (tmp_path / "cut-short.zip").exists()


def test_the_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home, _ = _home_with_data(tmp_path)
    target = tmp_path / "mine.zip"
    assert dispatch(["conversations", "export", "--all", "-o", str(target), "--home", str(home.root)]) == 0
    out = capsys.readouterr().out
    assert f"wrote {target}" in out and "3 conversations (each as JSON and as Markdown), 7 settings files" in out
    assert f"could not be read, so only their JSON is in it: {BROKEN_ID}" in out and "keep the file private" in out
    again = tmp_path / "again.zip"
    assert dispatch(["conversations", "export", "--all", "-o", str(again), "--json", "--home", str(home.root)]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["history"] == 2 and again.is_file()
    assert dispatch(["conversations", "export", "--home", str(home.root)]) == 1
    assert "or use --all" in capsys.readouterr().err
    assert dispatch(["conversations", "export", BROKEN_ID, "--all", "--home", str(home.root)]) == 1
    assert "leave out the id" in capsys.readouterr().err
    empty = Home(tmp_path / "empty")
    assert dispatch(["conversations", "export", "--all", "-o", str(tmp_path / "e.zip"), "--home", str(empty.root)]) == 0
    out = capsys.readouterr().out
    assert "0 conversations" in out and "0 settings files" in out
    single = Home(tmp_path / "single")
    ConversationStore(single).save(ConversationStore(single).new("office", "One"))
    assert dispatch(["conversations", "export", "--all", "-o", str(tmp_path / "s.zip"), "--home", str(single.root)]) == 0
    out = capsys.readouterr().out
    assert "1 conversation (each" in out and "0 history files" in out
    with zipfile.ZipFile(tmp_path / "s.zip") as archive:
        assert "1 saved conversation, each twice" in archive.read("README.txt").decode()
