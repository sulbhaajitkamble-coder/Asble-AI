"""asble storage clean: what interrupted pulls left, removed only after a yes (backlog 69)."""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.paths import Home
from foundation_model.services.storage import BUSY_SECONDS, clean_unfinished, unfinished_files

HOUR = 3600.0


def _old(path: Path, age: float = 2 * HOUR) -> None:
    when = time.time() - age
    os.utime(path, (when, when), follow_symlinks=False)


@pytest.fixture()
def home(tiny_store: Any, tmp_path: Path) -> Home:
    """A home with an installed model, and what three interrupted pulls left."""
    store = tiny_store
    downloads = store.downloads_dir
    (downloads / "qwen3-4b").mkdir(parents=True)
    part = downloads / "qwen3-4b" / "model-00001-of-00003.safetensors.part"
    part.write_bytes(b"x" * 3000)
    (downloads / "qwen3-4b" / "config.json").write_text("{}")  # a finished download
    _old(part)
    (downloads / "qwen3-8b").mkdir()
    fresh = downloads / "qwen3-8b" / "model.safetensors.part"  # a pull may still be writing this one
    fresh.write_bytes(b"y" * 500)
    outside = tmp_path / "elsewhere.part"
    outside.write_bytes(b"keep me")
    (downloads / "link.part").symlink_to(outside)
    conversion = store.models_dir / "qwen3-4b.partial"
    (conversion / "sub").mkdir(parents=True)
    (conversion / "weights.safetensors").write_bytes(b"z" * 7000)
    (conversion / "sub" / "tokenizer.json").write_bytes(b"t" * 100)
    for path in (conversion / "weights.safetensors", conversion / "sub" / "tokenizer.json", conversion / "sub",
                 conversion):
        _old(path)
    (store.models_dir / "not-a-folder.partial").write_text("a file, not a conversion")
    return Home(store.home, store=store)


def test_unfinished_files_are_listed_with_what_is_busy(home: Home) -> None:
    report = unfinished_files(home)
    items = {Path(item["path"]).name: item for item in report["unfinished"]}
    assert set(items) == {"model-00001-of-00003.safetensors.part", "model.safetensors.part", "qwen3-4b.partial"}
    assert items["model-00001-of-00003.safetensors.part"] | {"changed": None} == {
        "kind": "download", "path": str(home.store.downloads_dir / "qwen3-4b" / "model-00001-of-00003.safetensors.part"),
        "bytes": 3000, "changed": None, "busy": False}
    assert items["model.safetensors.part"]["busy"] is True
    assert items["qwen3-4b.partial"]["kind"] == "conversion" and items["qwen3-4b.partial"]["bytes"] == 7100
    assert report["removable_bytes"] == 10100
    assert report["finished_downloads"] == [{"folder": str(home.store.downloads_dir / "qwen3-4b"), "bytes": 2}]
    later = unfinished_files(home, now=time.time() + BUSY_SECONDS + 1)
    assert all(not item["busy"] for item in later["unfinished"]) and later["removable_bytes"] == 10600


def test_clean_removes_only_what_is_unfinished_and_idle(home: Home, tmp_path: Path) -> None:
    installed = [m.name for m in home.store.installed()]
    report = clean_unfinished(home)
    assert sorted(Path(item["path"]).name for item in report["removed"]) == [
        "model-00001-of-00003.safetensors.part", "qwen3-4b.partial"]
    assert report["freed_bytes"] == 10100
    downloads, models = home.store.downloads_dir, home.store.models_dir
    assert not (downloads / "qwen3-4b" / "model-00001-of-00003.safetensors.part").exists()
    assert not (models / "qwen3-4b.partial").exists()
    assert (downloads / "qwen3-8b" / "model.safetensors.part").exists()  # busy: left
    assert (downloads / "qwen3-4b" / "config.json").exists() and (models / "not-a-folder.partial").exists()
    assert (downloads / "link.part").is_symlink() and (tmp_path / "elsewhere.part").read_bytes() == b"keep me"
    assert [m.name for m in home.store.installed()] == installed
    assert clean_unfinished(home)["removed"] == []  # nothing more to do


def test_the_command_asks_first(home: Home, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    root = str(home.root)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert dispatch(["storage", "clean", "--home", root]) == 0
    out = capsys.readouterr().out
    assert "downloads/qwen3-4b/model-00001-of-00003.safetensors.part" in out and "models/qwen3-4b.partial" in out
    assert "a pull may still be writing it; left" in out and "holds 2 B of finished downloads" in out
    assert "Nothing was removed. To remove the 2 unfinished item(s) above (10.1 kB), add --yes." in out
    assert (home.store.models_dir / "qwen3-4b.partial").exists()

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr("sys.stdin", Terminal("n\n"))
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert dispatch(["storage", "clean", "--home", root]) == 0
    assert "Nothing was removed." in capsys.readouterr().out and (home.store.models_dir / "qwen3-4b.partial").exists()
    asked: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or "y")
    assert dispatch(["storage", "clean", "--home", root]) == 0
    assert "starts again from the beginning" in asked[0]
    assert "Removed 2 unfinished item(s), 10.1 kB freed." in capsys.readouterr().out
    assert not (home.store.models_dir / "qwen3-4b.partial").exists()


def test_the_command_with_yes_and_json(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    root = str(home.root)
    assert dispatch(["storage", "clean", "--json", "--home", root]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["removed"] == [] and len(listed["unfinished"]) == 3
    assert dispatch(["storage", "clean", "--yes", "--json", "--home", root]) == 0
    done = json.loads(capsys.readouterr().out)
    assert len(done["removed"]) == 2 and done["freed_bytes"] == 10100
    assert dispatch(["storage", "clean", "--yes", "--home", root]) == 0
    out = capsys.readouterr().out
    assert "Removed" not in out and "a pull may still be writing it" in out


def test_an_empty_home(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert dispatch(["storage", "clean", "--home", str(tmp_path / "new")]) == 0
    assert "Nothing unfinished in downloads or models." in capsys.readouterr().out
