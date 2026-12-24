"""Each model keeps its own published LoRA adapter: the Run 2 adapter stays in ASBLE_HOME/adapter,
where the installers put it, and adapters published later go in ASBLE_HOME/adapters/<model>.  The
chat applies the adapter that fits the model it loads, and prefers the one this project published
for it; installing one never touches another model's.  Downloads come from a loopback file server,
never from GitHub, and the tiny models have random weights."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from http_testkit import FileServer

from foundation_model.adapters.lora import ADAPTER_CONFIG_FILE
from foundation_model.app import catalog
from foundation_model.app.adapter import (adapter_candidates, adapter_places, adapter_state, install_adapter,
                                          installed_copy)
from foundation_model.app.catalog import ADAPTERS_DIR, RUN_002_ADAPTER, CatalogError, PinnedAdapter, resolve
from foundation_model.app.chat import ChatOptions, pick_adapter
from foundation_model.app.store import Store
from foundation_model.interop.base_model import PinnedFile
from foundation_model.services.registry import model_records


@dataclasses.dataclass(frozen=True)
class LocalAdapter(PinnedAdapter):
    """A pinned adapter whose files come from the test's loopback server."""

    server: str = ""

    def file_url(self, file_name: str) -> str:
        return f"{self.server}/files/{file_name}"


def _files(name: str, base_sha: str | None) -> dict[str, bytes]:
    config = {"name": name, "base": {"weights_sha256": base_sha}}
    return {ADAPTER_CONFIG_FILE: json.dumps(config).encode(), "adapter.safetensors": name.encode() * 300}


def _write(directory: Path, files: dict[str, bytes]) -> Path:
    directory.mkdir(parents=True)
    for name, data in files.items():
        (directory / name).write_bytes(data)
    return directory


@pytest.fixture()
def serve() -> Iterator[Callable[[dict[str, bytes]], FileServer]]:
    """Start a loopback server for one adapter's files (each adapter has the same file names)."""
    started: list[FileServer] = []

    def start(files: dict[str, bytes]) -> FileServer:
        server = FileServer()
        server.files.update(files)
        started.append(server)
        return server

    yield start
    for server in started:
        server.close()


def _publish(monkeypatch: pytest.MonkeyPatch, alias: str, files: dict[str, bytes], server: FileServer,
             base_sha: str | None) -> LocalAdapter:
    """Make the catalog entry ``alias`` carry an adapter of its own, in ``adapters/<model>``."""
    entry = resolve(alias)
    adapter = LocalAdapter(name=f"test-{entry.name}", title=f"Test adapter for {entry.name}", repo="example/repo",
                           branch="adapter-test", commit="c" * 40,
                           files=tuple(PinnedFile(n, len(d), hashlib.sha256(d).hexdigest()) for n, d in files.items()),
                           base_weights_sha256=base_sha or "", trained_by="nobody (test)",
                           summary="no measured effect", report="docs/NONE.md", folder=f"{ADAPTERS_DIR}/{entry.name}",
                           server=server.url("").rsplit("/files/", 1)[0])
    published = dataclasses.replace(entry, adapter=adapter)
    for key in (published.name, *published.aliases):
        monkeypatch.setitem(catalog._INDEX, key, published)
    return adapter


# ---------------------------------------------------------------------------------- the folder
def test_an_adapter_folder_is_the_installers_one_or_one_per_model() -> None:
    assert RUN_002_ADAPTER.folder == "adapter"  # where the installers already put it
    assert dataclasses.replace(RUN_002_ADAPTER, folder="adapters/qwen3-0.6b").folder == "adapters/qwen3-0.6b"
    for bad in ("", "/tmp/adapter", "adapters", "adapters/", "adapters/.", "adapters/..", "adapters/.hidden",
                "adapters/qwen3-0.6b.partial", "adapters/a/b", "adapters\\qwen3-0.6b", "adapters/a\\b",
                "models/qwen3-0.6b", "adapter/qwen3-0.6b", "../adapter", "./adapter"):
        with pytest.raises(CatalogError):
            dataclasses.replace(RUN_002_ADAPTER, folder=bad)


def test_the_places_cover_every_adapter_folder_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared = tmp_path / "opt-asble"
    (shared / ADAPTERS_DIR / "qwen3-4b").mkdir(parents=True)
    monkeypatch.setattr("foundation_model.app.store.installer_home", lambda: shared)
    store = Store(tmp_path / "home")
    for name in ("qwen3-0.6b", "qwen2.5-7b", ".hidden", "qwen3-4b.partial"):
        (store.home / ADAPTERS_DIR / name).mkdir(parents=True)
    (store.home / ADAPTERS_DIR / "notes.txt").write_text("not a folder")
    assert adapter_places(store) == [store.home / "adapter", store.home / ADAPTERS_DIR / "qwen2.5-7b",
                                     store.home / ADAPTERS_DIR / "qwen3-0.6b", shared / "adapter",
                                     shared / ADAPTERS_DIR / "qwen3-4b"]
    light = dataclasses.replace(RUN_002_ADAPTER, folder=f"{ADAPTERS_DIR}/qwen3-0.6b")
    assert adapter_places(store, light) == [store.home / ADAPTERS_DIR / "qwen3-0.6b", shared / ADAPTERS_DIR / "qwen3-0.6b"]
    assert adapter_places(store, RUN_002_ADAPTER) == [store.home / "adapter", shared / "adapter"]
    assert adapter_places(Store(tmp_path / "empty")) == [tmp_path / "empty" / "adapter", shared / "adapter",
                                                        shared / ADAPTERS_DIR / "qwen3-4b"]


# ---------------------------------------------------------------------------------- two models, two adapters
def test_each_model_keeps_its_own_adapter(tiny_store: Any, serve: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    medium = tiny_store.get("medium")
    medium_files = _files("medium-own", medium.weights_sha256)
    _write(tiny_store.adapter_dir, medium_files)  # the Run 2 layout: medium's adapter in ASBLE_HOME/adapter
    think_sha = tiny_store.get("think").weights_sha256
    think_files = _files("think-published", think_sha)
    server = serve(think_files)
    adapter = _publish(monkeypatch, "think", think_files, server, think_sha)
    think = tiny_store.get("think")
    assert think.catalog is not None and think.catalog.adapter is adapter
    target = tiny_store.home / ADAPTERS_DIR / think.name

    assert pick_adapter(tiny_store, think, ChatOptions()) is None  # medium's adapter does not fit it
    state = adapter_state(tiny_store, think)
    assert state.status == "missing" and state.path == target  # medium's adapter is not in the way
    assert install_adapter(tiny_store, adapter, approved=True) == target
    assert installed_copy(tiny_store, adapter) == target and adapter_state(tiny_store, think).status == "installed"
    assert not target.with_name(target.name + ".partial").exists()
    assert {p.name: p.read_bytes() for p in tiny_store.adapter_dir.iterdir()} == medium_files  # untouched
    requests = len(server.log)
    assert install_adapter(tiny_store, adapter, approved=True) == target and len(server.log) == requests

    assert pick_adapter(tiny_store, medium, ChatOptions()) == tiny_store.adapter_dir
    assert pick_adapter(tiny_store, think, ChatOptions()) == target
    assert pick_adapter(tiny_store, think, ChatOptions(no_adapter=True)) is None
    records = {record.name: record.adapter for record in model_records(tiny_store)}
    assert records[medium.name] is not None and records[medium.name]["path"] == str(tiny_store.adapter_dir)
    assert records[think.name] is not None and records[think.name]["path"] == str(target)
    assert records[think.name]["title"] == adapter.title  # recognised as the published one


def test_the_published_adapter_wins_over_another_one_for_the_same_weights(tiny_store: Any, serve: Any,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    think_sha = tiny_store.get("think").weights_sha256
    mine = _write(tiny_store.adapter_dir, _files("my-own", think_sha))  # trained by the user on the same weights
    files = _files("think-published", think_sha)
    adapter = _publish(monkeypatch, "think", files, serve(files), think_sha)
    think = tiny_store.get("think")
    assert pick_adapter(tiny_store, think, ChatOptions()) == mine  # the published one is not installed yet
    published = install_adapter(tiny_store, adapter, approved=True)
    assert adapter_candidates(tiny_store, think)[:2] == [published, mine]
    assert pick_adapter(tiny_store, think, ChatOptions()) == published
    assert pick_adapter(tiny_store, think, ChatOptions(adapter=str(mine))) == mine  # --adapter still chooses
    [record] = [r.adapter for r in model_records(tiny_store) if r.name == think.name]
    assert record is not None and record["path"] == str(published)


def test_a_different_adapter_in_a_models_folder_is_never_replaced(tiny_store: Any, serve: Any,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.interop.base_model import FetchError

    think_sha = tiny_store.get("think").weights_sha256
    files = _files("think-published", think_sha)
    server = serve(files)
    adapter = _publish(monkeypatch, "think", files, server, think_sha)
    think = tiny_store.get("think")
    target = tiny_store.home / ADAPTERS_DIR / think.name
    _write(target, _files("someone-else", think_sha))
    assert adapter_state(tiny_store, think).status == "other"
    with pytest.raises(FetchError, match="already holds a different adapter"):
        install_adapter(tiny_store, adapter, approved=True)
    assert server.log == [] and json.loads((target / ADAPTER_CONFIG_FILE).read_text())["name"] == "someone-else"
