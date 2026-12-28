"""The LoRA adapter this project published for `medium`: pinned, verified when downloaded, never
replacing another adapter, applied only to the bf16 weights it was trained on, and optional
(`--no-adapter`).  Downloads come from a loopback file server, never from GitHub."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from http_testkit import FileServer

from foundation_model.app import catalog
from foundation_model.app.adapter import adapter_for, adapter_state, install_adapter, installed_copy
from foundation_model.app.catalog import RUN_002_ADAPTER, PinnedAdapter, resolve
from foundation_model.app.cli import main
from foundation_model.app.commands import offer_pull
from foundation_model.app.screen import PlainScreen
from foundation_model.app.store import InstalledModel, Store
from foundation_model.evaluation.gate import release_problems
from foundation_model.interop.base_model import EXPECTED_IMPORT, FetchError, PinnedFile


@dataclasses.dataclass(frozen=True)
class LocalAdapter(PinnedAdapter):
    """A pinned adapter whose files come from the test's loopback server."""

    server: str = ""

    def file_url(self, file_name: str) -> str:
        return f"{self.server}/files/{file_name}"


FILES = {"adapter_config.json": json.dumps({"name": "test-adapter", "base": {}}).encode(),
         "adapter.safetensors": bytes(range(256)) * 64}


def _pinned(files: dict[str, bytes]) -> tuple[PinnedFile, ...]:
    return tuple(PinnedFile(name, len(data), hashlib.sha256(data).hexdigest()) for name, data in files.items())


@pytest.fixture()
def server() -> Iterator[FileServer]:
    srv = FileServer()
    srv.files.update(FILES)
    yield srv
    srv.close()


def _adapter(server: FileServer, base_sha: str = "b" * 64) -> LocalAdapter:
    return LocalAdapter(name="test-adapter", title="Test adapter", repo="example/repo", branch="adapter-x",
                        commit="c" * 40, files=_pinned(FILES), base_weights_sha256=base_sha,
                        trained_by="nobody (test)", summary="no measured effect", report="docs/NONE.md",
                        server=server.url("").rsplit("/files/", 1)[0])


def _copy(entry: Any, *, precision: str = "bf16", sha: str = "b" * 64, path: Path = Path("/nowhere")) -> InstalledModel:
    return InstalledModel(name=entry.name, path=path, catalog=entry, precision=precision, weights_bytes=1,
                          weights_sha256=sha)


# ---------------------------------------------------------------------------------- the pin
def test_medium_carries_the_published_run_2_adapter() -> None:
    medium = resolve("medium")
    assert medium.adapter is RUN_002_ADAPTER and medium.expected_import is not None
    assert RUN_002_ADAPTER.base_weights_sha256 == EXPECTED_IMPORT["weights_sha256"] == medium.expected_import["weights_sha256"]
    assert adapter_for(medium, "bf16") is RUN_002_ADAPTER
    assert adapter_for(medium, "int8") is RUN_002_ADAPTER and adapter_for(medium, "int4") is RUN_002_ADAPTER  # approximated weights
    assert adapter_for(resolve("small"), "bf16") is None and adapter_for(None, "bf16") is None
    assert [f.name for f in RUN_002_ADAPTER.files] == ["adapter_config.json", "adapter.safetensors"]
    assert RUN_002_ADAPTER.download_bytes == 4553 + 65626272
    commit = RUN_002_ADAPTER.commit
    assert len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)  # a commit, never a moving branch
    url = RUN_002_ADAPTER.file_url("adapter.safetensors")
    assert url == f"https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/{commit}/adapter.safetensors"
    assert RUN_002_ADAPTER.license == medium.license == "Apache-2.0"
    assert Path(__file__).resolve().parents[2].joinpath(RUN_002_ADAPTER.report).is_file()
    assert sum(1 for model in catalog.CATALOG if model.adapter is not None) == 1


# ---------------------------------------------------------------------------------- installing it
def test_install_downloads_verifies_and_keeps_an_installed_copy(tmp_path: Path, server: FileServer) -> None:
    store = Store(tmp_path / "home")
    adapter = _adapter(server)
    with pytest.raises(FetchError, match="approval"):
        install_adapter(store, adapter, approved=False)
    assert server.log == [] and not store.adapter_dir.exists()
    events: list[tuple[str, dict[str, Any]]] = []
    path = install_adapter(store, adapter, approved=True, on_event=lambda k, d: events.append((k, d)))
    assert path == store.adapter_dir
    assert {p.name: p.read_bytes() for p in path.iterdir()} == FILES
    assert not path.with_name("adapter.partial").exists()
    assert ("done", {"path": str(path)}) in events and any(k == "download" for k, _ in events)
    requests = len(server.log)
    assert install_adapter(store, adapter, approved=True) == path and len(server.log) == requests  # nothing fetched
    assert installed_copy(store, adapter) == path


def test_a_tampered_download_is_refused_and_nothing_is_installed(tmp_path: Path, server: FileServer) -> None:
    store = Store(tmp_path / "home")
    adapter = _adapter(server)
    server.files["adapter.safetensors"] = b"x" * len(FILES["adapter.safetensors"])
    with pytest.raises(FetchError, match="does not match"):
        install_adapter(store, adapter, approved=True, sleep=lambda s: None)
    assert not store.adapter_dir.exists() and installed_copy(store, adapter) is None
    server.files["adapter.safetensors"] = FILES["adapter.safetensors"]  # the real file again: it resumes and installs
    assert install_adapter(store, adapter, approved=True, sleep=lambda s: None) == store.adapter_dir


def test_a_different_adapter_is_never_replaced(tmp_path: Path, server: FileServer) -> None:
    store = Store(tmp_path / "home")
    store.adapter_dir.mkdir(parents=True)
    (store.adapter_dir / "adapter_config.json").write_text('{"name": "mine"}')
    (store.adapter_dir / "adapter.safetensors").write_bytes(b"my own weights")
    with pytest.raises(FetchError, match="different adapter"):
        install_adapter(store, _adapter(server), approved=True)
    assert (store.adapter_dir / "adapter.safetensors").read_bytes() == b"my own weights" and server.log == []


def test_adapter_state_for_installed_copies(tmp_path: Path, server: FileServer) -> None:
    store = Store(tmp_path / "home")
    adapter = _adapter(server)
    entry = dataclasses.replace(resolve("medium"), adapter=adapter)
    assert adapter_state(store, _copy(resolve("small"))).status == "none"
    assert adapter_state(store, _copy(entry, precision="int8")).status == "missing"  # usable, on approximated weights
    assert adapter_state(store, _copy(entry, precision="int4", sha="0" * 64)).status == "missing"  # differs by design
    assert adapter_state(store, _copy(entry, sha="0" * 64)).status == "other-weights"
    state = adapter_state(store, _copy(entry))
    assert state.status == "missing" and state.path == store.adapter_dir and state.adapter is adapter
    install_adapter(store, adapter, approved=True)
    assert adapter_state(store, _copy(entry)).status == "installed"
    (store.adapter_dir / "adapter.safetensors").write_bytes(b"changed")
    assert adapter_state(store, _copy(entry)).status == "other"


# ---------------------------------------------------------------------------------- asble pull
@pytest.fixture()
def medium_with_local_adapter(tiny_store: Any, server: FileServer, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The tiny `medium` in tiny_store, with a catalog entry whose adapter matches its weights."""
    copy = tiny_store.get("medium")
    adapter = _adapter(server, base_sha=copy.weights_sha256)
    entry = dataclasses.replace(resolve("medium"), adapter=adapter)
    for key in (entry.name, *entry.aliases):
        monkeypatch.setitem(catalog._INDEX, key, entry)
    return entry


def test_pull_of_an_installed_model_adds_its_missing_adapter(tiny_store: Any, medium_with_local_adapter: Any,
                                                             server: FileServer) -> None:
    out = io.StringIO()
    screen = PlainScreen(out=out, err=out, interactive=False)
    entry = medium_with_local_adapter
    assert offer_pull(screen, tiny_store, entry) is not None  # no --yes and no terminal: it only says how
    assert "is not installed" in out.getvalue() and "--yes" in out.getvalue() and server.log == []
    assert offer_pull(screen, tiny_store, entry, with_adapter=False) is not None and server.log == []
    assert offer_pull(screen, tiny_store, entry, assume_yes=True) is not None
    assert "Installed Test adapter" in out.getvalue() and installed_copy(tiny_store, entry.adapter) is not None
    requests = len(server.log)
    assert offer_pull(screen, tiny_store, entry, assume_yes=True) is not None and len(server.log) == requests
    assert "is installed too" in out.getvalue()


def test_cli_pull_no_adapter_and_info(tiny_store: Any, medium_with_local_adapter: Any, server: FileServer,
                                      capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    home = str(tiny_store.home)
    assert main(["--home", home, "pull", "medium", "--plain", "--yes", "--no-adapter"]) == 0
    assert server.log == [] and "Test adapter" not in capsys.readouterr().out
    assert main(["--home", home, "info", "medium", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "Test adapter" in out and "not installed" in out and "asble pull medium" in out
    assert main(["--home", home, "pull", "medium", "--plain", "--yes"]) == 0
    assert installed_copy(tiny_store, medium_with_local_adapter.adapter) is not None
    assert main(["--home", home, "info", "medium", "--plain"]) == 0
    assert "installed (" in capsys.readouterr().out


def test_the_chat_applies_it_and_no_adapter_turns_it_off(tiny_store: Any, medium_with_local_adapter: Any,
                                                         capsys: pytest.CaptureFixture[str],
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app.chat import ChatOptions, pick_adapter

    copy = tiny_store.get("medium")
    assert pick_adapter(tiny_store, copy, ChatOptions()) is None  # nothing installed yet
    install_adapter(tiny_store, medium_with_local_adapter.adapter, approved=True)
    config = json.loads((tiny_store.adapter_dir / "adapter_config.json").read_text())
    assert config["base"] == {}  # the test adapter names no weights, so the chat does not apply it
    assert pick_adapter(tiny_store, copy, ChatOptions()) is None
    (tiny_store.adapter_dir / "adapter_config.json").write_text(json.dumps({"base": {"weights_sha256": copy.weights_sha256}}))
    assert pick_adapter(tiny_store, copy, ChatOptions()) == tiny_store.adapter_dir
    assert pick_adapter(tiny_store, copy, ChatOptions(no_adapter=True)) is None


def test_every_catalog_adapter_passed_its_release_gate() -> None:
    """Publishing an adapter is blocked by its release gate: a catalog adapter names its gate, and
    the gate's saved verdict passed, from the gate file as it is now.  The Run 2 adapter was
    published before gates existed (its plan wrote no decision rule) and is the one without."""
    root = Path(__file__).resolve().parents[2]
    adapters = [model.adapter for model in catalog.CATALOG if model.adapter is not None]
    assert adapters
    for adapter in adapters:
        if not adapter.gate:
            assert adapter.name == RUN_002_ADAPTER.name, f"{adapter.name} names no release gate"
            continue
        assert release_problems(adapter.gate, root) == [], adapter.name
