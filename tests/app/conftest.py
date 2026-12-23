"""The app tests reuse the interop test kits (tiny models, tokenizers, a loopback file server)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "interop"))

from qwen_testkit import build_tokenizer_json


@pytest.fixture(scope="session")
def tokenizer_json() -> bytes:
    """A Qwen3-like vocabulary: ChatML, tool-call and <think> tokens."""
    return build_tokenizer_json(("<think>", "</think>"))


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Never touch a real ASBLE_HOME (or /opt/asble) from a test."""
    home = tmp_path / "asble-home"
    monkeypatch.setenv("ASBLE_HOME", str(home))
    monkeypatch.setattr("foundation_model.app.store.installer_home", lambda: tmp_path / "no-installer-home")
    monkeypatch.delenv("ASBLE_MODEL", raising=False)
    monkeypatch.delenv("ASBLE_ADAPTER", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    return home


# ---------------------------------------------------------------------------------- tiny installed models
@pytest.fixture(scope="session")
def tiny_checkpoints(tmp_path_factory: pytest.TempPathFactory, tokenizer_json: bytes) -> dict[str, Path]:
    """Tiny random-weight imports of two catalog models (a hybrid thinker and a plain chat model).

    The weights are random: these test the interface, never the quality of an answer."""
    from hf_testkit import write_hf_dir
    from qwen_testkit import natural_vocab_size

    from foundation_model.app.catalog import resolve
    from foundation_model.interop.hf_import import import_hf_model
    from foundation_model.interop.qwen2 import ImportSource

    root = tmp_path_factory.mktemp("tiny-models")
    vocab = natural_vocab_size(tokenizer_json) + 3
    built = {}
    for alias in ("think", "medium"):
        entry = resolve(alias)
        architecture = "qwen3" if entry.architecture == "qwen3" else "qwen2"
        source_dir = write_hf_dir(root / f"hf-{entry.name}", architecture, tokenizer_json, vocab)
        source = ImportSource(repo_id=entry.repo, revision=entry.revision, license=entry.license,
                              trained_by=entry.trained_by)
        out = root / entry.name
        import_hf_model(source_dir, out, name=entry.name, source=source, chat=entry.chat_settings())
        built[entry.name] = out
    return built


@pytest.fixture()
def tiny_store(tmp_path: Path, tiny_checkpoints: dict[str, Path]) -> Any:
    """A Store with the tiny models installed (fresh copies for each test)."""
    import shutil

    from foundation_model.app.store import Store

    store = Store(tmp_path / "store")
    for name, path in tiny_checkpoints.items():
        shutil.copytree(path, store.models_dir / name)
    return store
