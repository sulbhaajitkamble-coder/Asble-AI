"""The model catalog's integrity, the model store, memory planning, and `asble pull` end to end
(served by a loopback file server: tiny random models, never real weights)."""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from hf_testkit import hf_config, write_hf_dir
from http_testkit import FileServer
from qwen_testkit import natural_vocab_size

from foundation_model.app import catalog
from foundation_model.app.catalog import CATALOG, PRECISIONS, CatalogError, CatalogModel, find, resolve
from foundation_model.app.pull import plan_pull, pull
from foundation_model.app.store import Store, describe_checkpoint
from foundation_model.app.system import Machine, choose_precision, fit, memory_needed
from foundation_model.conversation.chatml import THINKING_MODES, ChatMLTemplate
from foundation_model.interop import base_model
from foundation_model.interop.base_model import FetchError, PinnedFile
from foundation_model.interop.hf_import import TOKENIZER_PROFILES, check_headers, import_hf_model
from foundation_model.interop.qwen2 import ImportSource
from foundation_model.interop.safetensors_format import read_header

GIB = 1024**3


# ---------------------------------------------------------------------------------- catalog
def test_names_and_aliases_are_unique_and_lower_case() -> None:
    keys = [k for m in CATALOG for k in (m.name, *m.aliases)]
    assert len(keys) == len(set(keys)) and all(k == k.lower() and re.fullmatch(r"[a-z0-9.\-]+", k) for k in keys)
    for alias in ("small", "medium", "big", "huge", "coder", "think", "r1", "smol", "tiny"):
        assert find(alias) is not None and find(alias.upper()) is find(alias)


@pytest.mark.parametrize("model", CATALOG, ids=lambda m: m.name)
def test_every_entry_is_pinned_and_consistent(model: CatalogModel) -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", model.revision)
    names = [f.name for f in model.files]
    assert len(names) == len(set(names)) and {"config.json", "tokenizer.json"} <= set(names)
    assert "model.safetensors" in names or "model.safetensors.index.json" in names
    for pinned in model.files:
        assert re.fullmatch(r"[0-9a-f]{64}", pinned.sha256) and pinned.size > 0
    assert model.profile in TOKENIZER_PROFILES and model.thinking in THINKING_MODES and model.kind in catalog.KINDS
    assert model.architecture in ("qwen2", "qwen3", "llama")
    assert model.weights_bytes["int4"] < model.weights_bytes["int8"] < model.weights_bytes["bf16"]
    stored = sum(f.size for f in model.files if f.name.endswith(".safetensors"))
    # converted bf16 is the published size, less a stored copy of a tied output layer (Qwen3 0.6B / 1.7B)
    assert 0.75 * stored < model.weights_bytes["bf16"] < 1.01 * stored
    assert model.license in ("Apache-2.0", "MIT") and model.license_url.startswith("https://")
    assert model.file_url("config.json") == f"https://huggingface.co/{model.repo}/resolve/{model.revision}/config.json"
    assert model.sampling.get("temperature", 0) > 0  # every publisher here advises sampling, not greedy decoding
    if model.profile == "deepseek-r1":
        assert model.thinking == "always" and not model.system_prompt


def test_medium_is_exactly_the_model_the_installers_set_up() -> None:
    medium = resolve("medium")
    assert medium.repo == base_model.REPO_ID and medium.revision == base_model.REVISION
    assert {(f.name, f.size, f.sha256) for f in medium.files} == {(f.name, f.size, f.sha256) for f in base_model.PINNED_FILES}
    assert medium.expected_import == base_model.EXPECTED_IMPORT
    assert medium.checkpoint_name == base_model.MODEL_NAME and medium.max_seq_len is None


def test_unknown_names_get_suggestions() -> None:
    with pytest.raises(CatalogError, match=r"Did you mean.*coder"):
        resolve("codr")
    with pytest.raises(CatalogError, match="asble models"):
        resolve("gpt-9")


# ---------------------------------------------------------------------------------- memory
def _host(gib: float) -> Machine:
    return Machine(system="test", cpu="test CPU", cores=4, memory_total=int(gib * GIB), memory_available=int(gib * GIB))


def test_memory_estimates_and_precision_choice() -> None:
    big = resolve("big")
    assert memory_needed(big, "bf16", 1000) == big.weights_bytes["bf16"] + 1000 * big.kv_bytes_per_token + 700 * 1024**2
    assert choose_precision(big, _host(64)) == "bf16"
    assert choose_precision(big, _host(7)) == "int8"
    assert choose_precision(big, _host(6)) == "int4"  # 8k tokens of context cost 1.2 GB on this model
    assert choose_precision(resolve("huge"), _host(2)) is None
    assert fit(resolve("tiny"), "bf16", _host(8)) == "yes" and fit(resolve("huge"), "bf16", _host(8)) == "no"


# ---------------------------------------------------------------------------------- store
SOURCE_REPO = "example/tiny-qwen3"


def _tiny_import(directory: Path, tokenizer_json: bytes, *, repo: str = SOURCE_REPO, revision: str = "f" * 40,
                 chat: dict | None = None) -> None:
    vocab = natural_vocab_size(tokenizer_json) + 3
    src = write_hf_dir(directory.parent / (directory.name + "-hf"), "qwen3", tokenizer_json, vocab)
    source = ImportSource(repo_id=repo, revision=revision, license="Apache-2.0", trained_by="nobody (test weights)")
    import_hf_model(src, directory, name=directory.name, source=source, chat=chat)


def test_store_finds_models_settings_and_the_legacy_install(tmp_path: Path, tokenizer_json: bytes) -> None:
    store = Store(tmp_path / "home")
    assert store.installed() == [] and store.default_model() is None
    medium = resolve("medium")
    _tiny_import(store.legacy_model_dir, tokenizer_json, repo=medium.repo, revision=medium.revision)
    _tiny_import(store.models_dir / "mine", tokenizer_json, chat={"catalog_name": "qwen3-1.7b", "thinking": "hybrid"})
    installed = {m.name: m for m in store.installed()}
    assert set(installed) == {"qwen2.5-1.5b", "qwen3-1.7b"}
    assert installed["qwen2.5-1.5b"].legacy and installed["qwen2.5-1.5b"].catalog is medium
    assert installed["qwen2.5-1.5b"].chat_settings["catalog_name"] == "qwen2.5-1.5b"  # from the catalog entry
    assert installed["qwen3-1.7b"].chat_settings["thinking"] == "hybrid"  # from the checkpoint
    assert store.get("think") is installed["qwen3-1.7b"] or store.get("think").path == installed["qwen3-1.7b"].path
    assert store.default_model() == "qwen2.5-1.5b"
    store.set_default("think")
    assert store.load_settings() == {"default_model": "think"} and store.default_model() == "think"
    store.remove(store.get("qwen3-1.7b"))
    assert [m.name for m in store.installed()] == ["qwen2.5-1.5b"]
    history = store.ensure_private_history()
    assert history.stat().st_mode & 0o077 == 0


def test_default_home_prefers_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app.store import default_home

    monkeypatch.setenv("ASBLE_HOME", str(tmp_path / "x"))
    assert default_home() == tmp_path / "x"


# ---------------------------------------------------------------------------------- pull
@pytest.fixture()
def server() -> Iterator[FileServer]:
    srv = FileServer()
    yield srv
    srv.close()


def _fake_entry(hf_dir: Path, *, name: str = "tiny-think", thinking: str = "hybrid") -> CatalogModel:
    files = []
    for path in sorted(p for p in hf_dir.iterdir() if p.is_file()):
        data = path.read_bytes()
        files.append(PinnedFile(path.name, len(data), hashlib.sha256(data).hexdigest()))
    config = __import__("json").loads((hf_dir / "config.json").read_text())
    header = read_header(hf_dir / "model.safetensors")
    available = {n: (t.dtype, tuple(t.shape)) for n, t in header.tensors.items()}
    sizes = {}
    for precision in PRECISIONS:
        from foundation_model.app.pull import quant_spec

        sizes[precision] = check_headers(config, available, quantization=quant_spec(precision))["weights_bytes"]
    return CatalogModel(name=name, aliases=(), repo="example/tiny-think", revision="a" * 40, publisher="Nobody",
                        trained_by="nobody (random test weights)", license="Apache-2.0",
                        license_url="https://www.apache.org/licenses/LICENSE-2.0", architecture="qwen3", profile="qwen3",
                        thinking=thinking, kind="reasoning", summary="test", parameters=1, context=4096,
                        kv_bytes_per_token=1024, weights_bytes=sizes, sampling={"temperature": 0.6, "top_p": 0.95},
                        files=tuple(files))


def _serve(server: FileServer, hf_dir: Path) -> None:
    for path in hf_dir.iterdir():
        if path.is_file():
            server.files[path.name] = path.read_bytes()


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_pull_downloads_verifies_converts_and_cleans_up(tmp_path: Path, tokenizer_json: bytes, server: FileServer,
                                                        precision: str) -> None:
    from foundation_model.runtime.inference import InferenceRuntime

    vocab = natural_vocab_size(tokenizer_json) + 3
    hf_dir = write_hf_dir(tmp_path / "published", "qwen3", tokenizer_json, vocab,
                          config_overrides={"hidden_size": hf_config("qwen3", vocab)["hidden_size"]})
    entry = _fake_entry(hf_dir)
    _serve(server, hf_dir)
    store = Store(tmp_path / "home")
    plan = plan_pull(store, entry, precision, host=_host(16))
    assert plan.download_bytes == entry.download_bytes and plan.disk_ok and not plan.problems()
    events: list[tuple[str, dict]] = []
    with pytest.raises(FetchError, match="approval"):
        pull(plan, approved=False)
    installed = pull(plan, approved=True, url_for=lambda m, f: server.url(f), on_event=lambda k, d: events.append((k, d)))
    assert installed.path == store.model_dir(entry) and installed.precision == precision
    assert not store.download_dir(entry).exists()  # raw files removed
    kinds = {k for k, _ in events}
    assert {"download", "convert", "done"} <= kinds
    final = [d for k, d in events if k == "convert"][-1]
    assert final["done"] == final["total"] > 0
    runtime = InferenceRuntime.from_checkpoint(installed.path)
    assert isinstance(runtime.template, ChatMLTemplate) and runtime.template.thinking == "hybrid"
    assert runtime.chat_settings["catalog_name"] == entry.name and runtime.chat_settings["sampling"]["top_p"] == 0.95
    assert (runtime.quantization or {}).get("method") == (None if precision == "bf16" else precision)
    again = plan_pull(store, entry, precision, host=_host(16))
    assert again.already_installed is not None and "already installed" in again.problems()[0]


def test_conversion_progress_is_shown_as_a_share_of_the_bytes() -> None:
    import io

    from foundation_model.app.screen import PlainScreen

    out = io.StringIO()
    screen = PlainScreen(out=out, err=io.StringIO(), stdin=io.StringIO(), interactive=False)
    with screen.pull_progress(269_060_552) as on_event:  # the importer reports bytes written, not tensors
        for done in (0, 134_515_008, 269_030_016):
            on_event("convert", {"done": done, "total": 269_030_016, "tensor": "model.norm.weight"})
    assert out.getvalue().splitlines() == ["converting: 0% (0 B of 269.0 MB)", "converting: 50% (134.5 MB of 269.0 MB)",
                                          "converting: 100% (269.0 MB of 269.0 MB)"]


def test_pull_refuses_a_tampered_file_and_keeps_nothing_half_done(tmp_path: Path, tokenizer_json: bytes,
                                                                    server: FileServer) -> None:
    vocab = natural_vocab_size(tokenizer_json) + 3
    hf_dir = write_hf_dir(tmp_path / "published", "qwen3", tokenizer_json, vocab)
    entry = _fake_entry(hf_dir)
    _serve(server, hf_dir)
    server.files["config.json"] = server.files["config.json"].replace(b"silu", b"gelu")  # same size, other bytes
    store = Store(tmp_path / "home")
    plan = plan_pull(store, entry, "bf16", host=_host(16))
    with pytest.raises(FetchError, match="SHA-256"):
        pull(plan, approved=True, url_for=lambda m, f: server.url(f), sleep=lambda s: None)
    assert not store.model_dir(entry).exists() and store.installed() == []


def test_plan_reports_missing_disk_space(tmp_path: Path, tokenizer_json: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = natural_vocab_size(tokenizer_json) + 3
    entry = _fake_entry(write_hf_dir(tmp_path / "published", "qwen3", tokenizer_json, vocab))
    huge = dataclasses.replace(entry, weights_bytes={p: 10**15 for p in PRECISIONS})
    plan = plan_pull(Store(tmp_path / "home"), huge, "bf16", host=_host(16))
    assert not plan.disk_ok and "not enough disk space" in plan.problems()[0]
    with pytest.raises(FetchError, match="disk space"):
        pull(plan, approved=True)


def test_describe_checkpoint_rejects_non_models(tmp_path: Path) -> None:
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "metadata.json").write_text("{not json")
    assert describe_checkpoint(tmp_path / "junk") is None


def test_the_installers_launcher_names_the_shared_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import foundation_model.app.store as store_module

    monkeypatch.undo()  # the real installer_home, not the test stand-in
    monkeypatch.setenv("ASBLE_SHARED_HOME", str(tmp_path / "srv-asble"))
    assert store_module.installer_home() == tmp_path / "srv-asble"
    monkeypatch.delenv("ASBLE_SHARED_HOME")
    assert store_module.installer_home() in (Path("/opt/asble"), Path(__import__("os").environ.get("LOCALAPPDATA", "/")) / "Asble")
