"""LoRA adapters on int8 and int4 copies of the model they were trained on: the adapter attaches
to quantized layers, the engine accepts a copy imported from the same source in another precision
(and no other checkpoint), the answer stays close to the adapted full-precision model, and an
adapter cannot be merged into quantized weights."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hf_testkit import hf_tensors, write_hf_dir
from qwen_testkit import natural_vocab_size

from foundation_model.adapters.config import LoRAConfig
from foundation_model.adapters.lora import apply_adapter, attach_lora, base_identity, base_match, save_adapter
from foundation_model.app.adapter import adapter_match
from foundation_model.app.chat import ChatOptions, pick_adapter
from foundation_model.app.store import InstalledModel, Store
from foundation_model.architecture.quantization import QuantizedLinear, QuantSpec
from foundation_model.core.errors import CheckpointError, ConfigError
from foundation_model.interop.hf_import import import_hf_model
from foundation_model.interop.qwen2 import ImportSource
from foundation_model.runtime.inference import InferenceRuntime
from foundation_model.runtime.model_loader import load_checkpoint, read_checkpoint_metadata

SOURCE = ImportSource(repo_id="example/tiny", revision="0123456789abcdef", license="Apache-2.0",
                      trained_by="nobody (random test weights)")
IDS = [5, 17, 99, 3, 250, 41, 7]
TARGETS = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]


def _hf(tmp_path: Path, tokenizer_json: bytes) -> Path:
    vocab = natural_vocab_size(tokenizer_json) + 3
    return write_hf_dir(tmp_path / "hf", "qwen3", tokenizer_json, vocab, tied=False,
                        tensors=hf_tensors("qwen3", vocab, tied=False))


def _import(src: Path, out: Path, quantization: QuantSpec | None = None, source: ImportSource = SOURCE) -> Path:
    import_hf_model(src, out, name="tiny", source=source, quantization=quantization)
    return out


def _adapter(directory: Path, base: Path) -> Path:
    """A saved adapter with non-zero factors, trained (as far as its record says) on ``base``."""
    loaded = load_checkpoint(base)
    adapters = attach_lora(loaded.model, LoRAConfig(rank=4, alpha=8, dropout=0.0, target_modules=TARGETS), seed=3)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for _name, adapter in adapters.items():
            adapter.lora_B.copy_(torch.randn(adapter.lora_B.shape, generator=generator) * 0.5)
    return save_adapter(directory / "adapter", adapters, base=base_identity(loaded.metadata, base), name="unit",
                        trained=True, training={"run_id": "unit", "step": 1})


def _logits(runtime: InferenceRuntime) -> torch.Tensor:
    with torch.inference_mode():
        return runtime.backend.model(torch.tensor([IDS])).logits[0].double()  # type: ignore[union-attr]


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("spec, bound", [(QuantSpec("int8"), 0.03), (QuantSpec("int4", 32), 0.25)], ids=["int8", "int4"])
def test_an_adapter_runs_on_a_quantized_copy_of_its_base(tmp_path: Path, tokenizer_json: bytes, spec: QuantSpec,
                                                         bound: float) -> None:
    src = _hf(tmp_path, tokenizer_json)
    full, copy = _import(src, tmp_path / "bf16"), _import(src, tmp_path / spec.method, spec)
    adapter = _adapter(tmp_path, full)
    exact = InferenceRuntime.from_checkpoint(full, adapter=adapter)
    assert exact.adapter is not None and exact.adapter["base_match"] == "exact"
    want, unadapted = _logits(exact), _logits(InferenceRuntime.from_checkpoint(full))
    assert _rel(want, unadapted) > 2 * bound  # the adapter changes the answers clearly

    runtime = InferenceRuntime.from_checkpoint(copy, adapter=adapter)
    assert runtime.adapter is not None and runtime.adapter["base_match"] == "same source"
    assert sum(isinstance(m, QuantizedLinear) for m in runtime.backend.model.modules()) > 0  # type: ignore[union-attr]
    assert _rel(_logits(runtime), want) < bound  # close to the adapted bf16 model, as the copy is to its base
    with pytest.raises(CheckpointError, match="cannot be merged"):
        InferenceRuntime.from_checkpoint(copy, adapter=adapter, merge_adapter=True)
    loaded = load_checkpoint(copy)
    with pytest.raises(ConfigError, match="cannot be merged into quantized layers"):
        apply_adapter(loaded.model, loaded.metadata, adapter, merge=True)


def test_only_a_copy_of_the_same_source_takes_the_adapter(tmp_path: Path, tokenizer_json: bytes) -> None:
    src = _hf(tmp_path, tokenizer_json)
    adapter = _adapter(tmp_path, _import(src, tmp_path / "bf16"))
    other = ImportSource(repo_id="example/tiny", revision="fedcba9876543210", license="Apache-2.0",
                         trained_by="nobody (random test weights)")
    elsewhere = _import(src, tmp_path / "other-int8", QuantSpec("int8"), source=other)
    with pytest.raises(CheckpointError, match=r"was made for base weights .* \(imported from example/tiny\)"):
        InferenceRuntime.from_checkpoint(elsewhere, adapter=adapter)


def test_base_match_rules() -> None:
    base = {"weights_sha256": "a" * 64, "model_config_sha256": "c", "tokenizer_fingerprint": "t",
            "source_repo": "x/y", "source_revision": "r1"}
    copy = {"weights_sha256": "b" * 64, "model_config_sha256": "c", "tokenizer_fingerprint": "t",
            "training": {"provenance": "imported", "source_repo": "x/y", "source_revision": "r1"}}
    assert base_match(base, {**copy, "weights_sha256": "a" * 64}) == "exact"
    assert base_match(base, copy) == "same source"
    assert base_match({**base, "provenance": "imported"}, copy) == "same source"
    for change in ({"model_config_sha256": "d"}, {"tokenizer_fingerprint": "u"}, {"model_config_sha256": None}):
        assert base_match(base, {**copy, **change}) is None
    for training in ({"provenance": "trained", "source_repo": "x/y", "source_revision": "r1"},  # fine-tuned from it
                     {"provenance": "imported", "source_repo": "x/y", "source_revision": "r2"},
                     {"provenance": "imported", "source_repo": "x/z", "source_revision": "r1"}, {}):
        assert base_match(base, {**copy, "training": training}) is None
    assert base_match({k: v for k, v in base.items() if not k.startswith("source")}, copy) is None
    assert base_match({**base, "provenance": "trained"}, copy) is None  # trained on a fine-tune: exact weights only


def test_the_chat_picks_the_adapter_for_an_int8_copy(tmp_path: Path, tokenizer_json: bytes) -> None:
    src = _hf(tmp_path, tokenizer_json)
    full, copy = _import(src, tmp_path / "bf16"), _import(src, tmp_path / "int8", QuantSpec("int8"))
    store = Store(tmp_path / "home")
    assert _adapter(store.home, full) == store.adapter_dir
    installed = InstalledModel(name="tiny", path=copy, catalog=None, precision="int8", weights_bytes=1,
                               weights_sha256=read_checkpoint_metadata(copy)[1].weights_sha256)
    assert adapter_match(store.adapter_dir, installed) == "same source"
    assert pick_adapter(store, installed, ChatOptions()) == store.adapter_dir
    assert pick_adapter(store, installed, ChatOptions(no_adapter=True)) is None
    stranger = InstalledModel(name="x", path=tmp_path / "nowhere", catalog=None, precision="bf16", weights_bytes=1,
                              weights_sha256="0" * 64)
    assert adapter_match(store.adapter_dir, stranger) is None and pick_adapter(store, stranger, ChatOptions()) is None
