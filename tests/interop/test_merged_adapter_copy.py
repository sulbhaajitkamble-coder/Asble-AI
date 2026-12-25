"""A trained LoRA adapter merged into a copy of the weights it was trained on: the copy answers like
the adapted model without the adapter, the base and the adapter are only read, the copy names the
publisher and this project's adapter (never "trained by this project"), it can be stored as int8,
and every way of getting it wrong is refused without leaving files behind."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import pytest
import torch
from hf_testkit import hf_tensors, write_hf_dir
from qwen_testkit import natural_vocab_size

from foundation_model.adapters import merge as merge_module
from foundation_model.adapters.config import LoRAConfig
from foundation_model.adapters.lora import attach_lora, base_identity, save_adapter
from foundation_model.adapters.merge import MERGED_PROVENANCE, NOTICE_FILE, merge_adapter
from foundation_model.architecture.quantization import QuantizedLinear, QuantSpec
from foundation_model.chat_cli import describe_origin
from foundation_model.cli import main as fm
from foundation_model.core.config import sha256_file
from foundation_model.core.errors import CheckpointError
from foundation_model.interop.hf_import import import_hf_model
from foundation_model.interop.qwen2 import ImportSource
from foundation_model.runtime.inference import InferenceRuntime
from foundation_model.runtime.model_loader import load_checkpoint, read_checkpoint_metadata

SOURCE = ImportSource(repo_id="example/tiny", revision="0123456789abcdef", license="Apache-2.0",
                      trained_by="nobody (random test weights)")
IDS = [5, 17, 99, 3, 250, 41, 7]
TARGETS = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]


def _hf(root: Path, tokenizer_json: bytes, seed: int = 0) -> Path:
    vocab = natural_vocab_size(tokenizer_json) + 3
    return write_hf_dir(root / f"hf-{seed}", "qwen3", tokenizer_json, vocab, tied=False,
                        tensors=hf_tensors("qwen3", vocab, tied=False, seed=seed))


def _import(src: Path, out: Path, quantization: QuantSpec | None = None, dtype: str = "bfloat16") -> Path:
    import_hf_model(src, out, name="tiny", source=SOURCE, quantization=quantization, dtype=dtype)
    return out


def _adapter(directory: Path, base: Path, *, trained: bool = True) -> Path:
    """A saved adapter with non-zero factors, trained (as far as its record says) on ``base``."""
    loaded = load_checkpoint(base)
    adapters = attach_lora(loaded.model, LoRAConfig(rank=4, alpha=8, dropout=0.0, target_modules=TARGETS), seed=3)
    if trained:
        generator = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for _name, adapter in adapters.items():
                adapter.lora_B.copy_(torch.randn(adapter.lora_B.shape, generator=generator) * 0.5)
    return save_adapter(directory, adapters, base=base_identity(loaded.metadata, base), name="unit", trained=trained,
                        training={"run_id": "unit", "step": 12} if trained else None)


def _logits(runtime: InferenceRuntime) -> torch.Tensor:
    with torch.inference_mode():
        return runtime.backend.model(torch.tensor([IDS])).logits[0].double()  # type: ignore[union-attr]


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def _files(directory: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(directory.iterdir()) if p.is_file()}


def _hooks(runtime: InferenceRuntime) -> int:
    """Forward hooks on the model: an applied adapter adds one per adapted layer, a merged copy none."""
    return sum(len(m._forward_hooks) for m in runtime.backend.model.modules())  # type: ignore[union-attr]


@pytest.fixture()
def made(tmp_path: Path, tokenizer_json: bytes) -> dict[str, Any]:
    full = _import(_hf(tmp_path, tokenizer_json), tmp_path / "bf16")
    adapter = _adapter(tmp_path / "adapter", full)
    adapted = _logits(InferenceRuntime.from_checkpoint(full, adapter=adapter))
    plain = _logits(InferenceRuntime.from_checkpoint(full))
    return {"root": tmp_path, "full": full, "adapter": adapter, "adapted": adapted, "plain": plain}


def test_a_merged_copy_answers_like_the_adapted_model_and_names_both_makers(made: dict[str, Any]) -> None:
    full, adapter, out = made["full"], made["adapter"], made["root"] / "merged"
    before_base, before_adapter = _files(full), _files(adapter)
    assert _rel(made["adapted"], made["plain"]) > 0.1  # the adapter changes the answers clearly

    meta = merge_adapter(full, adapter, out)
    assert _files(full) == before_base and _files(adapter) == before_adapter  # both only read
    runtime = InferenceRuntime.from_checkpoint(out)
    assert runtime.adapter is None and _hooks(runtime) == 0
    assert _hooks(InferenceRuntime.from_checkpoint(full, adapter=adapter)) > 0
    # the same answers, up to rounding W + update to bf16 (this test adapter changes the logits by over
    # 100%, far more than a trained one, so the rounding shows more than it would on real weights)
    assert _rel(_logits(runtime), made["adapted"]) < 0.03

    _config, base_meta = read_checkpoint_metadata(full)
    training = meta.training
    assert meta.status == base_meta.status and training["provenance"] == MERGED_PROVENANCE
    assert training["source_repo"] == "example/tiny" and training["trained_by"] == "nobody (random test weights)"
    assert training["base"]["weights_sha256"] == base_meta.weights_sha256
    assert training["adapter"]["name"] == "unit" and training["adapter"]["training"]["run_id"] == "unit"
    assert meta.weights_sha256 != base_meta.weights_sha256 and sha256_file(out / meta.weights_file) == meta.weights_sha256

    lines = describe_origin(meta)
    assert lines[0].startswith("Weights: example/tiny (revision 0123456789ab), trained by nobody (random test weights)")
    assert "Fine-tuned by this project: LoRA adapter unit (run unit, 12 steps) merged into the weights." in lines
    assert "trained by this project" not in " ".join(lines)
    assert "LoRA adapter unit" in (out / NOTICE_FILE).read_text(encoding="utf-8")

    with pytest.raises(CheckpointError, match="was made for base weights"):  # the update cannot be added twice
        InferenceRuntime.from_checkpoint(out, adapter=adapter)


def test_in_float32_the_merged_copy_gives_the_adapted_answers_exactly(tmp_path: Path, tokenizer_json: bytes) -> None:
    full = _import(_hf(tmp_path, tokenizer_json), tmp_path / "f32", dtype="float32")
    adapter = _adapter(tmp_path / "adapter", full)
    want = _logits(InferenceRuntime.from_checkpoint(full, adapter=adapter))
    merge_adapter(full, adapter, tmp_path / "merged")
    got = _logits(InferenceRuntime.from_checkpoint(tmp_path / "merged"))
    assert _rel(got, want) < 1e-5 and float((got - want).abs().max()) < 1e-4
    with pytest.raises(CheckpointError, match="bfloat16"):  # int8 and int4 copies start from bf16 weights
        merge_adapter(full, adapter, tmp_path / "int8", quantization=QuantSpec("int8"))
    assert not (tmp_path / "int8").exists()


def test_a_merged_copy_can_be_stored_as_int8(made: dict[str, Any]) -> None:
    out = made["root"] / "merged-int8"
    meta = merge_adapter(made["full"], made["adapter"], out, quantization=QuantSpec("int8"))
    assert meta.extras["quantization"]["method"] == "int8"
    runtime = InferenceRuntime.from_checkpoint(out)
    assert sum(isinstance(m, QuantizedLinear) for m in runtime.backend.model.modules()) > 0  # type: ignore[union-attr]
    assert _rel(_logits(runtime), made["adapted"]) < 0.03  # as close as an int8 copy is to its base
    assert "stored as int8" in (out / NOTICE_FILE).read_text(encoding="utf-8")
    assert any("int8" in change for change in meta.training["changes"])


def test_merging_refuses_what_it_should_and_leaves_nothing_behind(made: dict[str, Any], tokenizer_json: bytes,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    root, full, adapter = made["root"], made["full"], made["adapter"]
    taken = root / "taken"
    taken.mkdir()
    (taken / "keep.txt").write_text("mine")
    with pytest.raises(CheckpointError, match="not empty"):
        merge_adapter(full, adapter, taken)
    assert [p.name for p in taken.iterdir()] == ["keep.txt"]
    for inside in (full / "merged", full, adapter, root):
        with pytest.raises(CheckpointError, match="new directory"):
            merge_adapter(full, adapter, inside)
    with pytest.raises(CheckpointError, match="not trained"):
        merge_adapter(full, _adapter(root / "untrained", full, trained=False), root / "out1")
    other = _import(_hf(root, tokenizer_json, seed=1), root / "other")
    assert read_checkpoint_metadata(other)[1].weights_sha256 != read_checkpoint_metadata(full)[1].weights_sha256
    with pytest.raises(CheckpointError, match="was trained on base weights"):
        merge_adapter(other, adapter, root / "out2")
    int8 = _import(_hf(root, tokenizer_json), root / "int8", QuantSpec("int8"))
    with pytest.raises(CheckpointError, match="quantized"):
        merge_adapter(int8, adapter, root / "out3")
    assert not any((root / name).exists() for name in ("out1", "out2", "out3"))

    def broken(*_args: object, **_kwargs: object) -> None:
        (root / "out4" / "model.safetensors").write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(merge_module, "write_checkpoint", broken)
    (root / "out4").mkdir()
    with pytest.raises(OSError, match="disk full"):
        merge_adapter(full, adapter, root / "out4")
    assert list((root / "out4").iterdir()) == []  # it was empty, and it is again
    with pytest.raises(OSError, match="disk full"):
        merge_adapter(full, adapter, root / "out5")
    assert not (root / "out5").exists() or list((root / "out5").iterdir()) == []


def test_the_command_writes_a_merged_copy(made: dict[str, Any]) -> None:
    out = made["root"] / "cli-merged"
    stdout = io.StringIO()
    with redirect_stdout(stdout):
        assert fm(["checkpoint", "merge-adapter", str(made["full"]), str(made["adapter"]), str(out),
                   "--precision", "int8"]) == 0
    report = json.loads(stdout.getvalue())
    assert report["path"] == str(out) and report["precision"] == "int8" and report["weights_file_sha256_checked"] is True
    assert read_checkpoint_metadata(out)[1].training["provenance"] == MERGED_PROVENANCE
