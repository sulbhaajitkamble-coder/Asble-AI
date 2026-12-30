"""The streaming importer: Qwen2 / Qwen3 / Llama layouts against an independent reference,
byte-identity with the original Qwen2 importer, shards, quantized output and header checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from hf_testkit import HEAD_DIM, hf_config, hf_tensors, reference_logits, write_hf_dir
from qwen_testkit import natural_vocab_size

from foundation_model.architecture.quantization import QuantizedLinear, QuantSpec
from foundation_model.core.config import sha256_file
from foundation_model.core.errors import CheckpointError
from foundation_model.interop.hf_import import (
    check_headers,
    hf_model_config,
    import_hf_model,
    write_safetensors_stream,
)
from foundation_model.interop.qwen2 import ImportSource, import_qwen2
from foundation_model.interop.safetensors_format import read_header, save_file
from foundation_model.runtime.model_loader import load_checkpoint, read_checkpoint_metadata

SOURCE = ImportSource(repo_id="example/tiny", revision="0123456789abcdef", license="Apache-2.0",
                      trained_by="nobody (random test weights)")
IDS = [5, 17, 99, 3, 250, 41, 7]


def _vocab(tokenizer_json: bytes) -> int:
    return natural_vocab_size(tokenizer_json) + 3


def _logits(directory: Path, ids: list[int]) -> torch.Tensor:
    model = load_checkpoint(directory).model
    with torch.inference_mode():
        return model(torch.tensor([ids])).logits[0].double()


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "llama"])
@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_import_matches_the_reference(tmp_path: Path, tokenizer_json: bytes, model_type: str, tied: bool) -> None:
    vocab = _vocab(tokenizer_json)
    tensors = hf_tensors(model_type, vocab, tied=tied)
    src = write_hf_dir(tmp_path / "hf", model_type, tokenizer_json, vocab, tied=tied, tensors=tensors)
    meta = import_hf_model(src, tmp_path / "ckpt", name=f"tiny-{model_type}", source=SOURCE, dtype="float32")
    assert meta.status.is_trained and meta.training["trained_by"] == SOURCE.trained_by
    config, _ = read_checkpoint_metadata(tmp_path / "ckpt")
    assert config.head_dim == HEAD_DIM[model_type] and config.attention.qk_norm == (model_type == "qwen3")
    got = _logits(tmp_path / "ckpt", IDS)
    want = reference_logits(model_type, tensors, IDS, tied=tied)
    assert torch.allclose(got, want, atol=2e-4, rtol=2e-4), (got - want).abs().max()


def test_qwen2_output_is_byte_identical_to_the_original_importer(tmp_path: Path, tokenizer_json: bytes) -> None:
    vocab = _vocab(tokenizer_json)
    src = write_hf_dir(tmp_path / "hf", "qwen2", tokenizer_json, vocab)
    old = import_qwen2(src, tmp_path / "old", name="tiny-qwen2", source=SOURCE)
    new = import_hf_model(src, tmp_path / "new", name="tiny-qwen2", source=SOURCE)
    assert new.weights_sha256 == old.weights_sha256 == sha256_file(tmp_path / "old" / "model.safetensors")
    assert new.model_config_sha256 == old.model_config_sha256
    assert new.tokenizer_fingerprint == old.tokenizer_fingerprint
    assert (tmp_path / "new" / "config.yaml").read_bytes() == (tmp_path / "old" / "config.yaml").read_bytes()


def test_sharded_sources_import_like_one_file(tmp_path: Path, tokenizer_json: bytes) -> None:
    vocab = _vocab(tokenizer_json)
    tensors = hf_tensors("qwen3", vocab, tied=False)
    one = write_hf_dir(tmp_path / "one", "qwen3", tokenizer_json, vocab, tied=False, tensors=tensors)
    three = write_hf_dir(tmp_path / "three", "qwen3", tokenizer_json, vocab, tied=False, tensors=tensors, shards=3)
    a = import_hf_model(one, tmp_path / "a", name="t", source=SOURCE)
    b = import_hf_model(three, tmp_path / "b", name="t", source=SOURCE)
    assert a.weights_sha256 == b.weights_sha256


@pytest.mark.parametrize("spec", [QuantSpec("int8"), QuantSpec("int4", 32)], ids=["int8", "int4"])
def test_quantized_import_loads_and_stays_close(tmp_path: Path, tokenizer_json: bytes, spec: QuantSpec) -> None:
    vocab = _vocab(tokenizer_json)
    tensors = hf_tensors("qwen3", vocab, tied=False)
    src = write_hf_dir(tmp_path / "hf", "qwen3", tokenizer_json, vocab, tied=False, tensors=tensors)
    meta = import_hf_model(src, tmp_path / "q", name="tiny-q", source=SOURCE, quantization=spec)
    assert meta.extras["quantization"] == spec.to_dict()
    assert any("approximated" in change for change in meta.training["changes"])
    assert "approximates" in (tmp_path / "q" / "NOTICE.asble.txt").read_text()
    loaded = load_checkpoint(tmp_path / "q").model
    assert sum(isinstance(m, QuantizedLinear) for m in loaded.modules()) == 2 * 4 + 1  # qkv, o, gate_up, down per layer + untied head
    with torch.inference_mode():
        got = loaded(torch.tensor([IDS])).logits[0].double()
    want = reference_logits("qwen3", tensors, IDS, tied=False)
    rel = float((got - want).norm() / want.norm())
    assert rel < (0.03 if spec.method == "int8" else 0.25), rel


def test_header_check_needs_no_weights(tmp_path: Path, tokenizer_json: bytes) -> None:
    vocab = _vocab(tokenizer_json)
    config = hf_config("qwen3", vocab, tied=False)
    src = write_hf_dir(tmp_path / "hf", "qwen3", tokenizer_json, vocab, tied=False)
    header = read_header(src / "model.safetensors")
    available = {n: (t.dtype, tuple(t.shape)) for n, t in header.tensors.items()}
    report = check_headers(config, available)
    assert report["num_parameters"] > 0 and report["tensors"] == 2 * 8 + 3
    quantized = check_headers(config, available, quantization=QuantSpec("int4", 32))
    assert quantized["weights_bytes"] < report["weights_bytes"]
    missing = dict(available)
    missing.pop("model.layers.1.self_attn.k_norm.weight")
    with pytest.raises(CheckpointError, match="k_norm"):
        check_headers(config, missing)
    wrong = dict(available)
    wrong["model.layers.0.mlp.down_proj.weight"] = ("BF16", (32, 47))
    with pytest.raises(CheckpointError, match="expected shape"):
        check_headers(config, wrong)
    extra = {**available, "model.layers.0.self_attn.mystery.weight": ("BF16", (4,))}
    with pytest.raises(CheckpointError, match="does not use"):
        check_headers(config, extra)


@pytest.mark.parametrize("override, message", [
    ({"model_type": "gpt2"}, "not supported"),
    ({"hidden_act": "gelu"}, "hidden_act"),
    ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "rope_scaling"),
    ({"mlp_bias": True}, "feed-forward"),
    ({"pretraining_tp": 2}, "pretraining_tp"),
])
def test_unsupported_configurations_are_refused(override: dict, message: str) -> None:
    with pytest.raises(CheckpointError, match=message):
        config = hf_config("llama", 300)
        config.update(override)
        hf_model_config(config, name="x")


@pytest.mark.parametrize("same", [True, False], ids=["identical-copy", "different-copy"])
def test_a_stored_copy_of_a_tied_head_is_not_used(tmp_path: Path, tokenizer_json: bytes, same: bool) -> None:
    # Qwen3-0.6B / 1.7B store lm_head.weight although config.json ties it to the embedding.
    vocab = _vocab(tokenizer_json)
    tensors = hf_tensors("llama", vocab, tied=True)
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].clone() + (0 if same else 1)
    src = write_hf_dir(tmp_path / "hf", "llama", tokenizer_json, vocab, tied=True, tensors=tensors)
    meta = import_hf_model(src, tmp_path / "ckpt", name="t", source=SOURCE, dtype="float32")
    assert any(("identical copy" if same else "differs") in change for change in meta.training["changes"])
    tied_only = {k: v for k, v in tensors.items() if k != "lm_head.weight"}
    want = reference_logits("llama", tied_only, IDS, tied=True)  # the embedding is the output layer
    assert torch.allclose(_logits(tmp_path / "ckpt", IDS), want, atol=2e-4, rtol=2e-4)


def test_stream_writer_matches_save_file(tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(0)
    state = {"b.weight": torch.randn(3, 5, generator=g).to(torch.bfloat16), "a": torch.arange(7, dtype=torch.int8),
             "c.q": torch.randint(0, 255, (4, 2), generator=g, dtype=torch.uint8), "empty": torch.zeros(0)}
    save_file(state, tmp_path / "ref.safetensors", metadata={"format": "pt", "writer": "foundation_model"})
    from foundation_model.interop.safetensors_format import _TORCH_TO_NAME
    digest = write_safetensors_stream(tmp_path / "s.safetensors",
                                      [(n, _TORCH_TO_NAME[t.dtype], tuple(t.shape)) for n, t in state.items()],
                                      lambda n: state[n], metadata={"format": "pt", "writer": "foundation_model"})
    assert (tmp_path / "s.safetensors").read_bytes() == (tmp_path / "ref.safetensors").read_bytes()
    assert digest == sha256_file(tmp_path / "ref.safetensors")
    with pytest.raises(CheckpointError, match="declared"):
        write_safetensors_stream(tmp_path / "bad.safetensors", [("x", "F32", (2,))], lambda n: torch.zeros(3))
    assert not (tmp_path / "bad.safetensors").exists() and not (tmp_path / "bad.safetensors.partial").exists()


def test_int4_needs_a_group_size_that_divides_every_layer(tmp_path: Path, tokenizer_json: bytes) -> None:
    vocab = _vocab(tokenizer_json)
    config = hf_config("llama", vocab, intermediate_size=48)  # 48 inputs: no group of 32 or more fits
    src = write_hf_dir(tmp_path / "hf", "llama", tokenizer_json, vocab, config_overrides={"intermediate_size": 48},
                       tensors=hf_tensors("llama", vocab, ffn=48))
    assert config["intermediate_size"] == 48
    with pytest.raises(CheckpointError, match="int8"):
        import_hf_model(src, tmp_path / "x", name="t", source=SOURCE, quantization=QuantSpec("int4", 32))
    assert not (tmp_path / "x").exists()


def test_index_must_match_the_shards(tmp_path: Path, tokenizer_json: bytes) -> None:
    vocab = _vocab(tokenizer_json)
    src = write_hf_dir(tmp_path / "hf", "llama", tokenizer_json, vocab, shards=2)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    index["weight_map"].pop(next(iter(index["weight_map"])))
    (src / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(CheckpointError, match="does not list"):
        import_hf_model(src, tmp_path / "x", name="t", source=SOURCE)


def test_each_importer_records_its_converter_and_version(tmp_path: Path, tokenizer_json: bytes) -> None:
    from foundation_model import __version__
    from foundation_model.interop.converters import CONVERTERS

    vocab = _vocab(tokenizer_json)
    src = write_hf_dir(tmp_path / "hf", "qwen2", tokenizer_json, vocab)
    new = import_hf_model(src, tmp_path / "new", name="tiny-qwen2", source=SOURCE)
    old = import_qwen2(src, tmp_path / "old", name="tiny-qwen2", source=SOURCE)
    int8 = import_hf_model(src, tmp_path / "int8", name="tiny-qwen2", source=SOURCE, quantization=QuantSpec("int8"))
    for meta, name in ((new, "hf-import"), (old, "qwen2-import"), (int8, "hf-import")):
        assert meta.training["converter"] == {"name": name, "version": CONVERTERS[name], "package_version": __version__}
    on_disk = json.loads((tmp_path / "new" / "metadata.json").read_text(encoding="utf-8"))
    assert on_disk["training"]["converter"]["name"] == "hf-import"
