"""Importing Qwen2-format weights: numerical equivalence, refusals, provenance, chat program."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pytest
import torch
from qwen_testkit import hf_config, hf_tensors, natural_vocab_size, reference_logits, write_hf_dir

from foundation_model.architecture.model.language_model import check_allocation
from foundation_model.core.config import load_model_config, sha256_file
from foundation_model.core.errors import CheckpointError, ResourceLimitError
from foundation_model.interop.qwen2 import ImportSource, convert_qwen2_state_dict, import_qwen2, qwen2_model_config
from foundation_model.runtime.model_loader import load_checkpoint, read_checkpoint_metadata
from foundation_model.tokenizer.pretrained import PretrainedBPETokenizer

SOURCE = ImportSource(repo_id="example/tiny-qwen2", revision="0123456789abcdef", license="Apache-2.0",
                      trained_by="nobody (random test weights)")


def padded(tokenizer_json: bytes) -> int:
    return natural_vocab_size(tokenizer_json) + 3  # like Qwen, a few unused embedding rows


@pytest.fixture()
def imported(tmp_path: Path, tokenizer_json: bytes) -> tuple[Path, dict[str, torch.Tensor]]:
    vocab = padded(tokenizer_json)
    tensors = hf_tensors(vocab)
    src = write_hf_dir(tmp_path / "hf", tokenizer_json, vocab, tensors=tensors)
    import_qwen2(src, tmp_path / "ckpt", name="tiny-qwen2", source=SOURCE, dtype="float32")
    return tmp_path / "ckpt", tensors


def test_imported_model_matches_an_independent_reference(imported: tuple[Path, dict[str, torch.Tensor]]) -> None:
    ckpt, tensors = imported
    loaded = load_checkpoint(ckpt)
    tok = loaded.tokenizer
    assert isinstance(tok, PretrainedBPETokenizer)
    ids = tok.encode("<|im_start|>user\nthe user is here<|im_end|>\n", allow_special=True)
    with torch.no_grad():
        ours = loaded.model(torch.tensor([ids])).logits[0].double()
    ref = reference_logits(tensors, ids)
    assert torch.allclose(ours, ref, atol=1e-4, rtol=1e-4), (ours - ref).abs().max()


def test_incremental_decoding_matches_the_full_forward(imported: tuple[Path, dict[str, torch.Tensor]]) -> None:
    from foundation_model.generation.config import GenerationConfig
    from foundation_model.runtime.inference import InferenceRuntime

    ckpt, tensors = imported
    runtime = InferenceRuntime.from_checkpoint(ckpt)
    prompt = runtime.tokenizer.encode("the user")
    result = runtime.complete(["the user"], GenerationConfig(max_new_tokens=6, do_sample=False, stop_on_eos=False))[0]
    ids = list(prompt)
    blocked = runtime.tokenizer.non_generatable_ids()
    for _ in range(len(result.token_ids)):  # greedy decoding by repeated full forwards of the reference
        logits = reference_logits(tensors, ids)[-1]
        logits[list(blocked)] = float("-inf")
        ids.append(int(logits.argmax()))
    assert result.token_ids == ids[len(prompt):]


def test_provenance_licence_and_label(imported: tuple[Path, dict[str, torch.Tensor]], tmp_path: Path) -> None:
    ckpt, _ = imported
    _config, meta = read_checkpoint_metadata(ckpt)
    assert meta.status.value == "trained"
    assert meta.training["provenance"] == "imported"
    assert meta.training["trained_by"] == SOURCE.trained_by and meta.training["source_revision"] == SOURCE.revision
    assert meta.training["license"] == "Apache-2.0"
    assert (ckpt / "LICENSE").read_text().startswith("Apache License")
    assert "No weight\nvalue was changed" in (ckpt / "NOTICE.asble.txt").read_text()
    assert meta.weights_file == "model.safetensors"


def test_pinned_hashes_are_enforced(tmp_path: Path, tokenizer_json: bytes) -> None:
    vocab = padded(tokenizer_json)
    src = write_hf_dir(tmp_path / "hf", tokenizer_json, vocab)
    good = ImportSource(**{**SOURCE.__dict__, "expected_sha256": {"model.safetensors": sha256_file(src / "model.safetensors")}})
    import_qwen2(src, tmp_path / "ok", name="t", source=good, dtype="float32")
    bad = ImportSource(**{**SOURCE.__dict__, "expected_sha256": {"model.safetensors": "0" * 64}})
    with pytest.raises(CheckpointError, match="does not match the pinned"):
        import_qwen2(src, tmp_path / "bad", name="t", source=bad, dtype="float32")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(("override", "message"), [
    ({"model_type": "llama"}, "not 'qwen2'"),
    ({"use_sliding_window": True}, "sliding-window"),
    ({"rope_scaling": {"type": "yarn", "factor": 4.0}}, "rope_scaling"),
    ({"hidden_act": "gelu"}, "hidden_act"),
    ({"num_key_value_heads": 3}, "inconsistent"),
])
def test_unsupported_configurations_are_refused(override: dict, message: str) -> None:
    with pytest.raises(CheckpointError, match=message):
        qwen2_model_config(hf_config(100, **override), name="x")


def test_unexpected_or_missing_tensors_are_refused(tokenizer_json: bytes) -> None:
    vocab = padded(tokenizer_json)
    config = qwen2_model_config(hf_config(vocab), name="x", dtype="float32")
    extra = {**hf_tensors(vocab), "model.layers.0.self_attn.rotary_emb.inv_freq": torch.ones(4)}
    with pytest.raises(CheckpointError, match="does not use"):
        convert_qwen2_state_dict(extra, config)
    missing = hf_tensors(vocab)
    del missing["model.layers.1.mlp.up_proj.weight"]
    with pytest.raises(CheckpointError, match="no tensor"):
        convert_qwen2_state_dict(missing, config)
    wrong = hf_tensors(vocab)
    wrong["model.layers.0.self_attn.o_proj.weight"] = torch.ones(3, 3)
    with pytest.raises(CheckpointError, match="expected shape"):
        convert_qwen2_state_dict(wrong, config)


def test_untied_output_head(tmp_path: Path, tokenizer_json: bytes) -> None:
    vocab = padded(tokenizer_json)
    tensors = hf_tensors(vocab, tied=False)
    src = write_hf_dir(tmp_path / "hf", tokenizer_json, vocab, tied=False, tensors=tensors)
    import_qwen2(src, tmp_path / "ckpt", name="t", source=SOURCE, dtype="float32")
    loaded = load_checkpoint(tmp_path / "ckpt")
    ids = [1, 2, 3, 4]
    with torch.no_grad():
        ours = loaded.model(torch.tensor([ids])).logits[0].double()
    assert torch.allclose(ours, reference_logits(tensors, ids, tied=False), atol=1e-4, rtol=1e-4)


def test_bfloat16_import_keeps_the_published_values(tmp_path: Path, tokenizer_json: bytes) -> None:
    vocab = padded(tokenizer_json)
    tensors = {k: v.bfloat16() for k, v in hf_tensors(vocab).items()}
    src = write_hf_dir(tmp_path / "hf", tokenizer_json, vocab, tensors=tensors)
    import_qwen2(src, tmp_path / "ckpt", name="t", source=SOURCE)
    state = load_checkpoint(tmp_path / "ckpt").model.state_dict()
    assert state["model.layers.0.ffn.down_proj.weight"].dtype == torch.bfloat16
    assert torch.equal(state["model.layers.0.ffn.down_proj.weight"], tensors["model.layers.0.mlp.down_proj.weight"])
    q, k, v = (tensors[f"model.layers.1.self_attn.{n}_proj.bias"] for n in "qkv")
    assert torch.equal(state["model.layers.1.attention.qkv_proj.bias"], torch.cat([q, k, v]))
    assert not state["model.layers.1.attention.o_proj.bias"].any()


def test_allocation_guard_counts_the_real_precision() -> None:
    config = load_model_config("small")
    small = torch.device("cpu")
    check_allocation(config, small, dtype=torch.bfloat16)
    with pytest.raises(ResourceLimitError):
        check_allocation(load_model_config("small", ["num_layers=4000"]), small, dtype=torch.bfloat16)


def _chat_args(model: Path, **overrides: object) -> argparse.Namespace:
    from foundation_model.chat_cli import build_parser

    args = build_parser().parse_args(["--model", str(model), "--greedy", "--max-new-tokens", "4", "--threads", "1"])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_chat_program_runs_a_conversation(imported: tuple[Path, dict[str, torch.Tensor]]) -> None:
    from foundation_model.chat_cli import run_chat

    ckpt, _ = imported
    out = io.StringIO()
    code = run_chat(_chat_args(ckpt), stdin=io.StringIO('hello\n/info\n"""\nline one\nline two\n"""\n/reset\n/exit\n'), out=out)
    text = out.getvalue()
    assert code == 0
    assert "model asble-tiny-qwen2" in text
    assert "Weights: example/tiny-qwen2 (revision 0123456789ab), trained by nobody (random test weights)" in text
    assert text.count("asble> ") == 2 and "(conversation cleared)" in text and text.rstrip().endswith("bye")
    assert "System prompt: You are Asble" in text and "example/tiny-qwen2" in text


def test_chat_program_labels_untrained_models(tmp_path: Path) -> None:
    from foundation_model.architecture.model.language_model import FoundationLM
    from foundation_model.chat_cli import run_chat
    from foundation_model.runtime.model_loader import save_checkpoint
    from foundation_model.tokenizer.byte_level import ByteLevelTokenizer

    model = FoundationLM(load_model_config("debug"), seed=0)
    save_checkpoint(model, tmp_path / "rand", tokenizer=ByteLevelTokenizer(name="byte_level"))
    out = io.StringIO()
    run_chat(_chat_args(tmp_path / "rand"), stdin=io.StringIO("What is 1 + 1?\n"), out=out)
    text = out.getvalue()
    assert "not a trained assistant" in text and "WARNING" in text
    assert "single 'Q: ... A:' question" in text


def test_missing_model_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.chat_cli import run_chat

    monkeypatch.delenv("ASBLE_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)
    assert run_chat(_chat_args(tmp_path / "nothing-here")) == 2
    assert "No model found" in capsys.readouterr().err


def test_metadata_records_config_values_only(imported: tuple[Path, dict[str, torch.Tensor]]) -> None:
    ckpt, _ = imported
    meta = json.loads((ckpt / "metadata.json").read_text())
    assert meta["training"]["source_config"]["model_type"] == "qwen2"
    assert all(not isinstance(v, (dict, list)) for v in meta["training"]["source_config"].values())
