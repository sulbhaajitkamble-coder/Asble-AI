"""Chat-format evaluation commands on a tiny imported chat model (random test weights)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from qwen_testkit import hf_tensors, natural_vocab_size, write_hf_dir

from foundation_model.adapters.config import LoRAConfig
from foundation_model.adapters.lora import attach_lora, base_identity, save_adapter
from foundation_model.cli import main as fm_main
from foundation_model.data.synthetic import build_dataset
from foundation_model.interop.qwen2 import ImportSource, import_qwen2
from foundation_model.runtime.model_loader import load_checkpoint, save_checkpoint
from foundation_model.tokenizer.byte_level import ByteLevelTokenizer

SOURCE = ImportSource(repo_id="example/tiny-qwen2", revision="0123456789abcdef", license="Apache-2.0",
                      trained_by="nobody (random test weights)")


@pytest.fixture()
def chat_model(tmp_path: Path, tokenizer_json: bytes) -> Path:
    vocab = natural_vocab_size(tokenizer_json) + 3
    src = write_hf_dir(tmp_path / "hf", tokenizer_json, vocab, tensors=hf_tensors(vocab))
    import_qwen2(src, tmp_path / "ckpt", name="tiny-qwen2", source=SOURCE, dtype="float32")
    return tmp_path / "ckpt"


def test_chat_task_evaluation_reports_strict_and_normalized_scores(chat_model: Path, tmp_path: Path) -> None:
    build_dataset(tmp_path / "data", seed=1, train_per_task=2, validation_per_task=1, test_per_task=2,
                  tasks=["addition", "parity"])
    out = tmp_path / "report.json"
    code = fm_main(["eval", "tasks", "--checkpoint", str(chat_model), "--chat", "direct", "--test",
                    str(tmp_path / "data" / "test.jsonl"), "--batch-size", "2", "--max-new-tokens", "4",
                    "--out", str(out)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["decoding"]["mode"] == "direct" and report["decoding"]["system_prompt"].startswith("You are Asble")
    assert report["overall"]["n"] == 4 and set(report["tasks"]) == {"addition", "parity"}
    for task in report["tasks"].values():
        assert {"strict_accuracy", "accuracy", "ci95", "majority_baseline"} <= set(task)
    assert report["generation"]["max_new_tokens"] == 4
    assert report["model"]["weights_status"] == "trained"  # imported weights are labelled as trained by their maker
    assert len(report["samples"]) == 4
    assert report["thinking"] == "none"  # Qwen2.5 has no thinking switch...
    assert fm_main(["eval", "tasks", "--checkpoint", str(chat_model), "--chat", "direct", "--think", "off",
                    "--test", str(tmp_path / "data" / "test.jsonl")]) == 2  # ...so --think is refused


def test_reply_likelihood_is_unchanged_by_an_untrained_adapter(chat_model: Path, tmp_path: Path,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    records = tmp_path / "replies.jsonl"
    records.write_text(json.dumps({"messages": [{"role": "user", "content": "hello there"},
                                                {"role": "assistant", "content": "hi, how are you?"}]}) + "\n",
                       encoding="utf-8")
    loaded = load_checkpoint(chat_model)
    adapters = attach_lora(loaded.model, LoRAConfig(rank=2, alpha=4.0, target_modules=["o_proj"]))
    save_adapter(tmp_path / "zero", adapters, base=base_identity(loaded.metadata, chat_model), name="zero", trained=False)
    with torch.no_grad():
        for _name, adapter in adapters.items():
            adapter.lora_B.normal_(0, 0.5)
    save_adapter(tmp_path / "moved", adapters, base=base_identity(loaded.metadata, chat_model), name="moved",
                 trained=True, training={"run_id": "unit", "step": 1, "tokens_seen": 1})
    results = {}
    for label, extra in (("base", []), ("zero", ["--adapter", str(tmp_path / "zero")]),
                         ("moved", ["--adapter", str(tmp_path / "moved")])):
        out = tmp_path / f"{label}.json"
        assert fm_main(["eval", "replies", "--checkpoint", str(chat_model), "--records", str(records),
                        "--out", str(out), *extra]) == 0
        results[label] = json.loads(out.read_text(encoding="utf-8"))
    assert results["base"]["records"] == 1 and results["base"]["reply_tokens"] > 0
    speed = results["base"]["speed"]  # speed and memory next to the result
    assert speed["seconds"] >= 0 and speed["reply_tokens_per_second"] > 0
    assert os.name != "posix" or results["base"]["environment"]["peak_memory_bytes"] > 0
    assert "scored in" in capsys.readouterr().out
    assert results["zero"]["nll_per_token"] == results["base"]["nll_per_token"]
    assert results["moved"]["nll_per_token"] != results["base"]["nll_per_token"]
    assert results["moved"]["model"]["name"].endswith("+moved")


def test_chat_evaluation_refuses_models_without_a_chat_template(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from foundation_model.architecture.model.language_model import FoundationLM
    from foundation_model.core.config import load_model_config

    save_checkpoint(FoundationLM(load_model_config("debug"), seed=0), tmp_path / "plain",
                    tokenizer=ByteLevelTokenizer(name="byte_level"))
    build_dataset(tmp_path / "data", seed=1, train_per_task=1, validation_per_task=1, test_per_task=1, tasks=["parity"])
    test = str(tmp_path / "data" / "test.jsonl")
    assert fm_main(["eval", "tasks", "--checkpoint", str(tmp_path / "plain"), "--chat", "direct", "--test", test]) == 2
    assert "no chat template" in capsys.readouterr().err
    assert fm_main(["eval", "tasks", "--checkpoint", str(tmp_path / "plain"), "--adapter", "x", "--test", test]) == 2
    assert "--adapter needs --chat" in capsys.readouterr().err


def test_reports_record_an_int8_copy_and_none_for_the_model_itself(chat_model: Path, tmp_path: Path) -> None:
    from foundation_model.architecture.quantization import QuantSpec
    from foundation_model.interop.hf_import import import_hf_model

    copy = tmp_path / "int8"
    import_hf_model(chat_model.parent / "hf", copy, name="tiny-qwen2", source=SOURCE, quantization=QuantSpec("int8"))
    build_dataset(tmp_path / "data", seed=1, train_per_task=2, validation_per_task=1, test_per_task=1,
                  tasks=["addition"])
    records = tmp_path / "replies.jsonl"
    records.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"},
                                                {"role": "assistant", "content": "hello"}]}) + "\n", encoding="utf-8")
    for checkpoint, expected in ((chat_model, None), (copy, "int8")):
        tasks, replies = tmp_path / f"{checkpoint.name}-tasks.json", tmp_path / f"{checkpoint.name}-replies.json"
        assert fm_main(["eval", "tasks", "--checkpoint", str(checkpoint), "--chat", "direct", "--test",
                        str(tmp_path / "data" / "test.jsonl"), "--batch-size", "1", "--max-new-tokens", "2",
                        "--out", str(tasks)]) == 0
        assert fm_main(["eval", "replies", "--checkpoint", str(checkpoint), "--records", str(records),
                        "--out", str(replies)]) == 0
        for out in (tasks, replies):
            quantization = json.loads(out.read_text(encoding="utf-8"))["model"]["quantization"]
            if expected is None:
                assert quantization is None
            else:
                assert quantization["method"] == expected
