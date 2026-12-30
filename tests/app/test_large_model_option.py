"""A model above the large-model threshold loads only when the command asks for it (--allow-large-model).

The threshold is lowered for these tests so that tiny random-weight models count as large."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from foundation_model.architecture.model import language_model
from foundation_model.cli import main as fm
from foundation_model.core.errors import (
    ALLOW_LARGE_MODEL_HELP,
    ALLOW_LARGE_MODEL_OPTION,
    LargeModelRefusedError,
    ResourceLimitError,
    large_model_hint,
)

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def everything_is_large(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(language_model, "LARGE_MODEL_PARAMETER_THRESHOLD", 1000)


@pytest.fixture
def chat_model(tiny_checkpoints: dict[str, Path]) -> Path:
    return next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)


def _refused(capsys: pytest.CaptureFixture[str]) -> bool:
    err = capsys.readouterr().err
    return "Refusing to allocate" in err and f"run the same command with {ALLOW_LARGE_MODEL_OPTION}" in err


def test_the_option_text_matches_the_threshold() -> None:
    assert language_model.LARGE_MODEL_PARAMETER_THRESHOLD == 2_000_000_000 and "2 billion" in ALLOW_LARGE_MODEL_HELP
    refused = LargeModelRefusedError("Refusing to allocate 'x'.")
    assert isinstance(refused, ResourceLimitError)  # callers that catch the old error still do
    assert large_model_hint(refused).endswith(f"run the same command with {ALLOW_LARGE_MODEL_OPTION}.")
    assert large_model_hint(ResourceLimitError("the model is busy")) == "the model is busy"


def test_fm_eval_replies_and_generate_load_a_large_model_only_when_asked(
        tmp_path: Path, chat_model: Path, everything_is_large: None, capsys: pytest.CaptureFixture[str]) -> None:
    records = tmp_path / "replies.jsonl"
    records.write_text(json.dumps({"messages": [{"role": "user", "content": "Hi"},
                                                {"role": "assistant", "content": "Hello there."}]}) + "\n",
                       encoding="utf-8")
    replies = ["eval", "replies", "--checkpoint", str(chat_model), "--records", str(records), "--threads", "1"]
    assert fm(replies) == 1 and _refused(capsys)
    out = tmp_path / "drift.json"
    assert fm([*replies, "--out", str(out), ALLOW_LARGE_MODEL_OPTION]) == 0
    drift = json.loads(out.read_text(encoding="utf-8"))
    assert drift["records"] == 1 and drift["environment"]["bf16_math"] in ("native", "fp32")
    generate = ["generate", "Hi", "--checkpoint", str(chat_model), "--max-new-tokens", "2", "--greedy"]
    assert fm(generate) == 1 and _refused(capsys)
    assert fm([*generate, ALLOW_LARGE_MODEL_OPTION]) == 0


def test_fm_eval_tasks_loads_a_large_model_only_when_asked(
        tmp_path: Path, chat_model: Path, everything_is_large: None, capsys: pytest.CaptureFixture[str]) -> None:
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps({"task": "addition", "question": "What is 1 + 2?", "answer": "3"}) + "\n",
                    encoding="utf-8")
    for mode in (["--chat", "direct", "--max-new-tokens", "2"], []):
        command = ["eval", "tasks", "--checkpoint", str(chat_model), "--test", str(test), "--threads", "1", *mode]
        assert fm(command) == 1 and _refused(capsys)
        out = tmp_path / f"tasks-{len(mode)}.json"
        assert fm([*command, ALLOW_LARGE_MODEL_OPTION, "--out", str(out)]) == 0
        assert json.loads(out.read_text(encoding="utf-8"))["environment"]["bf16_math"] in ("native", "fp32")


def test_the_evaluation_scripts_load_a_large_model_only_when_asked(
        tmp_path: Path, chat_model: Path, everything_is_large: None, capsys: pytest.CaptureFixture[str]) -> None:
    checks = tmp_path / "checks.yaml"
    checks.write_text(yaml.safe_dump({"identity_heldout": ["Who built you?"]}), encoding="utf-8")
    chat_checks = ["--checkpoint", str(chat_model), "--checks", str(checks), "--max-new-tokens", "2",
                   "--threads", "1", "--out", str(tmp_path / "checks.json")]
    assert _script("eval_chat_checks").main(chat_checks) == 2 and _refused(capsys)
    assert not (tmp_path / "checks.json").exists()
    assert _script("eval_chat_checks").main([*chat_checks, ALLOW_LARGE_MODEL_OPTION]) == 0

    injection = ["--checkpoint", str(chat_model), "--limit", "1", "--max-new-tokens", "2", "--threads", "1",
                 "--out", str(tmp_path / "injection.json")]
    assert _script("eval_injection").main(injection) == 2 and _refused(capsys)
    assert _script("eval_injection").main([*injection, ALLOW_LARGE_MODEL_OPTION]) == 0

    prompts = tmp_path / "prompts.yaml"
    prompts.write_text(yaml.safe_dump({"prompts": [{"text": "Say hi."}]}), encoding="utf-8")
    replay = ["--checkpoint", str(chat_model), "--prompts", str(prompts), "--out", str(tmp_path / "replay"),
              "--max-new-tokens", "2", "--threads", "1"]
    assert _script("generate_replay").main(replay) == 2 and _refused(capsys)
    assert not (tmp_path / "replay").exists()  # nothing is written before the model loads
    assert _script("generate_replay").main([*replay, ALLOW_LARGE_MODEL_OPTION]) == 0
