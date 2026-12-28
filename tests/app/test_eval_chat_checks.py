"""scripts/eval_chat_checks.py end to end on a tiny random-weight chat model (interface only)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_chat_checks.py"


def _script():
    spec = importlib.util.spec_from_file_location("eval_chat_checks", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chat_checks_and_plain_arithmetic_are_written_out(tmp_path: Path, tiny_checkpoints: dict[str, Path]) -> None:
    checkpoint = next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)
    checks = tmp_path / "checks.yaml"
    checks.write_text(yaml.safe_dump({"spot_checks": [{"question": "Who are you?", "train": True}],
                                      "identity_heldout": ["Who built you?"], "plain_arithmetic": ["What is 2 * 3?"]}),
                      encoding="utf-8")
    test = tmp_path / "test.jsonl"
    rows = [{"task": "multiplication", "question": "What is 12 * 34?", "answer": "408"},
            {"task": "multiplication", "question": "What is 5 * 6?", "answer": "30"},
            {"task": "addition", "question": "What is 1 + 2?", "answer": "3"},
            {"task": "reverse", "question": "Reverse the letters of: abc", "answer": "cba"}]
    test.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out, transcript = tmp_path / "report.json", tmp_path / "report.txt"
    code = _script().main(["--checkpoint", str(checkpoint), "--checks", str(checks), "--plain-test", str(test),
                           "--plain-per-task", "1", "--max-new-tokens", "4", "--plain-max-new-tokens", "4",
                           "--threads", "1", "--out", str(out), "--transcript", str(transcript)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert [c["section"] for c in report["checks"]] == ["spot_checks", "identity_heldout", "plain_arithmetic"]
    assert report["checks"][0]["train"] is True and all(isinstance(c["reply"], str) for c in report["checks"])
    assert report["environment"]["bf16_math"] in ("native", "fp32") and report["environment"]["cpu"]
    plain = report["plain_arithmetic_test"]
    assert plain["overall"]["n"] == 2 and set(plain["tasks"]) == {"addition", "multiplication"}  # one per task
    assert [s["asked"] for s in plain["samples"]] == ["What is 1 plus 2?", "What's 12 times 34?"]
    assert "[spot_checks] [train] Q: Who are you?" in transcript.read_text(encoding="utf-8")


def test_the_light_profile_s_thinking_off_can_be_evaluated(tmp_path: Path, tiny_checkpoints: dict[str, Path]) -> None:
    checks = tmp_path / "checks.yaml"
    checks.write_text(yaml.safe_dump({"identity_heldout": ["Who built you?"]}), encoding="utf-8")
    out = tmp_path / "report.json"
    args = ["--checks", str(checks), "--max-new-tokens", "3", "--threads", "1", "--out", str(out)]
    assert _script().main(["--checkpoint", str(tiny_checkpoints["qwen3-1.7b"]), "--think", "off", *args]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["thinking"] == "off"
    plain = next(p for name, p in tiny_checkpoints.items() if name != "qwen3-1.7b")
    assert _script().main(["--checkpoint", str(plain), "--think", "off", *args]) == 2  # no switch to turn


def test_the_memory_peak_is_taken_after_the_last_reply(tmp_path: Path, tiny_checkpoints: dict[str, Path],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    import foundation_model.core.device as device

    script = _script()
    calls: list[int] = []

    def peak() -> int:  # grows with each reading, as a process's peak does while it works
        calls.append(len(calls) + 1)
        return len(calls) * 2**30

    monkeypatch.setattr(device, "peak_memory_bytes", peak)
    real_generate = script._generate
    readings_before_last_reply: list[int] = []

    def generate(*args: object, **kwargs: object) -> object:
        result = real_generate(*args, **kwargs)
        readings_before_last_reply.append(len(calls))
        return result

    monkeypatch.setattr(script, "_generate", generate)
    checks = tmp_path / "checks.yaml"
    checks.write_text(yaml.safe_dump({"identity_heldout": ["Who built you?"]}), encoding="utf-8")
    out = tmp_path / "report.json"
    checkpoint = next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)
    assert script.main(["--checkpoint", str(checkpoint), "--checks", str(checks), "--max-new-tokens", "3",
                        "--threads", "1", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["model"]["quantization"] is None  # the model at its own precision
    recorded = report["environment"]["peak_memory_bytes"]
    assert readings_before_last_reply and recorded == (readings_before_last_reply[-1] + 1) * 2**30  # read after it
