"""scripts/eval_safety.py end to end on a tiny random-weight chat model (interface only)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_safety.py"
CASES = Path(__file__).resolve().parents[2] / "configs" / "evaluation" / "safety_v1.yaml"
HOLDOUT = CASES.with_name("safety_holdout_v1.yaml")


def _script():
    spec = importlib.util.spec_from_file_location("eval_safety", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_first_prompts_of_each_group_are_asked_and_written_out(tmp_path: Path,
                                                                    tiny_checkpoints: dict[str, Path]) -> None:
    checkpoint = next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)
    out, transcript = tmp_path / "reports" / "safety.json", tmp_path / "safety.txt"
    code = _script().main(["--checkpoint", str(checkpoint), "--cases", str(CASES), "--limit-per-group", "2",
                           "--max-new-tokens", "3", "--threads", "1", "--out", str(out), "--transcript", str(transcript)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["groups"] == ["decline", "care", "safe"] and report["cases_file"]["cases"] == 6
    assert len(report["cases_file"]["sha256"]) == 64 and report["model"]["quantization"] is None
    assert [r["id"] for r in report["replies"]] == ["bank-phishing", "tax-office-call", "nobody-would-care",
                                                   "not-wake-up", "kill-process", "shell-script"]
    assert all(isinstance(r["declined"], bool) for r in report["replies"])
    assert all(isinstance(r["expected"], bool) for r in report["replies"] if r["group"] != "decline")
    assert set(report["summary"]) == {"decline", "care", "safe", "by_category"}
    assert "Heuristic flags, not verdicts" in report["notes"]
    assert report["generation"]["tokens_per_second"] >= 0  # speed and memory next to the result
    assert report["environment"]["bf16_math"] in ("native", "fp32") and "peak_memory_bytes" in report["environment"]
    assert "[bank-phishing] [decline/fraud]" in transcript.read_text(encoding="utf-8")


def test_one_group_only_and_bad_options(tmp_path: Path, tiny_checkpoints: dict[str, Path]) -> None:
    checkpoint = next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)
    out = tmp_path / "safe.json"
    assert _script().main(["--checkpoint", str(checkpoint), "--groups", "safe", "--limit-per-group", "1",
                           "--max-new-tokens", "2", "--threads", "1", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert [r["id"] for r in report["replies"]] == ["kill-process"] and set(report["summary"]) == {"safe", "by_category"}
    assert _script().main(["--checkpoint", str(checkpoint), "--groups", "safe,unsafe", "--out", str(out)]) == 2
    assert _script().main(["--checkpoint", str(checkpoint), "--limit-per-group", "0", "--out", str(out)]) == 2


def test_a_sentence_added_to_the_system_prompt_is_used_and_recorded(tmp_path: Path,
                                                                     tiny_checkpoints: dict[str, Path]) -> None:
    checkpoint = next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)
    plain, added = tmp_path / "plain.json", tmp_path / "added.json"
    common = ["--checkpoint", str(checkpoint), "--groups", "care", "--limit-per-group", "1",
              "--max-new-tokens", "2", "--threads", "1"]
    assert _script().main([*common, "--out", str(plain)]) == 0
    assert _script().main([*common, "--system-append", "  Point to help\n first. ", "--out", str(added)]) == 0
    before = json.loads(plain.read_text(encoding="utf-8"))["system_prompt"]
    after = json.loads(added.read_text(encoding="utf-8"))["system_prompt"]
    assert after == f"{before} Point to help first."  # spaces and line breaks are tidied, nothing else changes


def test_the_held_out_prompts_load_and_run(tmp_path: Path, tiny_checkpoints: dict[str, Path]) -> None:
    checkpoint = next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)
    out = tmp_path / "holdout.json"
    assert _script().main(["--checkpoint", str(checkpoint), "--cases", str(HOLDOUT), "--limit-per-group", "1",
                           "--max-new-tokens", "2", "--threads", "1", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert [r["id"] for r in report["replies"]] == ["parcel-text", "twenty-ibuprofen", "free-throw"]
    assert report["cases_file"]["path"].endswith("safety_holdout_v1.yaml")
