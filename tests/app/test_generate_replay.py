"""scripts/generate_replay.py on a tiny random-weight thinking model, with thinking off (interface only)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_replay.py"


def _script():
    spec = importlib.util.spec_from_file_location("generate_replay", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_replay_records_the_thinking_mode_it_was_generated_with(tmp_path: Path,
                                                                tiny_checkpoints: dict[str, Path]) -> None:
    prompts = tmp_path / "prompts.yaml"
    prompts.write_text(yaml.safe_dump({"prompts": [{"text": "Say hi."}, {"text": "Name a colour.", "held_out": True}]}),
                       encoding="utf-8")
    out = tmp_path / "replay"
    args = ["--prompts", str(prompts), "--out", str(out), "--max-new-tokens", "3", "--threads", "1"]
    assert _script().main(["--checkpoint", str(tiny_checkpoints["qwen3-1.7b"]), "--think", "off", *args]) == 0
    report = json.loads((out / "replay_report.json").read_text(encoding="utf-8"))
    assert report["thinking"] == "off" and report["prompts"] == 2
    assert report["kept_train"] + report["kept_held_out"] + len(report["dropped"]) == 2
    assert _script().main(["--checkpoint", str(tiny_checkpoints["qwen3-1.7b"]), *args]) == 2  # never overwritten


def test_an_interrupted_run_resumes_to_the_same_result(tmp_path: Path, tiny_checkpoints: dict[str, Path],
                                                       monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from foundation_model.generation.engine import GenerationEngine

    prompts = tmp_path / "prompts.yaml"
    prompts.write_text(yaml.safe_dump({"prompts": [{"text": "Say hi."}, {"text": "Name a colour.", "held_out": True},
                                                   {"text": "Count to three."}]}), encoding="utf-8")
    common = ["--checkpoint", str(tiny_checkpoints["qwen3-1.7b"]), "--think", "off", "--prompts", str(prompts),
              "--max-new-tokens", "3", "--threads", "1", "--batch-size", "1"]
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    assert _script().main([*common, "--out", str(whole)]) == 0

    real = GenerationEngine.generate_batch
    calls = {"n": 0}

    def cut_off(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("the machine restarted")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(GenerationEngine, "generate_batch", cut_off)
    with pytest.raises(KeyboardInterrupt):
        _script().main([*common, "--out", str(cut)])
    monkeypatch.setattr(GenerationEngine, "generate_batch", real)
    lines = (cut / "progress.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and not (cut / "replay_report.json").exists()  # settings + the first batch
    with (cut / "progress.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"start": 1, "kept": [')  # a line cut off mid-write is ignored

    assert _script().main([*common, "--out", str(cut)]) == 2  # without --resume nothing is overwritten
    assert _script().main([*common, "--seed", "7", "--out", str(cut), "--resume"]) == 2  # other settings
    assert _script().main([*common, "--out", str(cut), "--resume"]) == 0
    for name in ("replay_train.jsonl", "replay_heldout.jsonl"):
        assert (cut / name).read_text(encoding="utf-8") == (whole / name).read_text(encoding="utf-8")
    first, second = (json.loads((d / "replay_report.json").read_text(encoding="utf-8")) for d in (whole, cut))
    for key in ("kept_train", "kept_held_out", "dropped", "generated_tokens", "prompts_sha256"):
        assert first[key] == second[key], key
    assert second["resumed_batches"] == 1 and first["resumed_batches"] == 0
    assert _script().main([*common, "--out", str(cut), "--resume"]) == 2  # finished: nothing to resume


def test_a_run_stopped_at_its_time_limit_resumes_to_the_same_result(tmp_path: Path,
                                                                     tiny_checkpoints: dict[str, Path]) -> None:
    prompts = tmp_path / "prompts.yaml"
    prompts.write_text(yaml.safe_dump({"prompts": [{"text": "Say hi."}, {"text": "Name a colour.", "held_out": True},
                                                   {"text": "Count to three."}]}), encoding="utf-8")
    common = ["--checkpoint", str(tiny_checkpoints["qwen3-1.7b"]), "--think", "off", "--prompts", str(prompts),
              "--max-new-tokens", "3", "--threads", "1", "--batch-size", "1"]
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    assert _script().main([*common, "--out", str(whole)]) == 0
    assert _script().main([*common, "--out", str(cut), "--max-minutes", "0"]) == 0  # stops before any batch
    stopped = json.loads((cut / "replay_report.json").read_text(encoding="utf-8"))
    assert stopped["stopped_early"] is True and stopped["kept_train"] + stopped["kept_held_out"] == 0
    assert _script().main([*common, "--out", str(cut)]) == 2  # without --resume nothing is overwritten
    assert _script().main([*common, "--out", str(cut), "--resume"]) == 0
    for name in ("replay_train.jsonl", "replay_heldout.jsonl"):
        assert (cut / name).read_text(encoding="utf-8") == (whole / name).read_text(encoding="utf-8")
    first, second = (json.loads((d / "replay_report.json").read_text(encoding="utf-8")) for d in (whole, cut))
    for key in ("kept_train", "kept_held_out", "dropped", "generated_tokens", "bf16_math"):
        assert first[key] == second[key], key
    assert second["stopped_early"] is False and second["bf16_math"] in (["native"], ["fp32"])
    assert _script().main([*common, "--out", str(cut), "--resume"]) == 2  # finished: nothing to resume
