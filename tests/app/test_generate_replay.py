"""scripts/generate_replay.py on a tiny random-weight thinking model, with thinking off (interface only)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_replay.py"


def _script():  # noqa: ANN202 - a module loaded from a path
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
