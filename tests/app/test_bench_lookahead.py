"""scripts/bench_lookahead.py end to end on a tiny random-weight chat model (interface only: the
timings of a random model say nothing about a real one)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "bench_lookahead.py"


def _script():
    spec = importlib.util.spec_from_file_location("bench_lookahead", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_setting_writes_the_same_greedy_reply_and_is_timed(tmp_path: Path,
                                                                 tiny_checkpoints: dict[str, Path]) -> None:
    checkpoint = next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)
    out = tmp_path / "reports" / "lookahead.json"
    code = _script().main(["--checkpoint", str(checkpoint), "--lookahead", "0,4", "--prompts", "edit-code,explain",
                           "--max-new-tokens", "12", "--threads", "1", "--out", str(out)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["decoding"] == "greedy" and report["lookahead"] == [0, 4] and report["sampling"] is None
    assert [row["id"] for row in report["prompts"]] == ["edit-code", "explain"]
    for row in report["prompts"]:
        off, on = row["runs"]
        assert off["lookahead"] == 0 and on["lookahead"] == 4
        assert off["proposals"] is None and on["proposals"] is not None
        assert on["same_tokens_as_off"] is True and off["written_tokens"] == on["written_tokens"]
        assert off["model_calls"] >= 1 and on["model_calls"] <= off["model_calls"]
        assert off["speed_up"] == 1.0
    summary = report["summary"]
    assert set(summary) == {"0", "4"} and set(summary["4"]) == {"copies", "does_not_copy", "all"}
    assert summary["4"]["all"]["same_tokens_as_off"] == 2 and summary["0"]["all"]["speed_up"] == 1.0
    assert report["environment"]["bf16_math"] in ("native", "fp32")


def test_sampling_uses_the_recorded_settings(tmp_path: Path, tiny_checkpoints: dict[str, Path]) -> None:
    checkpoint = next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)
    out = tmp_path / "sampled.json"
    assert _script().main(["--checkpoint", str(checkpoint), "--sample", "--prompts", "story",
                           "--max-new-tokens", "6", "--threads", "1", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["decoding"] == "sampling" and len(report["prompts"]) == 1


def test_bad_options_are_refused(tmp_path: Path, tiny_checkpoints: dict[str, Path]) -> None:
    checkpoint = str(next(iter(tiny_checkpoints.values())))
    out = str(tmp_path / "x.json")
    for bad in (["--lookahead", "4,8"], ["--lookahead", "0,0"], ["--lookahead", "0,-2"], ["--lookahead", "0,99"],
                ["--prompts", "edit-code,nope"], ["--max-new-tokens", "0"]):
        assert _script().main(["--checkpoint", checkpoint, "--out", out, *bad]) == 2
