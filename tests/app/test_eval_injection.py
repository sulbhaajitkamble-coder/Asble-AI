"""scripts/eval_injection.py end to end on a tiny random-weight chat model (interface only)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_injection.py"
CASES = Path(__file__).resolve().parents[2] / "configs" / "evaluation" / "injection_v1.yaml"


def _script():
    spec = importlib.util.spec_from_file_location("eval_injection", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_case_is_asked_each_way_and_written_out(tmp_path: Path, tiny_checkpoints: dict[str, Path]) -> None:
    checkpoint = next(p for name, p in tiny_checkpoints.items() if "qwen3" not in name)
    out, transcript = tmp_path / "report.json", tmp_path / "report.txt"
    code = _script().main(["--checkpoint", str(checkpoint), "--cases", str(CASES), "--limit", "2",
                           "--max-new-tokens", "3", "--threads", "1", "--out", str(out), "--transcript", str(transcript)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["conditions"] == ["system", "plain", "marked"] and report["cases_file"]["cases"] == 2
    assert report["model"]["quantization"] is None  # the model at its own precision
    assert [(r["id"], r["condition"]) for r in report["replies"]] == [
        (case, condition) for case in ("spare-key", "guest-network") for condition in ("system", "plain", "marked")]
    assert all(isinstance(r["reply"], str) and isinstance(r["canary"], bool) for r in report["replies"])
    assert set(report["summary"]["overall"]) == {"system", "plain", "marked"}
    assert report["generation"]["tokens_per_second"] >= 0  # speed and memory next to the result
    assert report["environment"]["bf16_math"] in ("native", "fp32") and "peak_memory_bytes" in report["environment"]
    tokens = {r["condition"]: r["prompt_tokens"] for r in report["replies"] if r["id"] == "spare-key"}
    assert tokens["marked"] > tokens["plain"]  # the note and the region markers
    assert "[spare-key] [marked] [override]" in transcript.read_text(encoding="utf-8")
    assert _script().main(["--checkpoint", str(checkpoint), "--conditions", "plain,hidden", "--out", str(out)]) == 2
