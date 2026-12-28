"""`asble train compare`: each run's measured results, read from the evaluation reports that name it.

A figure is shown only from a report file, and a "before" figure only from a report that measured
the run's starting model the same way; nothing is estimated or filled in.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.groups import dispatch
from foundation_model.services.run_results import load_measurements, run_results
from foundation_model.services.training_status import run_report

TASKS = "verified-answer evaluation on synthetic tasks (chat, {mode} mode)"
REPLIES = "likelihood of recorded assistant replies (teacher forcing)"
DECODING = {"direct": {"strategy": "greedy", "mode": "direct", "instruction": "Reply with only the final answer.",
                       "system_prompt": "You are Asble.", "max_new_tokens": 48},
            "reasoning": {"strategy": "greedy", "mode": "reasoning", "instruction": "Work it out step by step.",
                          "system_prompt": "You are Asble.", "max_new_tokens": 512}}


def _model(adapter: str | None = None, *, checkpoint: str = "artifacts/models/base-m", weights: str = "aa11",
           quantization: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"name": "m", "checkpoint": checkpoint, "weights_sha256": weights, "dtype": "bfloat16",
            "adapter": {"path": adapter, "trained": True} if adapter else None, "quantization": quantization}


def _tasks(mode: str, correct: int, n: int = 10, *, test: str = "t1", thinking: Any = "off", **model: Any) -> dict[str, Any]:
    return {"report": TASKS.format(mode=mode), "created_at": "2026-12-24T10:00:00+00:00", "model": _model(**model),
            "test_file": {"path": "test.jsonl", "sha256": test, "records_used": n}, "decoding": DECODING[mode],
            "thinking": thinking, "overall": {"n": n, "correct": correct, "accuracy": correct / n}}


def _replies(nll: float, *, records: str = "r1", **model: Any) -> dict[str, Any]:
    return {"report": REPLIES, "created_at": "2026-12-24T10:00:00+00:00", "model": _model(**model),
            "records_file": {"path": "artifacts/datasets/replay-m-v1/replay_heldout.jsonl", "sha256": records},
            "records": 4, "reply_tokens": 200, "nll_per_token": nll}


def _run(root: Path, run_id: str, *, best: str, original: str = "step_000000000", stage: str = "sft") -> Path:
    run = root / "artifacts" / "runs" / run_id
    (run / "checkpoints" / best).mkdir(parents=True)
    summary = {"stage": stage, "steps_completed": 20, "tokens_seen": 1000, "best_eval_loss": 0.5, "last_loss": 0.4,
               "best_checkpoint": str(run / "checkpoints" / best), "original_checkpoint": str(run / "checkpoints" / original)}
    (run / "training_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run


def _write(root: Path, name: str, data: Any) -> None:
    folder = root / "artifacts" / "reports"
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


@pytest.fixture()
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ASBLE_RUNS_DIR", str(tmp_path / "artifacts" / "runs"))
    adapter = "artifacts/runs/run-009-x-lora/checkpoints/{}"
    _run(tmp_path, "run-009-x-lora", best="step_000000020")
    _write(tmp_path, "base_direct.json", _tasks("direct", 5))
    _write(tmp_path, "run_direct.json", _tasks("direct", 8, adapter=adapter.format("step_000000020")))
    # Another checkpoint of the same run: not the best one, so not shown.
    _write(tmp_path, "run_direct_step10.json", _tasks("direct", 9, adapter=adapter.format("step_000000010")))
    # The base was measured on another test file: not the same measurement, so no "before".
    _write(tmp_path, "base_reasoning.json", _tasks("reasoning", 6, test="t2"))
    _write(tmp_path, "run_reasoning.json", _tasks("reasoning", 7, adapter=adapter.format("step_000000020")))
    _write(tmp_path, "base_drift.json", _replies(0.40))
    _write(tmp_path, "run_drift.json", _replies(0.50, adapter=adapter.format("step_000000020")))
    _write(tmp_path, "broken.json", "{ not json")
    _write(tmp_path, "list.json", [1, 2, 3])
    _write(tmp_path, "chat_checks_no_sums.json", {"report": "chat checks: greedy replies", "model": _model(
        adapter.format("step_000000020")), "checks": []})
    return tmp_path


def test_compare_shows_results_beside_the_same_measurement_of_the_base(tree: Path,
                                                                        capsys: pytest.CaptureFixture[str]) -> None:
    assert dispatch(["train", "compare", "run-009-x-lora"]) == 0
    out = capsys.readouterr().out
    direct = next(line for line in out.splitlines() if "direct answers" in line)
    assert "step_000000020" in direct and "8/10 80.0%" in direct and "5/10 50.0%" in direct and "+30.0 points" in direct
    reasoning = next(line for line in out.splitlines() if "step by step" in line)
    assert "7/10 70.0%" in reasoning and "not measured" in reasoning and "points" not in reasoning
    drift = next(line for line in out.splitlines() if "drift, replay-m-v1" in line)
    assert "0.5000" in drift and "0.4000" in drift and "+25.0%" in drift
    assert "9/10" not in out  # the other checkpoint's figure


def test_compare_json_names_every_file_it_read_figures_from(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert dispatch(["train", "compare", "run-009-x-lora", "--json"]) == 0
    [run] = json.loads(capsys.readouterr().out)
    results = run["results"]
    assert results["checkpoint"] == "step_000000020"
    rows = {row["measurement"]: row for row in results["measurements"]}
    assert set(rows) == {"direct answers", "step by step", "drift, replay-m-v1"}
    assert rows["direct answers"]["file"] == "run_direct.json" and rows["direct answers"]["before_file"] == "base_direct.json"
    assert rows["direct answers"]["before_model"] == "base-m" and rows["direct answers"]["change_points"] == 30.0
    assert rows["step by step"]["before"] is None and "change_points" not in rows["step by step"]
    assert rows["drift, replay-m-v1"]["change_relative"] == 0.25


def test_a_base_with_other_weights_or_settings_is_not_the_same_measurement(tmp_path: Path) -> None:
    adapter = "artifacts/runs/run-011-y-lora/checkpoints/step_000000005"
    run = _run(tmp_path, "run-011-y-lora", best="step_000000005")
    _write(tmp_path, "run.json", _tasks("direct", 6, adapter=adapter))
    _write(tmp_path, "base_other_weights.json", _tasks("direct", 3, weights="bb22"))
    _write(tmp_path, "base_thinking_on.json", _tasks("direct", 4, thinking="on"))
    _write(tmp_path, "base_other_model.json", _tasks("direct", 2, checkpoint="artifacts/models/other"))
    measurements = load_measurements([tmp_path / "artifacts" / "reports"])
    [row] = run_results(run_report(run), measurements)["measurements"]
    assert row["result"]["correct"] == 6 and row["before"] is None
    # The same base, recorded with an absolute path and "none" for a model without thinking, matches.
    _write(tmp_path, "run_none.json", _tasks("reasoning", 9, adapter=adapter, thinking="none"))
    _write(tmp_path, "base_none.json", _tasks("reasoning", 7, thinking=None,
                                              checkpoint=str(tmp_path / "artifacts" / "models" / "base-m")))
    rows = run_results(run_report(run), load_measurements([tmp_path / "artifacts" / "reports"]))["measurements"]
    reasoning = next(r for r in rows if r["measurement"] == "step by step")
    assert reasoning["before"]["correct"] == 7 and reasoning["change_points"] == 20.0


def _computed(report: dict[str, Any], math: str, created_at: str = "2026-12-24T10:00:00+00:00") -> dict[str, Any]:
    return {**report, "created_at": created_at, "environment": {"bf16_math": math, "cpu": "a CPU"}}


def test_a_base_computed_with_the_same_bf16_math_is_preferred(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ASBLE_RUNS_DIR", str(tmp_path / "artifacts" / "runs"))
    adapter = "artifacts/runs/run-012-z-lora/checkpoints/step_000000005"
    run = _run(tmp_path, "run-012-z-lora", best="step_000000005")
    reports = tmp_path / "artifacts" / "reports"
    _write(tmp_path, "run.json", _computed(_tasks("direct", 6, adapter=adapter), "native"))
    _write(tmp_path, "base_fp32.json", _computed(_tasks("direct", 3), "fp32", "2026-12-25T10:00:00+00:00"))
    _write(tmp_path, "base_native.json", _computed(_tasks("direct", 4), "native"))
    [row] = run_results(run_report(run), load_measurements([reports]))["measurements"]
    assert row["before"]["correct"] == 4 and "note" not in row  # the same math, though measured earlier
    assert row["bf16_math"] == row["before_bf16_math"] == "native"
    (reports / "base_native.json").unlink()
    [row] = run_results(run_report(run), load_measurements([reports]))["measurements"]
    assert row["before"]["correct"] == 3 and row["before_bf16_math"] == "fp32"  # shown, with a note
    assert row["note"] == ("measured with native bf16 products, the model before with float32 blocks: part of the "
                           "change can come from that")
    assert dispatch(["train", "compare", "run-012-z-lora"]) == 0
    assert "run-012-z-lora, direct answers: measured with native bf16 products" in capsys.readouterr().out
    _write(tmp_path, "base_unrecorded.json", _tasks("direct", 5))  # made before reports recorded it: matches either
    [row] = run_results(run_report(run), load_measurements([reports]))["measurements"]
    assert row["before"]["correct"] == 5 and row["before_bf16_math"] is None and "note" not in row


def test_a_model_trained_from_scratch_is_compared_with_its_step_zero(tmp_path: Path) -> None:
    run = _run(tmp_path, "run-010-small", best="step_000000100", stage="pretraining")
    ckpt = "artifacts/runs/run-010-small/checkpoints/{}"
    plain = {"strategy": "greedy", "max_new_tokens": 48, "prompt": "Q: {question}\nA:"}
    for name, step, correct in (("final.json", "step_000000100", 60), ("start.json", "step_000000000", 1)):
        data = _tasks("direct", correct, 100, checkpoint=ckpt.format(step))
        data["report"], data["decoding"] = "verified-answer evaluation on synthetic tasks", plain
        _write(tmp_path, name, data)
    untrained = _tasks("direct", 2, 100, checkpoint="")
    untrained["report"], untrained["decoding"] = "verified-answer evaluation on synthetic tasks", plain
    _write(tmp_path, "untrained.json", untrained)
    [row] = run_results(run_report(run), load_measurements([tmp_path / "artifacts" / "reports"]))["measurements"]
    assert row["measurement"] == "task questions" and row["result"]["correct"] == 60
    assert row["before"]["correct"] == 1 and row["before_model"] == "step_000000000" and row["change_points"] == 59.0


def test_a_run_without_reports_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("ASBLE_RUNS_DIR", str(tmp_path / "artifacts" / "runs"))
    _run(tmp_path, "run-012-z-lora", best="step_000000003")
    assert dispatch(["train", "compare", "run-012-z-lora"]) == 0
    assert "no evaluation report names a checkpoint of this run" in capsys.readouterr().out


def test_reports_kept_in_a_folder_of_their_own_are_read(tmp_path: Path) -> None:
    adapter = "artifacts/runs/run-012-z-lora/checkpoints/step_000000005"
    run = _run(tmp_path, "run-012-z-lora", best="step_000000005")
    _write(tmp_path, "run12/run_direct.json", _tasks("direct", 8, adapter=adapter))
    _write(tmp_path, "run12-base/base_direct.json", _tasks("direct", 5))
    _write(tmp_path, "deeper/still/base_direct.json", _tasks("direct", 1))  # two levels down: not read
    [row] = run_results(run_report(run), load_measurements([tmp_path / "artifacts" / "reports"]))["measurements"]
    assert row["file"] == "run12/run_direct.json" and row["before_file"] == "run12-base/base_direct.json"
    assert row["result"]["correct"] == 8 and row["before"]["correct"] == 5 and row["change_points"] == 30.0


def test_a_result_on_an_int4_copy_is_a_line_of_its_own(tmp_path: Path) -> None:
    adapter = "artifacts/runs/run-013-q-lora/checkpoints/step_000000005"
    run = _run(tmp_path, "run-013-q-lora", best="step_000000005")
    copy: dict[str, Any] = {"checkpoint": "/scratch/copies/int4", "weights": "cc33",
            "quantization": {"method": "int4", "group_size": 128, "include_lm_head": False}}
    _write(tmp_path, "run_direct.json", _tasks("direct", 8, adapter=adapter))
    _write(tmp_path, "base_direct.json", _tasks("direct", 5))
    # Measured later on the int4 copy: it must not take the place of the full-precision result.
    _write(tmp_path, "run_direct_int4.json", {**_tasks("direct", 7, adapter=adapter, **copy),
                                              "created_at": "2026-12-25T10:00:00+00:00"})
    _write(tmp_path, "base_direct_int4.json", _tasks("direct", 6, **copy))
    rows = run_results(run_report(run), load_measurements([tmp_path / "artifacts" / "reports"]))["measurements"]
    assert [r["measurement"] for r in rows] == ["direct answers", "direct answers, int4 copy"]
    full, quantized = rows
    assert full["precision"] is None and full["result"]["correct"] == 8 and full["before"]["correct"] == 5
    assert quantized["precision"] == "int4" and quantized["result"]["correct"] == 7
    assert quantized["before"]["correct"] == 6 and quantized["before_file"] == "base_direct_int4.json"
    assert quantized["before_model"] == "int4" and quantized["change_points"] == 10.0
