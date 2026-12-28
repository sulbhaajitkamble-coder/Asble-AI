"""fm eval gate: rules over saved reports, comparability, and the gate files shipped for Runs 3 to 5."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from foundation_model.cli import main
from foundation_model.core.errors import ConfigError
from foundation_model.evaluation.gate import load_gate, release_problems, render, run_gate, verdict_path

ROOT = Path(__file__).resolve().parents[2]


def _tasks(correct: int, n: int = 750, **changes: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "report": "verified-answer evaluation on synthetic tasks (chat, direct mode)",
        "model": {"name": "m", "checkpoint": "models/m", "weights_sha256": "a" * 64, "dtype": "bfloat16",
                  "quantization": None},
        "test_file": {"path": "test.jsonl", "sha256": "b" * 64, "records_used": n, "limit_per_task": n // 15},
        "decoding": {"strategy": "greedy", "mode": "direct", "instruction": "Reply with only the final answer.",
                     "system_prompt": "You are Asble."},
        "generation": {"max_new_tokens": 48},
        "environment": {"bf16_math": "native"},
        "thinking": "none",
        "overall": {"n": n, "correct": correct},
        "tasks": {"addition": {"n": 50, "correct": min(correct, 50)}},
    }
    for path, value in changes.items():
        *parents, key = path.split("__")
        target = report
        for parent in parents:
            target = target[parent]
        if value is None and key in target:
            del target[key]
        else:
            target[key] = value
    return report


def _replies(nll: float) -> dict[str, Any]:
    return {"report": "likelihood of recorded assistant replies (teacher forcing)",
            "model": {"name": "m", "checkpoint": "models/m", "dtype": "bfloat16", "quantization": None},
            "records_file": {"path": "heldout.jsonl", "sha256": "c" * 64}, "records": 29, "reply_tokens": 5504,
            "environment": {"bf16_math": "native"}, "nll_per_token": nll}


def _plain(correct: int) -> dict[str, Any]:
    return {"report": "chat checks: greedy replies to fixed questions, each in a fresh conversation",
            "model": {"name": "m", "checkpoint": "models/m", "quantization": None}, "system_prompt": "You are Asble.",
            "thinking": "none", "environment": {"bf16_math": "native"},
            "plain_arithmetic_test": {"test_file": {"sha256": "b" * 64}, "per_task": 25,
                                      "scoring": "plain_reply_answer, then the task's verifier",
                                      "generation": {"max_new_tokens": 320},
                                      "overall": {"n": 100, "correct": correct},
                                      "tasks": {"addition": {"n": 25, "correct": min(correct, 25)}}}}


def _write(tmp_path: Path, name: str, report: dict[str, Any]) -> str:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({**report, "created_at": f"measurement {name}"}), encoding="utf-8")  # one file each
    return str(path)


def _gate(tmp_path: Path, checks: list[dict[str, Any]], name: str = "gate") -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump({"name": "unit gate", "rules_from": "the unit test", "checks": checks}),
                    encoding="utf-8")
    return path


def _one(tmp_path: Path, check: dict[str, Any]) -> Any:
    return run_gate(load_gate(_gate(tmp_path, [{"name": "the check", **check}]))).results[0]


def test_a_gate_whose_rules_all_hold_passes_and_records_the_reports_it_read(tmp_path: Path,
                                                                            capsys: pytest.CaptureFixture[str]):
    gate = _gate(tmp_path, [
        {"name": "direct", "kind": "tasks", "rule": "higher",
         "candidate": _write(tmp_path, "new", _tasks(618)), "baseline": _write(tmp_path, "old", _tasks(552))},
        {"name": "addition only", "kind": "tasks", "rule": "not_lower", "task": "addition",
         "candidate": str(tmp_path / "new.json"), "baseline": str(tmp_path / "old.json")},
        {"name": "drift", "kind": "replies", "rule": {"rise_at_most": 0.05},
         "candidate": _write(tmp_path, "d_new", _replies(0.21689)), "baseline": _write(tmp_path, "d_old", _replies(0.21272))},
        {"name": "claims", "kind": "count", "rule": "fewer", "candidate": 2, "baseline": 4,
         "counted_by": "a reader of every reply (the report)"},
        {"name": "plain", "kind": "plain_arithmetic", "rule": "not_lower",
         "candidate": _write(tmp_path, "p_new", _plain(97)), "baseline": _write(tmp_path, "p_old", _plain(96))},
    ])
    out = tmp_path / "verdict.json"
    assert main(["eval", "gate", str(gate), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "PASS  direct: 82.4% (618/750) against 73.6% (552/750) (+8.8 points); rule: higher" in text
    assert "PASS  addition only (addition): 100.0% (50/50) against 100.0% (50/50) (+0.0 points)" in text
    assert "PASS  drift: 0.21689 against 0.21272 nats per token (+2.0%); rule: at most 5% above" in text
    assert "PASS  claims: 2 against 4 (-2); rule: fewer" in text and "a person's count" in text
    assert "PASS  plain: 97.0% (97/100) against 96.0% (96/100) (+1.0 points); rule: not lower" in text
    assert f"\n\nPASS: all 5 checks hold.\nWrote {out}\n" in text
    verdict = json.loads(out.read_text(encoding="utf-8"))
    assert verdict["passed"] is True and verdict["failed"] == [] and len(verdict["gate_sha256"]) == 64
    assert verdict["checks"][0]["files"]["candidate"]["path"] == str(tmp_path / "new.json")
    assert len(verdict["checks"][0]["files"]["baseline"]["sha256"]) == 64
    assert verdict["checks"][3]["counted_by"] == "a reader of every reply (the report)"
    # The verdict is never overwritten unasked.
    assert main(["eval", "gate", str(gate), "--out", str(out)]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err


@pytest.mark.parametrize(("kind", "rule", "ours", "theirs", "passes"), [
    ("tasks", "higher", 552, 552, False),
    ("tasks", "higher", 553, 552, True),
    ("tasks", "not_lower", 552, 552, True),
    ("tasks", "not_lower", 551, 552, False),
    ("tasks", {"drop_at_most": 0.02}, 515, 530, True),  # exactly 2 points below
    ("tasks", {"drop_at_most": 0.02}, 514, 530, False),
    ("replies", {"rise_at_most": 0.05}, 0.42, 0.4, True),  # exactly 5% above
    ("replies", {"rise_at_most": 0.05}, 0.4201, 0.4, False),
    ("replies", "not_higher", 0.4, 0.4, True),
    ("replies", "not_higher", 0.40001, 0.4, False),
    ("count", "fewer", 5, 5, False),
    ("count", "fewer", 4, 5, True),
    ("count", "not_more", 5, 5, True),
    ("count", "not_more", 6, 5, False),
])
def test_each_rule_holds_exactly_at_its_bound(tmp_path: Path, kind: str, rule: Any, ours: Any, theirs: Any,
                                              passes: bool):
    if kind == "count":
        check = {"kind": kind, "rule": rule, "candidate": ours, "baseline": theirs, "counted_by": "a reader"}
    else:
        make = _tasks if kind == "tasks" else _replies
        check = {"kind": kind, "rule": rule, "candidate": _write(tmp_path, "new", make(ours)),
                 "baseline": _write(tmp_path, "old", make(theirs))}
    result = _one(tmp_path, check)
    assert result.passed is passes and not result.problems


def test_reports_measured_differently_are_not_compared_unless_the_gate_says_why(tmp_path: Path):
    new = _write(tmp_path, "new", _tasks(700, test_file__sha256="d" * 64, model__quantization={"precision": "int4"}))
    old = _write(tmp_path, "old", _tasks(552))
    result = _one(tmp_path, {"kind": "tasks", "rule": "higher", "candidate": new, "baseline": old})
    assert not result.passed and result.candidate  # the values are shown, the comparison is refused
    assert f"not comparable: test file differs: {'d' * 57}... against {'b' * 57}..." in result.problems
    assert 'not comparable: precision differs: {"precision": "int4"} against none' in result.problems
    allowed = _one(tmp_path, {"kind": "tasks", "rule": "higher", "candidate": new, "baseline": old,
                              "allow_different": {"test file": "the same questions, written again with ids",
                                                  "precision": "the release ships the int4 copy"}})
    assert allowed.passed and not allowed.problems
    assert any(note.endswith("allowed: the release ships the int4 copy") for note in allowed.notes)
    # A setting only one report records is a note, not a refusal (older reports lack newer fields).
    older = _write(tmp_path, "older", _tasks(552, thinking=None, environment__bf16_math=None))
    noted = _one(tmp_path, {"kind": "tasks", "rule": "higher", "candidate": _write(tmp_path, "same", _tasks(600)),
                            "baseline": older})
    assert noted.passed and not noted.problems
    assert "thinking: not recorded in the baseline's report" in noted.notes
    assert "bf16 math: not recorded in the baseline's report" in noted.notes


def test_missing_wrong_or_identical_reports_block(tmp_path: Path):
    old = _write(tmp_path, "old", _tasks(552))
    missing = _one(tmp_path, {"kind": "tasks", "rule": "higher", "candidate": str(tmp_path / "nope.json"),
                              "baseline": old})
    assert not missing.passed and missing.problems == [f"report not found: {tmp_path / 'nope.json'}"]
    drift = _write(tmp_path, "drift", _replies(0.4))
    wrong = _one(tmp_path, {"kind": "tasks", "rule": "higher", "candidate": drift, "baseline": old})
    assert not wrong.passed and wrong.problems == [f"{drift} is not a report of fm eval tasks"]
    same = _one(tmp_path, {"kind": "tasks", "rule": "not_lower", "candidate": old, "baseline": old})
    assert not same.passed and same.problems == ["the candidate and the baseline are the same report"]
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    broken = _one(tmp_path, {"kind": "tasks", "rule": "higher", "candidate": str(tmp_path / "broken.json"),
                             "baseline": old})
    assert not broken.passed and "cannot be read as JSON" in broken.problems[0]
    no_task = _one(tmp_path, {"kind": "tasks", "rule": "higher", "task": "sorting",
                              "candidate": _write(tmp_path, "new", _tasks(600)), "baseline": old})
    assert not no_task.passed and no_task.problems == ["candidate: no result at tasks.sorting",
                                                       "baseline: no result at tasks.sorting"]


def test_a_blocked_gate_exits_1_and_names_the_failed_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    gate = _gate(tmp_path, [
        {"name": "direct", "kind": "tasks", "rule": "higher",
         "candidate": _write(tmp_path, "new", _tasks(552)), "baseline": _write(tmp_path, "old", _tasks(552))},
        {"name": "claims", "kind": "count", "rule": "fewer", "candidate": 1, "baseline": 4, "counted_by": "a reader"},
    ])
    assert main(["eval", "gate", str(gate)]) == 1
    text = capsys.readouterr().out
    assert "FAIL  direct: 73.6% (552/750) against 73.6% (552/750) (+0.0 points); rule: higher" in text
    assert text.rstrip().endswith("BLOCKED: 1 of 2 checks failed: direct.")
    assert render(run_gate(load_gate(gate))).count("FAIL") == 1


@pytest.mark.parametrize(("check", "message"), [
    ({"kind": "speed", "rule": "higher", "candidate": "a", "baseline": "b"}, "kind must be one of"),
    ({"kind": "tasks", "rule": "fewer", "candidate": "a", "baseline": "b"}, "the rule of a tasks check must be"),
    ({"kind": "tasks", "rule": {"drop_at_most": 2}, "candidate": "a", "baseline": "b"}, "drop_at_most: X (0 <= X < 1)"),
    ({"kind": "replies", "rule": {"rise_at_most": True}, "candidate": "a", "baseline": "b"}, "rise_at_most: X"),
    ({"kind": "tasks", "rule": "higher", "candidate": "", "baseline": "b"}, "candidate must be the path"),
    ({"kind": "count", "rule": "fewer", "candidate": 2, "baseline": 4}, "a count needs counted_by"),
    ({"kind": "count", "rule": "fewer", "candidate": 2.5, "baseline": 4, "counted_by": "x"}, "must be a count"),
    ({"kind": "count", "rule": "fewer", "candidate": True, "baseline": 4, "counted_by": "x"}, "must be a count"),
    ({"kind": "replies", "rule": "not_higher", "task": "addition", "candidate": "a", "baseline": "b"}, "task names"),
    ({"kind": "tasks", "rule": "higher", "candidate": "a", "baseline": "b",
      "allow_different": {"colour": "why"}}, "unknown settings ['colour']"),
    ({"kind": "tasks", "rule": "higher", "candidate": "a", "baseline": "b",
      "allow_different": {"test file": ""}}, "the reason its difference is acceptable"),
])
def test_a_malformed_check_is_refused_before_anything_is_read(tmp_path: Path, check: dict[str, Any], message: str):
    with pytest.raises(ConfigError, match=re.escape(message)):
        load_gate(_gate(tmp_path, [{"name": "c", **check}]))


def test_a_gate_needs_a_name_checks_and_unique_check_names(tmp_path: Path):
    path = tmp_path / "g.yaml"
    for data, message in (({"checks": [{}]}, "needs a name"), ({"name": "g", "checks": []}, "a list of checks"),
                          ("- not a mapping", "needs a name")):
        path.write_text(yaml.safe_dump(data) if isinstance(data, dict) else data, encoding="utf-8")
        with pytest.raises(ConfigError, match=message):
            load_gate(path)
    count = {"kind": "count", "rule": "fewer", "candidate": 1, "baseline": 2, "counted_by": "x"}
    with pytest.raises(ConfigError, match="used twice: c"):
        load_gate(_gate(tmp_path, [{"name": "c", **count}, {"name": "c", **count}]))
    assert main(["eval", "gate", str(tmp_path / "absent.yaml")]) == 1


def test_the_shipped_gates_load_and_name_the_plans_their_rules_come_from():
    gates = sorted((ROOT / "configs" / "evaluation" / "gates").glob("*.yaml"))
    assert [g.name for g in gates] == ["run-003.yaml", "run-004.yaml", "run-005.yaml"]
    for path in gates:
        gate = load_gate(path)
        plan = gate.rules_from.split(" ")[0]
        assert (ROOT / plan).is_file(), plan
        for check in gate.checks:
            if check.kind != "count":
                assert str(check.candidate).startswith("artifacts/reports/")
                assert str(check.baseline).startswith("artifacts/reports/")
        # Every gate holds a person's count, and says who counted and where it is written down.
        assert any(check.kind == "count" and "docs/RUN_00" in check.counted_by for check in gate.checks)


def test_a_release_needs_a_saved_verdict_that_passed_from_the_gate_as_it_is_now(tmp_path: Path):
    count = {"name": "claims", "kind": "count", "rule": "fewer", "candidate": 1, "baseline": 2, "counted_by": "x"}
    gate = _gate(tmp_path, [count], name="run-009")
    assert release_problems("run-009.yaml", tmp_path) == [
        "no saved verdict of run-009.yaml (docs/evidence/gates/run-009.json is missing or unreadable)"]
    assert release_problems("run-010.yaml", tmp_path) == ["the gate file run-010.yaml does not exist"]
    verdict = verdict_path("run-009.yaml", tmp_path)
    assert main(["eval", "gate", str(gate), "--out", str(verdict)]) == 0  # --out makes the folder
    assert release_problems("run-009.yaml", tmp_path) == []
    gate.write_text(gate.read_text(encoding="utf-8") + "# edited after the verdict\n", encoding="utf-8")
    assert release_problems("run-009.yaml", tmp_path) == [
        "run-009.yaml changed after its verdict was saved; run the gate again"]
    _gate(tmp_path, [{**count, "candidate": 2}], name="run-009")
    assert main(["eval", "gate", str(gate), "--out", str(verdict), "--force"]) == 1
    assert release_problems("run-009.yaml", tmp_path) == [
        "run-009.yaml did not pass: 1 check(s) failed (claims)"]
    verdict.write_text("[]", encoding="utf-8")
    assert release_problems("run-009.yaml", tmp_path) == [
        "docs/evidence/gates/run-009.json is not a saved gate verdict"]


def test_the_saved_verdicts_of_runs_3_to_5_are_the_decisions_their_reports_recorded():
    gates = "configs/evaluation/gates"
    assert release_problems(f"{gates}/run-005.yaml", ROOT) == []
    assert release_problems(f"{gates}/run-003.yaml", ROOT) == [
        f"{gates}/run-003.yaml did not pass: 1 check(s) failed (replies with false claims about itself)"]
    run_4 = release_problems(f"{gates}/run-004.yaml", ROOT)
    assert len(run_4) == 1 and "3 check(s) failed (drift on replay set 1, drift on replay set 2" in run_4[0]
    saved = json.loads((ROOT / "docs" / "evidence" / "gates" / "run-005.json").read_text(encoding="utf-8"))
    assert [check["candidate"] for check in saved["checks"][:2]] == ["82.4% (618/750)", "97.5% (117/120)"]
    assert all(len(check["files"]["candidate"]["sha256"]) == 64 for check in saved["checks"] if check["kind"] != "count")
