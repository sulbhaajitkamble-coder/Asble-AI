"""The training approval gate: refuses by default, and every single condition is required."""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from foundation_model.core.errors import TrainingLockedError
from foundation_model.core.flags import SafetyFlags
from foundation_model.training.approval import (
    LOCKED_MESSAGE,
    GateDecision,
    GateEnvironment,
    Stage,
    TrainingRequest,
    begin_training_run,
    evaluate_gate,
    require_approval,
    required_statement,
    running_under_test_harness,
    training_runs_started,
)

NOW = datetime(2027, 1, 10, 12, 0, tzinfo=timezone.utc)
SHA = "a" * 64
RUN = "run-001"

ALL_ON = SafetyFlags(
    training_enabled=True,
    tokenizer_training_enabled=True,
    dataset_download_enabled=True,
    rl_enabled=True,
    distributed_training_enabled=True,
)
# A *hypothetical* environment used only to exercise the pure decision function.
IDEAL_ENV = GateEnvironment(flags=ALL_ON, under_test_harness=False, hard_lock=False, now=NOW)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def write_approval(path: Path, **changes) -> Path:  # type: ignore[no-untyped-def]
    record = {
        "format_version": 1,
        "approved": True,
        "approved_by": "Owner Name",
        "approved_at": _iso(NOW - timedelta(days=1)),
        "expires_at": _iso(NOW + timedelta(days=5)),
        "stage": "pretraining",
        "run_id": RUN,
        "config_sha256": SHA,
        "hardware_budget_acknowledged": True,
        "dataset_license_acknowledged": True,
        "statement": required_statement(RUN, "pretraining", SHA),
    }
    record.update(changes)
    path.write_text(yaml.safe_dump(record), encoding="utf-8")
    return path


def write_report(path: Path, **changes) -> Path:  # type: ignore[no-untyped-def]
    report = {"passed": True, "config_sha256": SHA, "run_id": RUN, "created_at": _iso(NOW - timedelta(hours=2))}
    report.update(changes)
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


@pytest.fixture
def complete_request(tmp_path: Path) -> TrainingRequest:
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("name: x\n", encoding="utf-8")
    return TrainingRequest(
        stage=Stage.PRETRAINING,
        run_id=RUN,
        config_sha256=SHA,
        readiness_problems=[],
        dataset_manifest=manifest,
        cli_approval_flag=True,
        cli_confirmed_run_id=RUN,
        approval_path=write_approval(tmp_path / "approval.yaml"),
        validation_report_path=write_report(tmp_path / "report.json"),
    )


def failed_names(decision: GateDecision) -> set[str]:
    return {c.name for c in decision.failed()}


def test_locked_message_text() -> None:
    assert LOCKED_MESSAGE == "TRAINING LOCKED: Explicit owner approval is required. No training has been started."


def test_default_request_is_refused() -> None:
    request = TrainingRequest(stage=Stage.PRETRAINING, run_id="", config_sha256="", readiness_problems=["template"],
                              dataset_manifest=None)
    decision = evaluate_gate(request)
    assert not decision.granted
    assert decision.report().startswith(LOCKED_MESSAGE)


def test_test_harness_is_detected() -> None:
    assert running_under_test_harness()


def test_pure_gate_grants_only_with_every_condition(complete_request: TrainingRequest) -> None:
    decision = evaluate_gate(complete_request, IDEAL_ENV)
    assert decision.granted, decision.report()


def test_real_environment_still_refuses_complete_request(complete_request: TrainingRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even with every file in place and the flag set, the test harness keeps training locked."""
    monkeypatch.setenv("TRAINING_ENABLED", "true")
    before = training_runs_started()
    with pytest.raises(TrainingLockedError) as info:
        begin_training_run(complete_request)
    assert str(info.value).startswith(LOCKED_MESSAGE)
    assert "not under a test harness" in str(info.value)
    with pytest.raises(TrainingLockedError):
        require_approval(complete_request)
    assert training_runs_started() == before == 0


def test_empty_decision_is_not_granted() -> None:
    assert not GateDecision(stage=Stage.SFT, run_id="x").granted


@pytest.mark.parametrize(
    "env_change,expected_failure",
    [
        ({"hard_lock": True}, "no hard lock"),
        ({"under_test_harness": True}, "not under a test harness"),
        ({"flags": dataclasses.replace(ALL_ON, training_enabled=False)}, "TRAINING_ENABLED=true"),
    ],
)
def test_environment_conditions(complete_request: TrainingRequest, env_change: dict, expected_failure: str) -> None:
    env = dataclasses.replace(IDEAL_ENV, **env_change)
    decision = evaluate_gate(complete_request, env)
    assert not decision.granted
    assert expected_failure in failed_names(decision)


def test_rl_stages_need_rl_flag(complete_request: TrainingRequest, tmp_path: Path) -> None:
    request = dataclasses.replace(
        complete_request,
        stage=Stage.PREFERENCE,
        approval_path=write_approval(tmp_path / "pref.yaml", stage="preference",
                                     statement=required_statement(RUN, "preference", SHA)),
    )
    assert evaluate_gate(request, IDEAL_ENV).granted
    env = dataclasses.replace(IDEAL_ENV, flags=dataclasses.replace(ALL_ON, rl_enabled=False))
    assert "RL_ENABLED=true" in failed_names(evaluate_gate(request, env))


def test_tokenizer_stage_uses_its_own_flag(complete_request: TrainingRequest, tmp_path: Path) -> None:
    request = dataclasses.replace(
        complete_request,
        stage=Stage.TOKENIZER,
        approval_path=write_approval(tmp_path / "tok.yaml", stage="tokenizer",
                                     statement=required_statement(RUN, "tokenizer", SHA)),
    )
    env = dataclasses.replace(IDEAL_ENV, flags=dataclasses.replace(ALL_ON, tokenizer_training_enabled=False))
    assert "TOKENIZER_TRAINING_ENABLED=true" in failed_names(evaluate_gate(request, env))


def test_distributed_requires_its_flag(complete_request: TrainingRequest) -> None:
    request = dataclasses.replace(complete_request, world_size=8)
    env = dataclasses.replace(IDEAL_ENV, flags=dataclasses.replace(ALL_ON, distributed_training_enabled=False))
    assert "DISTRIBUTED_TRAINING_ENABLED=true" in failed_names(evaluate_gate(request, env))


@pytest.mark.parametrize(
    "change,expected_failure",
    [
        ({"readiness_problems": ["this is a template configuration"]}, "dedicated, complete training configuration"),
        ({"dataset_manifest": Path("/nonexistent/manifest.yaml")}, "dataset manifest exists locally"),
        ({"dataset_manifest": None}, "dataset manifest exists locally"),
        ({"cli_approval_flag": False}, "command-line approval flag"),
        ({"cli_confirmed_run_id": None}, "run ID confirmed on the command line"),
        ({"cli_confirmed_run_id": "other-run"}, "run ID confirmed on the command line"),
        ({"approval_path": None}, "owner approval record"),
        ({"validation_report_path": None}, "pre-training validation report"),
        ({"config_sha256": "b" * 64}, "owner approval record"),
    ],
)
def test_request_conditions(complete_request: TrainingRequest, change: dict, expected_failure: str) -> None:
    decision = evaluate_gate(dataclasses.replace(complete_request, **change), IDEAL_ENV)
    assert not decision.granted
    assert expected_failure in failed_names(decision)


@pytest.mark.parametrize(
    "record_change",
    [
        {"approved": False},
        {"approved": "true"},  # a string is not approval
        {"approved_by": ""},
        {"stage": "sft"},
        {"run_id": "run-002"},
        {"config_sha256": "c" * 64},
        {"hardware_budget_acknowledged": False},
        {"dataset_license_acknowledged": False},
        {"statement": "I approve."},
        {"statement": required_statement(RUN, "pretraining", SHA).lower()},
        {"approved_at": _iso(NOW + timedelta(hours=1))},
        {"expires_at": _iso(NOW - timedelta(seconds=1))},
        {"approved_at": _iso(NOW - timedelta(days=40)), "expires_at": _iso(NOW + timedelta(days=1))},
        {"approved_at": "2027-01-09T12:00:00"},  # no timezone
        {"format_version": 2},
        {"extra_key": True},
    ],
)
def test_approval_record_conditions(complete_request: TrainingRequest, tmp_path: Path, record_change: dict) -> None:
    request = dataclasses.replace(complete_request, approval_path=write_approval(tmp_path / "bad.yaml", **record_change))
    decision = evaluate_gate(request, IDEAL_ENV)
    assert not decision.granted
    assert failed_names(decision) == {"owner approval record"}


def test_approval_template_never_approves(complete_request: TrainingRequest, tmp_path: Path) -> None:
    from foundation_model.training.approval import ApprovalRecord

    path = tmp_path / "template.yaml"
    path.write_text(yaml.safe_dump(ApprovalRecord.template(RUN, "pretraining", SHA)), encoding="utf-8")
    decision = evaluate_gate(dataclasses.replace(complete_request, approval_path=path), IDEAL_ENV)
    assert "owner approval record" in failed_names(decision)


@pytest.mark.parametrize(
    "report_change",
    [
        {"passed": False},
        {"passed": "true"},
        {"config_sha256": "d" * 64},
        {"run_id": "other"},
        {"created_at": _iso(NOW - timedelta(days=8))},
        {"created_at": _iso(NOW + timedelta(hours=1))},
        {"created_at": "not a date"},
    ],
)
def test_validation_report_conditions(complete_request: TrainingRequest, tmp_path: Path, report_change: dict) -> None:
    request = dataclasses.replace(complete_request, validation_report_path=write_report(tmp_path / "r.json", **report_change))
    decision = evaluate_gate(request, IDEAL_ENV)
    assert failed_names(decision) == {"pre-training validation report"}


def test_gate_is_pure(complete_request: TrainingRequest, tmp_path: Path) -> None:
    before = sorted(p.name for p in tmp_path.iterdir())
    for _ in range(3):
        evaluate_gate(complete_request, IDEAL_ENV)
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert training_runs_started() == 0
