"""Every training command refuses and says so; validation and templates never train."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from foundation_model.cli import main
from foundation_model.core.errors import ConfigError
from foundation_model.training.approval import LOCKED_MESSAGE, training_runs_started
from foundation_model.training.cli import EXIT_LOCKED
from foundation_model.training.config import TrainingConfig, load_training_config


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "run"],
        ["train", "run", "--config", "pretraining"],
        ["train", "run", "--config", "sft", "--i-approve-training", "--confirm-run-id", "x"],
        ["train", "run", "--config", "preference"],
        ["train", "run", "--config", "does-not-exist"],
        ["tokenizer", "train"],
        ["tokenizer", "train", "--config", "tokenizer", "--i-approve-training"],
        ["train", "run", "--config", "tokenizer"],
    ],
)
def test_training_commands_are_locked(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    code = main(argv)
    out = capsys.readouterr().out
    assert code == EXIT_LOCKED
    assert LOCKED_MESSAGE in out
    assert training_runs_started() == 0


def test_status_reports_all_flags_false(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train", "status"]) == 0
    out = capsys.readouterr().out
    for flag in ("TRAINING_ENABLED", "TOKENIZER_TRAINING_ENABLED", "DATASET_DOWNLOAD_ENABLED", "RL_ENABLED",
                 "DISTRIBUTED_TRAINING_ENABLED"):
        assert f"{flag}" in out
    assert "true" not in out.replace("training runs", "")
    assert "No training has been started." in out


def test_stages_listing(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train", "stages"]) == 0
    out = capsys.readouterr().out
    assert "INTERFACE ONLY" in out and "PARTIALLY IMPLEMENTED" in out and "NOT EXECUTED" in out


def test_templates_are_not_ready() -> None:
    for name in ("pretraining", "sft", "preference", "tokenizer"):
        config = load_training_config(name)
        assert config.template
        assert any("template" in p for p in config.readiness_problems())


def test_validate_template_fails_without_training(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "report.json"
    code = main(["train", "validate", "--config", "pretraining", "--out", str(out_file)])
    assert code == 1
    report = json.loads(out_file.read_text())
    assert report["passed"] is False
    assert report["config_sha256"] == load_training_config("pretraining").sha256()
    assert "no training was started" in capsys.readouterr().out


def test_approval_template_is_not_approving(tmp_path: Path) -> None:
    out_file = tmp_path / "approval.yaml"
    assert main(["train", "approval-template", "--config", "pretraining", "--out", str(out_file)]) == 0
    record = yaml.safe_load(out_file.read_text())
    assert record["approved"] is False
    assert record["statement"] == ""
    # refuses to overwrite
    assert main(["train", "approval-template", "--config", "pretraining", "--out", str(out_file)]) == 1


def test_structural_validation_of_training_config() -> None:
    with pytest.raises(ConfigError, match=r"needs data\.format"):
        TrainingConfig.from_dict({"stage": "sft", "data": {"format": "packed"}})
    with pytest.raises(ConfigError, match="micro_batch_size"):
        TrainingConfig.from_dict({"micro_batch_size": 0})
    with pytest.raises(ConfigError, match="unknown key"):
        TrainingConfig.from_dict({"unknown_key": 1})
    # there is no switch that skips the dataset licence review: such a key is an error, not ignored
    with pytest.raises(ConfigError, match="unknown key"):
        TrainingConfig.from_dict({"data": {"require_license_review": False}})


def test_complete_config_has_no_readiness_problems(tmp_path: Path) -> None:
    manifest = tmp_path / "m.yaml"
    manifest.write_text("name: x\n")
    config = TrainingConfig.from_dict({
        "template": False, "run_id": "r1", "stage": "pretraining", "output_dir": str(tmp_path / "out"), "max_steps": 10,
        "hardware_budget": {"device_type": "cpu", "max_devices": 1, "max_wall_clock_hours": 1, "max_device_hours": 1,
                            "max_cost_usd": 0, "local_hardware": True},
        "data": {"train_manifest": str(manifest), "format": "packed"},
    })
    assert config.readiness_problems() == []
    # ...and the gate still refuses it in this process.
    from foundation_model.training.approval import Stage, TrainingRequest, evaluate_gate

    decision = evaluate_gate(TrainingRequest(Stage.PRETRAINING, "r1", config.sha256(), [], manifest))
    assert not decision.granted
