"""One training run at a time: a trainer holds ``run.lock`` while it trains, and no run starts
while another one is active.  Nothing here trains: the trainer test replaces the approval gate
and the run itself with stubs, and every test looks only at its own temporary folders (never at
the repository's real runs)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from foundation_model.core.errors import TrainingLockedError
from foundation_model.training import run_lock
from foundation_model.training.run_lock import (
    ACTIVE_SECONDS,
    ENDED_FILE,
    LOCK_FILE,
    RunActiveError,
    active_runs,
    find_run_dirs,
    hold_run_lock,
    holder_alive,
    refuse_if_active,
    run_activity,
)

LINUX = sys.platform.startswith("linux")


@pytest.fixture(autouse=True)
def _only_this_tests_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ASBLE_RUNS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_lock, "__file__", str(tmp_path / "repo" / "src" / "foundation_model" / "training" / "x.py"))


def _hold(run_dir: Path, run_id: str | None = None):  # type: ignore[no-untyped-def]
    return hold_run_lock(run_dir, run_id=run_id or run_dir.name, config_sha256="a" * 64)


# ------------------------------------------------------------------------------ the lock itself
def test_a_run_holds_its_lock_while_it_trains_and_then_releases_it(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    run = runs / "run-a"
    with _hold(run) as record:
        lock = json.loads((run / LOCK_FILE).read_text())
        assert lock == record and lock["pid"] == os.getpid() and lock["run_id"] == "run-a"
        assert lock["config_sha256"] == "a" * 64 and lock["host"] == socket.gethostname()
        assert (lock["process_start"] is not None) is LINUX
        assert holder_alive(lock) is True
        activity = run_activity(run)
        assert activity is not None and activity["run_id"] == "run-a" and str(os.getpid()) in activity["because"]
        assert find_run_dirs([runs]) == [run]  # found by its lock alone, before it logs anything
    assert not (run / LOCK_FILE).exists() and run_activity(run) is None
    ended = json.loads((run / ENDED_FILE).read_text())
    assert ended["pid"] == os.getpid() and ended["ended_at"] and ended["run_id"] == "run-a"


def test_the_lock_is_released_when_the_run_fails(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "run-a"
    with pytest.raises(RuntimeError, match="the run failed"), _hold(run):
        raise RuntimeError("the run failed")
    assert not (run / LOCK_FILE).exists() and (run / ENDED_FILE).is_file() and run_activity(run) is None


# ------------------------------------------------------------------------------ one at a time
def test_no_second_run_starts_while_one_is_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    with _hold(runs / "run-a"):
        with pytest.raises(RunActiveError) as refused, _hold(runs / "run-b"):
            pytest.fail("a second run started")
        message = str(refused.value)
        assert message.startswith("TRAINING REFUSED: another training run is active: run-a (process")
        assert "One training run at a time." in message and message.endswith("No training has been started.")
        assert isinstance(refused.value, TrainingLockedError)  # `fm train run` exits with 3, as for any refusal
        assert not (runs / "run-b").exists()  # nothing was created for it
        with pytest.raises(RunActiveError, match="run run-a is already training"):
            refuse_if_active(runs / "run-a")  # nor can the same run start twice
        elsewhere = tmp_path / "elsewhere" / "run-c"
        with pytest.raises(RunActiveError, match="run-a"):
            refuse_if_active(elsewhere, search=[runs])  # a run kept in another folder is found too
        monkeypatch.setenv("ASBLE_RUNS_DIR", str(runs))
        with pytest.raises(RunActiveError, match="run-a"):
            refuse_if_active(elsewhere)
    with _hold(runs / "run-b"):  # once run-a has ended
        assert [a["run_id"] for a in active_runs(find_run_dirs([runs]))] == ["run-b"]


def test_a_lock_taken_by_another_process_at_the_same_moment_is_respected(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / "runs" / "run-a"
    run.mkdir(parents=True)
    held = {"run_id": "run-a", "pid": os.getpid(), "process_start": run_lock._process_start(os.getpid()),
            "host": socket.gethostname(), "acquired_at": "2026-12-24T00:00:00+00:00"}
    (run / LOCK_FILE).write_text(json.dumps(held))
    monkeypatch.setattr(run_lock, "refuse_if_active", lambda *args, **kwargs: None)  # it took it after the check
    with pytest.raises(RunActiveError, match="started by another process at the same time"), _hold(run):
        pytest.fail("the run started")
    assert json.loads((run / LOCK_FILE).read_text()) == held  # left alone


# ------------------------------------------------------------------------------ stale and unknown locks
def test_a_lock_whose_process_has_exited_is_stale(tmp_path: Path) -> None:
    exited = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True,
                            check=True)
    run = tmp_path / "runs" / "run-a"
    run.mkdir(parents=True)
    stale = {"run_id": "run-a", "pid": int(exited.stdout), "host": socket.gethostname(),
             "acquired_at": "2026-12-24T00:00:00+00:00"}
    (run / LOCK_FILE).write_text(json.dumps(stale))
    assert holder_alive(stale) is False and run_activity(run) is None
    with _hold(run) as record:  # replaced by this process's lock
        assert json.loads((run / LOCK_FILE).read_text())["pid"] == record["pid"] == os.getpid()


def test_what_the_holder_check_can_and_cannot_tell() -> None:
    mine = {"pid": os.getpid(), "host": socket.gethostname(), "process_start": run_lock._process_start(os.getpid())}
    assert holder_alive(mine) is True
    assert holder_alive({**mine, "process_start": None}) is True
    if LINUX:
        assert holder_alive({**mine, "process_start": "1"}) is False  # the id now belongs to another process
    assert holder_alive({**mine, "host": "another-computer"}) is None  # cannot be checked from here
    assert holder_alive({**mine, "pid": "not a number"}) is None
    assert holder_alive({**mine, "pid": 0}) is False


def test_an_unreadable_lock_counts_as_active_and_says_how_to_clear_it(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    (runs / "run-a").mkdir(parents=True)
    (runs / "run-a" / LOCK_FILE).write_text("not json")
    activity = run_activity(runs / "run-a")
    assert activity is not None and "cannot be read" in activity["because"]
    with pytest.raises(RunActiveError) as refused, _hold(runs / "run-b"):
        pytest.fail("the run started")
    assert f"delete {runs / 'run-a' / LOCK_FILE}" in str(refused.value)


# ------------------------------------------------------------------------------ runs from before locks
def test_a_run_started_before_locks_counts_while_its_metrics_change(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    old_run = runs / "run-old"
    old_run.mkdir(parents=True)
    metrics = old_run / "metrics.jsonl"
    metrics.write_text('{"step": 1}\n')
    activity = run_activity(old_run)
    assert activity is not None and activity["lock"] is None and "before run locks existed" in activity["because"]
    with pytest.raises(RunActiveError) as refused, _hold(runs / "run-new"):
        pytest.fail("the run started")
    assert "run-old" in str(refused.value) and "training_summary.json" in str(refused.value)
    quiet = time.time() - ACTIVE_SECONDS - 5
    os.utime(metrics, (quiet, quiet))
    assert run_activity(old_run) is None  # its metrics stopped changing ten minutes ago
    os.utime(metrics, None)
    (old_run / "training_summary.json").write_text("{}")
    assert run_activity(old_run) is None  # it finished
    (old_run / "training_summary.json").unlink()
    (old_run / ENDED_FILE).write_text("{}")
    assert run_activity(old_run) is None  # a trainer with run locks ran it, and it has ended


# ------------------------------------------------------------------------------ the trainer and the commands
def test_the_trainer_refuses_before_the_gate_and_holds_the_lock_while_it_runs(tmp_path: Path,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from foundation_model.training import trainer as trainer_module
    from foundation_model.training.approval import Stage, TrainingRequest, training_runs_started
    from foundation_model.training.config import TrainingConfig

    run = tmp_path / "runs" / "unit-lock"
    config = TrainingConfig.from_dict({
        "template": False, "run_id": "unit-lock", "stage": "pretraining", "model": "debug", "output_dir": str(run),
        "max_steps": 1, "seq_len": 16, "micro_batch_size": 1, "gradient_accumulation_steps": 1, "precision": "fp32",
        "hardware_budget": {"device_type": "cpu", "max_devices": 1, "max_wall_clock_hours": 1, "max_device_hours": 1,
                            "max_cost_usd": 0},
        "data": {"train_manifest": str(tmp_path / "train.manifest.yaml"), "format": "jsonl"}})
    request = TrainingRequest(stage=Stage(config.stage), run_id=config.run_id, config_sha256=config.sha256(),
                              readiness_problems=[], dataset_manifest=None)
    gate: list[str] = []
    monkeypatch.setattr(trainer_module, "begin_training_run", lambda req: gate.append(req.run_id))
    seen: dict[str, object] = {}

    def stub_run(self: object) -> str:  # stands in for the training loop: nothing is trained
        seen["lock"] = json.loads((run / LOCK_FILE).read_text())
        return "summary"

    monkeypatch.setattr(trainer_module.Trainer, "_run_approved", stub_run)
    with _hold(tmp_path / "runs" / "another-run"):
        with pytest.raises(RunActiveError, match="another-run"):
            trainer_module.Trainer(config, request).run()
    assert gate == [] and not run.exists()  # refused before the gate counted a run, and nothing was written
    assert trainer_module.Trainer(config, request).run() == "summary"
    lock = seen["lock"]
    assert isinstance(lock, dict) and lock["run_id"] == "unit-lock" and lock["config_sha256"] == config.sha256()
    assert gate == ["unit-lock"] and not (run / LOCK_FILE).exists() and (run / ENDED_FILE).is_file()
    assert training_runs_started() == 0  # the real gate never counted a run


def test_train_status_shows_active_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    from foundation_model.cli import main as fm_main
    from foundation_model.services.training_status import run_report, training_status

    runs = tmp_path / "runs"
    monkeypatch.setenv("ASBLE_RUNS_DIR", str(runs))
    assert fm_main(["train", "status"]) == 0
    assert "active runs" in capsys.readouterr().out
    with _hold(runs / "run-a"):
        assert fm_main(["train", "status"]) == 0
        out = capsys.readouterr().out
        assert "run-a" in out and str(os.getpid()) in out and "No training has been started." in out
        report = run_report(runs / "run-a")
        assert report["state"] == "active" and str(os.getpid()) in report["active_because"]
        assert training_status()["active_runs"] == ["run-a"]
    (runs / "run-a" / "training_summary.json").write_text(json.dumps({"steps_completed": 1}))
    assert run_report(runs / "run-a")["state"] == "finished" and training_status()["active_runs"] == []
