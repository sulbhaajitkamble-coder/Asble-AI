"""Training infrastructure that runs WITHOUT training: health checks, stop control, checkpoint
roles and tools, data mixing, config validation and the no-update preflight.

Nothing here updates weights: no optimizer ``step()`` runs (``tests/conftest.py`` makes it
raise), and the conftest asserts at the end that no training run was started.
"""

from __future__ import annotations

import json
import math
import os
import signal
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.cli import main as fm_main  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import CheckpointError, ConfigError, DatasetError  # noqa: E402
from foundation_model.data.synthetic import build_dataset  # noqa: E402
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer  # noqa: E402
from foundation_model.training import cli as train_cli  # noqa: E402
from foundation_model.training.approval import training_runs_started  # noqa: E402
from foundation_model.training.checkpoint_manager import (  # noqa: E402
    compare_checkpoints,
    export_checkpoint,
    list_checkpoints,
    validate_checkpoint,
)
from foundation_model.training.checkpointing import (  # noqa: E402
    TrainingProgress,
    checkpoint_for_role,
    mark_checkpoint,
    protected_checkpoints,
    roles_of,
    save_training_checkpoint,
)
from foundation_model.training.config import MixtureComponent, MonitorConfig, TrainingConfig  # noqa: E402
from foundation_model.training.control import (  # noqa: E402
    STOP_FILE,
    StopController,
    pending_stop_request,
    request_stop,
)
from foundation_model.training.data import batches, buffer_shuffle, interleave_by_weight  # noqa: E402
from foundation_model.training.monitor import (  # noqa: E402
    HealthMonitor,
    ThroughputMeter,
    append_jsonl,
    read_jsonl,
    summarize_metrics,
)
from foundation_model.training.trainer import preflight  # noqa: E402
from foundation_model.training.validation import validate_training_config  # noqa: E402


# --------------------------------------------------------------------------- health monitor
def test_health_monitor_flags_non_finite_values_and_gradient_extremes():
    monitor = HealthMonitor(MonitorConfig(grad_norm_explode=10.0, grad_norm_vanish=1e-6, stop_after_explosions=2))
    assert [w.kind for w in monitor.check_step(1, math.nan, 1.0)] == ["non_finite_loss"]
    assert [w.kind for w in monitor.check_step(2, 1.0, math.inf)] == ["non_finite_gradient"]
    assert monitor.check_step(3, 1.0, 1.0) == []
    assert [w.kind for w in monitor.check_step(4, 1.0, 50.0)] == ["exploding_gradient"]
    assert not monitor.should_stop_for_explosions
    monitor.check_step(5, 1.0, 60.0)
    assert monitor.should_stop_for_explosions  # two in a row
    monitor.check_step(6, 1.0, 1.0)
    assert not monitor.should_stop_for_explosions  # a normal step resets the count
    assert [w.kind for w in monitor.check_step(7, 1.0, 1e-9)] == ["vanishing_gradient"]
    assert monitor.counts["exploding_gradient"] == 2 and monitor.counts["non_finite_loss"] == 1
    assert monitor.check_step(8, 1.0, 50.0)[0].to_dict()["threshold"] == 10.0


def test_loss_spikes_are_flagged_only_after_warmup_with_a_full_window():
    monitor = HealthMonitor(MonitorConfig(loss_spike_factor=2.0, loss_window=5), warmup_steps=6)
    for step in range(1, 6):
        assert monitor.check_step(step, 1.0, None) == []
    assert monitor.check_step(6, 5.0, None) == []  # still in warmup
    assert [w.kind for w in monitor.check_step(7, 5.0, None)] == ["loss_spike"]
    assert monitor.check_step(8, 1.5, None) == []


def test_throughput_meter_and_metrics_summary(tmp_path: Path):
    meter = ThroughputMeter()
    meter.add(1000)
    assert meter.window_rate() > 0 and meter.overall_rate() > 0
    assert meter.window_tokens == 0 and meter.total_tokens == 1000
    for step in (10, 20, 30):
        append_jsonl(tmp_path / "metrics.jsonl", {"step": step, "loss": 4.0 - step / 10, "lr": 1e-3,
                                                  "grad_norm": 0.5, "tokens_seen": step * 100, "rss_gib": 0.5})
    append_jsonl(tmp_path / "metrics.jsonl", {"step": 20, "eval_loss": 3.1})
    append_jsonl(tmp_path / "metrics.jsonl", {"step": 30, "eval_loss": 3.3})
    with (tmp_path / "metrics.jsonl").open("a") as fh:
        fh.write('{"step": 31, "lo')  # a line being written while read
    append_jsonl(tmp_path / "warnings.jsonl", {"step": 5, "kind": "loss_spike"})
    assert len(read_jsonl(tmp_path / "metrics.jsonl")) == 5
    summary = summarize_metrics(tmp_path)
    assert summary["last_step"] == 30 and summary["last_loss"] == pytest.approx(1.0)
    assert summary["best_eval_loss"] == 3.1 and summary["best_eval_step"] == 20 and summary["last_eval_loss"] == 3.3
    assert summary["warnings"] == {"loss_spike": 1} and summary["grad_norm"] == 0.5
    assert summary["loss_curve"][0] == (10, pytest.approx(3.0))
    assert summarize_metrics(tmp_path / "missing")["train_records"] == 0


# --------------------------------------------------------------------------- stop control
def test_stop_file_requests_are_read_and_stale_ones_archived(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        request_stop(tmp_path / "missing")
    request_stop(tmp_path, "before the run started")
    controller = StopController(tmp_path, handle_signals=False).start()
    assert controller.archived and (tmp_path / controller.archived).is_file()  # stale request archived
    assert controller.stop_reason() is None and pending_stop_request(tmp_path) is None
    path = request_stop(tmp_path, "owner says stop")
    assert path.name == STOP_FILE and pending_stop_request(tmp_path)["reason"] == "owner says stop"
    assert controller.stop_reason() == "stop_requested:stop_file"
    controller.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_first_signal_requests_a_graceful_stop(tmp_path: Path):
    before = signal.getsignal(signal.SIGTERM)
    with StopController(tmp_path) as controller:
        signal.raise_signal(signal.SIGTERM)  # handled: the process keeps running
        assert controller.stop_reason() == "stop_requested:SIGTERM"
    assert signal.getsignal(signal.SIGTERM) == before  # handlers restored


# --------------------------------------------------------------------------- checkpoint roles
def _save(root: Path, model: FoundationLM, step: int, roles=(), keep_last: int = 3) -> Path:
    progress = TrainingProgress(run_id="unit", stage="pretraining", step=step, tokens_seen=step * 10,
                                config_sha256="0" * 64, last_loss=2.0, eval_loss=2.5 if step else None)
    return save_training_checkpoint(root, model=model, progress=progress, optimizer=None, scheduler=None,
                                    tokenizer=load_tokenizer("byte_level"), keep_last=keep_last, roles=roles,
                                    training_record={"note": "unit test; weights not updated"} if step else None)


def test_original_and_best_checkpoints_survive_rotation_and_overwrite(tmp_path: Path):
    model = FoundationLM(load_model_config("debug"), seed=0)
    original = _save(tmp_path, model, 0, roles=("original",), keep_last=1)
    best = _save(tmp_path, model, 1, roles=("best",), keep_last=1)
    for step in (2, 3, 4):
        _save(tmp_path, model, step, keep_last=1)
    names = sorted(p.name for p in (tmp_path / "checkpoints").iterdir() if p.is_dir())
    assert names == [original.name, best.name, "step_000000004"]  # rotation kept protected ones
    assert checkpoint_for_role(tmp_path, "latest").name == "step_000000004"
    assert roles_of(tmp_path, original.name) == ["original"]
    assert set(protected_checkpoints(tmp_path)) == {original.name, best.name}
    with pytest.raises(CheckpointError, match="protected"):
        _save(tmp_path, model, 0)
    mark_checkpoint(tmp_path, "best", "step_000000004")
    assert checkpoint_for_role(tmp_path, "best").name == "step_000000004"
    with pytest.raises(CheckpointError):
        mark_checkpoint(tmp_path, "best", "step_999999999")
    with pytest.raises(CheckpointError, match="unknown checkpoint role"):
        _save(tmp_path, model, 5, roles=("favourite",))


def test_checkpoint_tools_list_validate_compare_and_export(tmp_path: Path):
    model = FoundationLM(load_model_config("debug"), seed=0)
    first = _save(tmp_path, model, 0, roles=("original",))
    with torch.no_grad():  # a hand-made change so the comparison has something to find (not training)
        model.model.final_norm.weight.mul_(2.0)
    second = _save(tmp_path, model, 7)
    rows = list_checkpoints(tmp_path)
    assert [(r["name"], r["roles"], r["weights_status"]) for r in rows] == [
        (first.name, ["original"], "random_init"), (second.name, ["latest"], "trained")]
    report = validate_checkpoint(second)
    assert report["ok"], report["problems"]
    assert report["info"]["step"] == 7 and report["info"]["forward_shape"] == [1, 8, 320]
    diff = compare_checkpoints(first, second)
    assert not diff["tensor_comparison"]["identical"]
    assert diff["tensor_comparison"]["most_changed"][0]["tensor"] == "model.final_norm.weight"
    assert compare_checkpoints(first, first)["tensor_comparison"]["identical"]
    exported = export_checkpoint(second, tmp_path / "export", dtype="bfloat16")
    assert exported["weights_status"] == "trained"
    assert validate_checkpoint(tmp_path / "export")["ok"]
    with pytest.raises(CheckpointError, match="not empty"):
        export_checkpoint(second, tmp_path / "export")
    (second / "model.pt").write_bytes(b"corrupted")
    assert not validate_checkpoint(second)["ok"]  # a damaged checkpoint is reported, not loaded


# --------------------------------------------------------------------------- data mixing
def test_buffer_shuffle_is_a_seeded_permutation():
    items = list(range(200))
    a = list(buffer_shuffle(iter(items), 32, seed=[1, 0]))
    assert a == list(buffer_shuffle(iter(items), 32, seed=[1, 0]))
    assert sorted(a) == items and a != items
    assert a != list(buffer_shuffle(iter(items), 32, seed=[1, 1]))
    assert list(buffer_shuffle(iter(items), 1, seed=0)) == items


def test_weighted_interleave_follows_the_weights_and_refuses_to_run_dry():
    def forever(tag):
        while True:
            yield tag

    mixed = interleave_by_weight([forever("a"), forever("b")], [3.0, 1.0], seed=0)
    sample = [next(mixed) for _ in range(4000)]
    assert 0.70 < sample.count("a") / len(sample) < 0.80
    with pytest.raises(ValueError):
        next(interleave_by_weight([forever("a")], [0.0], seed=0))
    with pytest.raises(DatasetError, match="ran out"):
        list(interleave_by_weight([iter(["x"]), forever("b")], [1.0, 1.0], seed=0, names=["tiny", "big"]))
    assert list(batches([1, 2, 3], 2, drop_last=False)) == [[1, 2], [3]]


# --------------------------------------------------------------------------- configuration
def test_config_validation_covers_mixtures_monitoring_and_budgets():
    with pytest.raises(ConfigError, match="not both"):
        TrainingConfig.from_dict({"data": {"train_manifest": "a.yaml", "mixture": [{"manifest": "b.yaml"}]}})
    with pytest.raises(ConfigError, match="weight must be a positive") as excinfo:
        TrainingConfig.from_dict({"data": {"mixture": [{"manifest": "b.yaml", "weight": -1}, {"manifest": ""}]}})
    assert "manifest is empty" in str(excinfo.value)
    with pytest.raises(ConfigError, match="weight must be a positive"):
        TrainingConfig.from_dict({"data": {"mixture": [{"manifest": "b.yaml", "weight": float("nan")}]}})
    mixture = TrainingConfig.from_dict({"data": {"mixture": [{"manifest": "b.yaml", "weight": 2}, {"manifest": "c.yaml"}]}})
    assert mixture.train_manifests() == [("b.yaml", 2.0), ("c.yaml", 1.0)]
    assert isinstance(mixture.data.mixture[0], MixtureComponent)
    assert not any("train_manifest" in p for p in mixture.readiness_problems())
    with pytest.raises(ConfigError, match="grad_norm_explode") as excinfo:
        TrainingConfig.from_dict({"monitor": {"grad_norm_explode": 0.0, "loss_window": 2}})
    assert "loss_window >= 5" in str(excinfo.value)
    with pytest.raises(ConfigError, match="shuffle_buffer"):
        TrainingConfig.from_dict({"data": {"shuffle_buffer": -1}})
    budget = TrainingConfig.from_dict({"hardware_budget": {"max_threads": -1, "max_memory_gib": -2}})
    assert {"hardware_budget.max_threads must be >= 0 (0 = PyTorch default)",
            "hardware_budget.max_memory_gib must be >= 0 (0 = no limit)"} <= set(budget.readiness_problems())


def _run_config(tmp_path: Path, **overrides) -> TrainingConfig:
    data_dir = tmp_path / "data"
    if not data_dir.exists():
        build_dataset(data_dir, seed=1, train_per_task=30, validation_per_task=4, test_per_task=4,
                      tasks=["addition", "sorting"])
    base = {"template": False, "run_id": "unit-preflight", "stage": "pretraining", "model": "debug",
            "output_dir": str(tmp_path / "out"), "max_steps": 10, "seq_len": 64, "micro_batch_size": 2,
            "gradient_accumulation_steps": 2, "precision": "fp32", "eval_every_steps": 5, "eval_max_batches": 2,
            "hardware_budget": {"device_type": "cpu", "max_devices": 1, "max_wall_clock_hours": 1,
                                "max_device_hours": 1, "max_cost_usd": 0},
            "data": {"train_manifest": str(data_dir / "train.manifest.yaml"),
                     "validation_manifest": str(data_dir / "validation.manifest.yaml"), "format": "jsonl"}}
    base.update(overrides)
    return TrainingConfig.from_dict(base)


def test_preflight_measures_without_updating_weights_or_saving(tmp_path: Path):
    config = _run_config(tmp_path)
    report = preflight(config, micro_batches=2)
    assert report["weights_unchanged"] is True
    assert report["parameters"] == 779648 and len(report["losses"]) == 3
    assert all(math.isfinite(v) for v in report["losses"])
    assert report["trained_tokens_per_second"] > 0
    assert report["seconds_per_micro_batch_repeat"] > 0 and len(report["input_lengths"]) == 2
    estimates = report["estimates"]
    assert estimates["total_tokens"] == 10 * 2 * 2 * 64 and estimates["evaluations"] == 2
    assert estimates["seconds_per_optimizer_step_repeat"] > 0 and estimates["fits_wall_clock_budget_repeat"] is True
    # Memory: the whole preflight's peak, the peak up to the passes (loading), the passes' own, and
    # the estimate for training: the passes' peak plus AdamW's state and the gradients it keeps.
    whole, before, passes = (estimates[key] for key in ("peak_rss_gib_during_preflight", "peak_rss_gib_before_passes",
                                                        "peak_rss_gib_during_passes"))
    assert report["longest_micro_batches"] == [] and report["micro_batch_input_tokens"] is None  # pretraining
    assert 0 < before <= whole
    if sys.platform.startswith("linux"):
        assert passes is not None and 0 < passes <= whole
        held = 779648 * (8 + 4) / 2**30  # fp32 AdamW m and v, and fp32 gradients
        assert estimates["estimated_training_rss_gib"] == pytest.approx(max(before, passes + held), abs=2e-3)
    assert report["dataset_authorization_problems"]  # unreviewed data is reported (not enforced here)
    assert not (tmp_path / "out").exists()  # nothing was saved
    assert training_runs_started() == 0


def test_the_weights_fingerprint_sees_a_one_ulp_change_in_any_weight():
    import torch

    from foundation_model.training.trainer import _weights_fingerprint

    torch.manual_seed(0)
    module = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2)).to(torch.bfloat16)
    module.register_parameter("turned", torch.nn.Parameter(torch.randn(3, 5).t()))  # float32, not contiguous
    first = _weights_fingerprint(module)
    assert first == _weights_fingerprint(module) and len(first) == 64
    for name, p in module.named_parameters():
        corner = (0,) * p.dim()
        with torch.no_grad():
            old = p[corner].clone()
            p[corner] = torch.nextafter(old, torch.tensor(float("inf"), dtype=p.dtype))
            assert _weights_fingerprint(module) != first, name
            p[corner] = old
    assert _weights_fingerprint(module) == first


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the peak memory mark is reset on Linux only")
def test_the_weights_fingerprint_reads_the_weights_without_copying_them():
    import torch

    from foundation_model.core.device import peak_memory_since_reset, reset_peak_memory
    from foundation_model.training.trainer import _weights_fingerprint

    module = torch.nn.Module()
    module.register_parameter("w", torch.nn.Parameter(torch.ones(32 * 2**20, dtype=torch.bfloat16)))  # 64 MiB
    assert reset_peak_memory()
    start = peak_memory_since_reset()
    _weights_fingerprint(module)
    assert peak_memory_since_reset() - start < 16 * 2**20  # sums of float64 copies once held 512 MiB here


def test_preflight_rejects_bad_requests(tmp_path: Path):
    config = _run_config(tmp_path)
    with pytest.raises(ConfigError):
        preflight(config, micro_batches=0)
    with pytest.raises(ConfigError, match=r"longest must be in 0\.\.5"):
        preflight(config, micro_batches=1, longest=6)
    with pytest.raises(ConfigError):
        preflight(_run_config(tmp_path, stage="rl"), micro_batches=1)
    no_data = _run_config(tmp_path, data={"format": "jsonl"})
    with pytest.raises(ConfigError, match="train_manifest"):
        preflight(no_data, micro_batches=1)
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "train.jsonl").write_text("", encoding="utf-8")
    (empty / "train.manifest.yaml").write_text(
        "name: empty\nfiles:\n- path: train.jsonl\n  format: jsonl\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="no usable examples"):
        preflight(_run_config(tmp_path, data={"train_manifest": str(empty / "train.manifest.yaml"),
                                              "format": "jsonl"}), micro_batches=1)


def test_validation_checks_every_mixture_manifest_and_the_gate_sees_missing_ones(tmp_path: Path):
    config = _run_config(tmp_path)
    data_dir = tmp_path / "data"
    mixture = _run_config(tmp_path, data={"format": "jsonl", "mixture": [
        {"manifest": str(data_dir / "train.manifest.yaml"), "weight": 2},
        {"manifest": str(tmp_path / "nowhere.yaml"), "weight": 1}]})
    names = [c.name for c in validate_training_config(mixture).checks]
    assert any(n.endswith(f"[{data_dir / 'train.manifest.yaml'}]") for n in names)
    assert any(n == f"training data manifest [{tmp_path / 'nowhere.yaml'}]" for n in names)
    assert train_cli._gate_manifest(mixture) == tmp_path / "nowhere.yaml"
    assert train_cli._gate_manifest(config) == data_dir / "train.manifest.yaml"
    report = validate_training_config(config)
    assert not report.passed  # the synthetic data is not yet authorized by the owner
    assert [c.name for c in report.checks if not c.passed] == ["training data license reviewed and authorized for training"]


# --------------------------------------------------------------------------- command line
def test_train_stop_monitor_and_preflight_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    assert fm_main(["train", "stop", "--output-dir", str(out_dir), "--reason", "test"]) == 0
    assert json.loads((out_dir / STOP_FILE).read_text())["reason"] == "test"
    append_jsonl(out_dir / "metrics.jsonl", {"step": 1, "loss": 3.0, "lr": 0.001})
    assert fm_main(["train", "monitor", "--output-dir", str(out_dir)]) == 0
    assert "last_loss" in capsys.readouterr().out
    config = _run_config(tmp_path)
    config_path = tmp_path / "run.yaml"
    import yaml

    config_path.write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")
    assert fm_main(["train", "preflight", "--config", str(config_path), "--micro-batches", "1",
                    "--out", str(tmp_path / "preflight.json")]) == 0
    assert json.loads((tmp_path / "preflight.json").read_text())["weights_unchanged"] is True
    assert "no training has been started" in capsys.readouterr().out
    assert training_runs_started() == 0
    assert os.environ.get("TRAINING_ENABLED") is None


# --------------------------------------------------------------------------- loop dry run (no weight updates)
class _NoOpOptimizer:
    """Stands in for AdamW so the loop can be exercised without changing a single weight."""

    def __init__(self, model, config):
        self.params = list(model.parameters())
        self.param_groups = [{"lr": config.learning_rate, "params": self.params}]
        self.steps = 0

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            p.grad = None

    def step(self):
        self.steps += 1  # deliberately does nothing to the parameters

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state):
        self.steps = int(state["steps"])


class _NoOpScheduler:
    def __init__(self, optimizer, config, max_steps):
        self.optimizer, self.last_epoch = optimizer, 0

    def step(self):
        self.last_epoch += 1

    def get_last_lr(self):
        return [self.optimizer.param_groups[0]["lr"]]

    def state_dict(self):
        return {"last_epoch": self.last_epoch}

    def load_state_dict(self, state):
        self.last_epoch = int(state["last_epoch"])


def _dry_run(monkeypatch: pytest.MonkeyPatch, config: TrainingConfig):
    from foundation_model.training import trainer as trainer_module
    from foundation_model.training.approval import Stage, TrainingRequest

    monkeypatch.setattr(trainer_module, "build_optimizer", _NoOpOptimizer)
    monkeypatch.setattr(trainer_module, "build_scheduler", _NoOpScheduler)
    request = TrainingRequest(stage=Stage(config.stage), run_id=config.run_id, config_sha256=config.sha256(),
                              readiness_problems=[], dataset_manifest=None)
    # _run_approved is called directly: the approval gate is not involved and no run is counted,
    # because nothing is trained (the optimizer above never touches a parameter).
    return trainer_module.Trainer(config, request)._run_approved()


def _rehash(manifest_path: Path) -> None:
    """Records the files' current sha256 in the manifest, as re-creating it after a review would."""
    from foundation_model.core.config import sha256_file
    from foundation_model.data.manifests import DatasetManifest

    manifest = DatasetManifest.load(manifest_path)
    for entry in manifest.files:
        entry.sha256 = sha256_file(manifest.resolve(entry))
    manifest.save(manifest_path)


def _authorize_test_copy(tmp_path: Path) -> None:
    """Marks the test's OWN temporary synthetic manifests as reviewed (test fixture only)."""
    import yaml

    for path in (tmp_path / "data").glob("*.manifest.yaml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["license"].update({"reviewed": True, "reviewed_by": "unit-test fixture"})
        data["provenance"]["authorized_for_training"] = True
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_loop_refuses_unauthorized_data_even_when_called_directly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from foundation_model.core.errors import TrainingLockedError

    with pytest.raises(TrainingLockedError, match="not authorized for training"):
        _dry_run(monkeypatch, _run_config(tmp_path, max_steps=2, precision="fp32"))


def test_loop_and_validation_refuse_personal_data_the_owner_has_not_reviewed(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch):
    import yaml

    from foundation_model.core.errors import TrainingLockedError
    from foundation_model.training.validation import validate_training_config

    config = _run_config(tmp_path, max_steps=2, precision="fp32")
    _authorize_test_copy(tmp_path)
    train = tmp_path / "data" / "train.jsonl"
    rows = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines()]
    rows[3]["text"] += " Questions? Write to anna.kowalska@qx7-fixture-mail.de."
    train.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    _rehash(tmp_path / "data" / "train.manifest.yaml")  # the owner re-created the manifest for the new file
    with pytest.raises(TrainingLockedError, match=r"1 of .* records look like they contain personal data"):
        _dry_run(monkeypatch, config)
    check = [c for c in validate_training_config(config).checks if "personal data" in c.name]
    assert len(check) == 1 and not check[0].passed and "email 1" in check[0].detail
    manifest = tmp_path / "data" / "train.manifest.yaml"
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["provenance"].update({"contains_personal_data": "yes", "personal_data_reviewed_by": "unit-test fixture"})
    manifest.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    check = [c for c in validate_training_config(config).checks if "personal data" in c.name]
    assert check[0].passed  # the owner reviewed it and decided


def test_an_approved_run_refuses_data_changed_after_its_manifest_was_written(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch):
    from foundation_model.core.errors import TrainingLockedError

    config = _run_config(tmp_path, max_steps=2, precision="fp32")
    _authorize_test_copy(tmp_path)
    train = tmp_path / "data" / "train.jsonl"
    train.write_text(train.read_text(encoding="utf-8") + json.dumps({"text": "12 + 30 = 41"}) + "\n", encoding="utf-8")
    with pytest.raises(TrainingLockedError, match=r"train\.jsonl: sha256 mismatch"):
        _dry_run(monkeypatch, config)
    out = tmp_path / "out"
    assert not (out / "datasets.json").exists() and not (out / "checkpoints").exists()  # refused before any model
    # The preflight still measures (it trains nothing) and says why a run would be refused.
    report = preflight(config, micro_batches=1, longest=0)
    problems = report["dataset_authorization_problems"][str(tmp_path / "data" / "train.manifest.yaml")]
    assert any("sha256 mismatch" in p for p in problems)
    assert report["datasets"]["train"][0]["files"][0]["path"] == "train.jsonl"
    assert training_runs_started() == 0


def test_loop_dry_run_logs_evaluates_rotates_checkpoints_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    extra = {"max_steps": 6, "log_every_steps": 1, "eval_every_steps": 3, "precision": "fp32",
             "checkpoint": {"every_steps": 4, "keep_last": 2}, "seed": 5}
    config = _run_config(tmp_path, **extra)
    _authorize_test_copy(tmp_path)
    summary = _dry_run(monkeypatch, config)
    out = tmp_path / "out"
    assert (summary.steps_completed, summary.stopped_because) == (6, "max_steps")
    assert summary.tokens_seen == 6 * 2 * 2 * 64 and summary.mean_tokens_per_second > 0
    rows = [r for r in read_jsonl(out / "metrics.jsonl") if "loss" in r]
    assert [r["step"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert all(math.isfinite(r["loss"]) and r["grad_norm"] > 0 and "rss_gib" in r for r in rows)
    evals = [r for r in read_jsonl(out / "metrics.jsonl") if "eval_loss" in r]
    assert [r["step"] for r in evals] == [3, 6] and evals[0]["eval_loss"] == evals[1]["eval_loss"]  # same weights
    names = [r["name"] for r in list_checkpoints(out)]
    assert names == ["step_000000000", "step_000000003", "step_000000004", "step_000000006"]
    assert checkpoint_for_role(out, "original").name == "step_000000000"
    assert checkpoint_for_role(out, "best").name == "step_000000003"  # equal loss later is not "better"
    assert checkpoint_for_role(out, "latest").name == "step_000000006"
    original, final = out / "checkpoints" / "step_000000000", out / "checkpoints" / "step_000000006"
    assert compare_checkpoints(original, final)["tensor_comparison"]["identical"]  # no weight was updated
    assert json.loads((out / "training_summary.json").read_text())["steps_completed"] == 6
    # The run recorded the exact data it used, and its summary names it.
    from foundation_model.core.config import sha256_file
    from foundation_model.data.manifests import DatasetManifest

    recorded = json.loads((out / "datasets.json").read_text(encoding="utf-8"))
    manifest = DatasetManifest.load(tmp_path / "data" / "train.manifest.yaml")
    (train_record,) = recorded["train"]
    assert train_record["name"] == manifest.name and train_record["version"] == manifest.version
    assert train_record["manifest_sha256"] == sha256_file(tmp_path / "data" / "train.manifest.yaml")
    assert [f["sha256"] for f in train_record["files"]] == [f.sha256 for f in manifest.files]
    assert train_record["files"][0]["bytes"] == (tmp_path / "data" / "train.jsonl").stat().st_size
    assert recorded["validation"]["files"][0]["path"] == "validation.jsonl"
    assert summary.datasets == [f"train: {manifest.name} {manifest.version}",
                                f"validation: {recorded['validation']['name']} {recorded['validation']['version']}"]
    from foundation_model.services.training_status import run_report

    assert run_report(out)["datasets"] == summary.datasets

    # Resuming on changed data is refused, even when the manifest was re-created for it (its hashes
    # match the new file), because the run would fast-forward its examples into other data.
    train, manifest_path = tmp_path / "data" / "train.jsonl", tmp_path / "data" / "train.manifest.yaml"
    kept = train.read_bytes(), manifest_path.read_bytes()
    train.write_text(train.read_text(encoding="utf-8") + json.dumps({"text": "2 + 2 = 4"}) + "\n", encoding="utf-8")
    _rehash(manifest_path)
    rows_before = len(read_jsonl(out / "metrics.jsonl"))
    with pytest.raises(DatasetError, match="the data changed since this run started"):
        _dry_run(monkeypatch, _run_config(tmp_path, **{**extra, "max_steps": 9}))
    assert len(read_jsonl(out / "metrics.jsonl")) == rows_before  # nothing ran
    train.write_bytes(kept[0])
    manifest_path.write_bytes(kept[1])

    resumed = _dry_run(monkeypatch, _run_config(tmp_path, **{**extra, "max_steps": 9}))
    assert (resumed.steps_completed, resumed.stopped_because) == (9, "max_steps")
    assert [r["step"] for r in read_jsonl(out / "metrics.jsonl") if "loss" in r][-3:] == [7, 8, 9]
    assert [r["name"] for r in list_checkpoints(out)] == ["step_000000000", "step_000000003", "step_000000008",
                                                           "step_000000009"]
    assert compare_checkpoints(original, out / "checkpoints" / "step_000000009")["tensor_comparison"]["identical"]
    assert training_runs_started() == 0


def test_loop_dry_run_stops_gracefully_on_limits_and_stop_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tiny_memory = _run_config(tmp_path, max_steps=50, precision="fp32",
                              hardware_budget={"device_type": "cpu", "max_devices": 1, "max_wall_clock_hours": 1,
                                               "max_device_hours": 1, "max_cost_usd": 0, "max_memory_gib": 0.01})
    _authorize_test_copy(tmp_path)
    summary = _dry_run(monkeypatch, tiny_memory)
    assert (summary.stopped_because, summary.steps_completed) == ("memory_limit", 0)
    assert summary.warnings == {"memory_limit": 1}
    assert [w["kind"] for w in read_jsonl(tmp_path / "out" / "warnings.jsonl")] == ["memory_limit"]
    assert summary.final_checkpoint and summary.original_checkpoint  # stopped with a checkpoint to resume from

    from foundation_model.training import trainer as trainer_module

    calls = {"n": 0}
    real = trainer_module.StopController.stop_reason

    def stop_after_two_steps(self):
        calls["n"] += 1
        if calls["n"] == 3:
            request_stop(self.output_dir, "unit test")
        return real(self)

    monkeypatch.setattr(trainer_module.StopController, "stop_reason", stop_after_two_steps)
    other = _run_config(tmp_path, max_steps=50, precision="fp32", output_dir=str(tmp_path / "out2"))
    stopped = _dry_run(monkeypatch, other)
    assert (stopped.stopped_because, stopped.steps_completed) == ("stop_requested:stop_file", 2)
    assert checkpoint_for_role(tmp_path / "out2", "latest").name == "step_000000002"
    assert training_runs_started() == 0
