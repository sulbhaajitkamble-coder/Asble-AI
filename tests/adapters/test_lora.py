"""LoRA adapters: exactness, freezing, merging, files, configs, the training loop (dry run), inference.

No weight is ever updated: the training-loop tests use a no-op optimizer, exactly like the
full-model dry runs in tests/training_guards, and the test harness makes any real
optimizer step raise.
"""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from foundation_model.adapters.config import LoRAConfig  # noqa: E402
from foundation_model.adapters.lora import (  # noqa: E402
    ADAPTER_CONFIG_FILE,
    ADAPTER_WEIGHTS_FILE,
    LoRAAdapters,
    apply_adapter,
    attach_lora,
    base_identity,
    load_adapter,
    save_adapter,
    set_activation_checkpointing,
)
from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.core.config import load_model_config, sha256_file  # noqa: E402
from foundation_model.core.errors import CheckpointError, ConfigError, TrainingLockedError  # noqa: E402
from foundation_model.data.manifests import create_manifest  # noqa: E402
from foundation_model.runtime.model_loader import (  # noqa: E402
    load_checkpoint,
    read_checkpoint_metadata,
    save_checkpoint,
)
from foundation_model.tokenizer.byte_level import ByteLevelTokenizer  # noqa: E402
from foundation_model.training.approval import Stage, TrainingRequest, training_runs_started  # noqa: E402
from foundation_model.training.checkpointing import checkpoint_for_role, load_adapter_training_checkpoint  # noqa: E402
from foundation_model.training.config import TrainingConfig, load_training_config  # noqa: E402
from foundation_model.training.optimizer import build_optimizer  # noqa: E402
from foundation_model.training.trainer import Trainer, preflight  # noqa: E402
from foundation_model.training.validation import validate_training_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUN_001_SHA256 = "2c389c4d9e729a4f602049b197c0db5b142d322bacb0f58b820948e39c9a2351"
IDS = torch.tensor([[3, 17, 42, 99, 7, 250, 31, 64, 5, 120]])
SMALL = LoRAConfig(rank=4, alpha=8.0)


def tiny_model(seed: int = 0) -> FoundationLM:
    return FoundationLM(load_model_config("debug"), seed=seed)


def randomize(adapters: LoRAAdapters, seed: int = 1, scale: float = 0.05) -> None:
    """Give B non-zero values, as training would (tests only: no optimizer involved)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _name, adapter in adapters.items():
            adapter.lora_B.copy_(torch.randn(adapter.lora_B.shape, generator=g) * scale)


def logits(model: FoundationLM) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return model(IDS).logits


def save_base(path: Path, seed: int = 0) -> Path:
    save_checkpoint(tiny_model(seed), path, tokenizer=ByteLevelTokenizer(name="byte_level"))
    return path


# --------------------------------------------------------------------------- the adapter itself
def test_an_untrained_adapter_changes_nothing_and_freezes_the_base() -> None:
    model = tiny_model()
    before, names = logits(model), list(model.state_dict())
    adapters = attach_lora(model, SMALL)
    assert torch.equal(logits(model), before)  # B starts at zero
    assert list(model.state_dict()) == names  # the model's own parameters and names are untouched
    assert not any(p.requires_grad for p in model.parameters())
    assert all(p.requires_grad and p.dtype == torch.float32 for p in adapters.parameters())
    assert len(adapters.targets) == 4 * model.config.num_layers
    assert adapters.num_parameters() == sum(4 * (m.in_features + m.out_features) for m in adapters.targets.values())


def test_the_adapted_model_equals_the_base_with_updated_weights() -> None:
    model = tiny_model()
    adapters = attach_lora(model, SMALL)
    randomize(adapters)
    reference = tiny_model()  # same seed: the same base weights, adapted by hand below
    with torch.no_grad():
        for name, adapter in adapters.items():
            reference.get_submodule(name).weight += (adapter.lora_B @ adapter.lora_A) * (SMALL.alpha / SMALL.rank)
    assert torch.allclose(logits(model), logits(reference), atol=1e-5)
    with adapters.disabled():
        assert torch.equal(logits(model), logits(tiny_model()))


def test_merge_folds_the_adapter_into_the_weights() -> None:
    model = tiny_model()
    adapters = attach_lora(model, SMALL)
    randomize(adapters)
    exact = logits(model)
    adapters.merge()
    assert torch.allclose(logits(model), exact, atol=1e-5)  # the hooks no longer add anything
    adapters.remove()
    assert torch.allclose(logits(model), exact, atol=1e-5)


def test_gradients_reach_only_the_adapter_and_checkpointing_does_not_change_them() -> None:
    grads = []
    for checkpointing in (False, True):
        model = tiny_model()
        adapters = attach_lora(model, SMALL)
        randomize(adapters)
        assert set_activation_checkpointing(model, checkpointing) >= 1
        model.train()
        model(IDS).logits.float().logsumexp(-1).mean().backward()
        assert all(p.grad is None for p in model.parameters())
        grads.append({k: v.grad.clone() for k, v in adapters.named_parameters() if v.grad is not None})
    assert len(grads[0]) == 2 * len(adapters.targets)
    for key, value in grads[0].items():
        assert torch.allclose(value, grads[1][key], atol=1e-6), key
    groups = build_optimizer(adapters, TrainingConfig().optimizer).param_groups  # built, never stepped
    assert sum(len(g["params"]) for g in groups) == 2 * len(adapters.targets)


def test_adapter_dropout_follows_the_model_mode() -> None:
    model = tiny_model()
    adapters = attach_lora(model, LoRAConfig(rank=4, alpha=8.0, dropout=0.5))
    randomize(adapters)
    assert torch.equal(logits(model), logits(model))  # eval mode: deterministic
    model.train()
    torch.manual_seed(0)
    first = model(IDS).logits
    torch.manual_seed(1)
    assert not torch.allclose(first, model(IDS).logits)


def test_invalid_settings_and_missing_layers_are_refused() -> None:
    for bad in (LoRAConfig(rank=0), LoRAConfig(alpha=0), LoRAConfig(dropout=1.0), LoRAConfig(target_modules=[]),
                LoRAConfig(target_modules=["a.b"]), LoRAConfig(target_modules=["o_proj", "o_proj"])):
        with pytest.raises(ConfigError):
            attach_lora(tiny_model(), bad)
    with pytest.raises(ConfigError, match="no linear layers named"):
        attach_lora(tiny_model(), LoRAConfig(target_modules=["o_proj", "nonexistent_proj"]))


def test_adapter_state_must_match_exactly() -> None:
    adapters = attach_lora(tiny_model(), SMALL)
    state = adapters.adapter_state()
    first = next(iter(state))
    with pytest.raises(CheckpointError, match="do not match"):
        adapters.load_adapter_state({k: v for k, v in state.items() if k != first})
    with pytest.raises(CheckpointError, match="shape"):
        adapters.load_adapter_state({**state, first: torch.zeros(1, 1)})
    bad = {k: v.clone() for k, v in state.items()}
    bad[first][0, 0] = float("nan")
    with pytest.raises(CheckpointError, match="non-finite"):
        adapters.load_adapter_state(bad)


# --------------------------------------------------------------------------- adapter files
def test_adapter_files_round_trip_and_are_refused_for_another_base(tmp_path: Path) -> None:
    base = save_base(tmp_path / "base")
    loaded = load_checkpoint(base)
    adapters = attach_lora(loaded.model, SMALL)
    randomize(adapters)
    expected = logits(loaded.model)
    record = {"run_id": "unit", "step": 3, "tokens_seen": 99}
    save_adapter(tmp_path / "adapter", adapters, base=base_identity(loaded.metadata, base), name="unit",
                 trained=True, training=record)
    assert {p.name for p in (tmp_path / "adapter").iterdir()} == {ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE}
    config = json.loads((tmp_path / "adapter" / ADAPTER_CONFIG_FILE).read_text())
    assert config["base"]["weights_sha256"] == loaded.metadata.weights_sha256 and config["trained"] is True

    fresh = load_checkpoint(base)
    apply_adapter(fresh.model, fresh.metadata, tmp_path / "adapter")
    assert torch.allclose(logits(fresh.model), expected, atol=1e-6)
    merged = load_checkpoint(base)
    apply_adapter(merged.model, merged.metadata, tmp_path / "adapter", merge=True)
    assert torch.allclose(logits(merged.model), expected, atol=1e-5)

    other = load_checkpoint(save_base(tmp_path / "other", seed=1))
    with pytest.raises(CheckpointError, match="was made for base weights"):
        apply_adapter(other.model, other.metadata, tmp_path / "adapter")
    with pytest.raises(CheckpointError, match="not empty"):
        save_adapter(tmp_path / "adapter", adapters, base=base_identity(loaded.metadata), name="x", trained=True, training=record)
    with pytest.raises(CheckpointError, match="training record"):
        save_adapter(tmp_path / "a2", adapters, base=base_identity(loaded.metadata), name="x", trained=True)
    with pytest.raises(CheckpointError, match="weights_sha256"):
        save_adapter(tmp_path / "a3", adapters, base={}, name="x", trained=False)

    weights = tmp_path / "adapter" / ADAPTER_WEIGHTS_FILE
    data = bytearray(weights.read_bytes())
    data[-1] ^= 1
    weights.write_bytes(bytes(data))
    with pytest.raises(CheckpointError, match="SHA-256"):
        load_adapter(tmp_path / "adapter")


# --------------------------------------------------------------------------- configs, validation, preflight
def _conversations(root: Path, n: int = 24) -> Path:
    """A tiny conversation dataset, marked reviewed and authorized (a test fixture only)."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "train.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(json.dumps({"messages": [{"role": "user", "content": f"What is {i} + {i}?"},
                                              {"role": "assistant", "content": str(2 * i)}]}) + "\n")
    manifest = create_manifest("unit-conversations", [root / "train.jsonl"], file_format="conversations", root=root)
    manifest.license.spdx, manifest.license.reviewed, manifest.license.reviewed_by = "CC0-1.0", True, "unit-test fixture"
    manifest.provenance.authorized_for_training = True
    manifest.save(root / "train.manifest.yaml")
    return root / "train.manifest.yaml"


def _lora_config(tmp_path: Path, **overrides: object) -> TrainingConfig:
    base = tmp_path / "base"
    if not base.exists():
        save_base(base)
    manifest = _conversations(tmp_path / "data")
    data = {"template": False, "run_id": "unit-lora", "stage": "sft", "model": "debug", "tokenizer": "byte_level",
            "output_dir": str(tmp_path / "out"), "resume_from": str(base), "max_steps": 4, "seq_len": 64,
            "micro_batch_size": 2, "gradient_accumulation_steps": 1, "precision": "fp32", "eval_every_steps": 2,
            "eval_max_batches": 1, "log_every_steps": 1, "checkpoint": {"every_steps": 2, "keep_last": 2},
            "lora": {"rank": 4, "alpha": 8.0},
            "hardware_budget": {"device_type": "cpu", "max_devices": 1, "max_wall_clock_hours": 1,
                                "max_device_hours": 1, "max_cost_usd": 0},
            "data": {"train_manifest": str(manifest), "validation_manifest": str(manifest), "format": "conversations"}}
    data.update(overrides)
    return TrainingConfig.from_dict(data)


def test_lora_settings_are_left_out_of_the_hash_when_unset() -> None:
    run1 = load_training_config(ROOT / "configs" / "run_configs" / "run-001-small-synthetic.yaml")
    assert run1.lora is None and "lora" not in run1.to_dict()
    assert run1.sha256() == RUN_001_SHA256  # Run 1's approval record names this hash
    with_lora = TrainingConfig.from_dict({**run1.to_dict(), "lora": {"rank": 8}, "resume_from": "x", "stage": "sft",
                                          "data": {**run1.to_dict()["data"], "format": "conversations"}})
    assert with_lora.to_dict()["lora"]["rank"] == 8 and with_lora.sha256() != RUN_001_SHA256


def test_lora_configs_are_checked(tmp_path: Path) -> None:
    assert _lora_config(tmp_path).structural_problems() == []
    with pytest.raises(ConfigError, match="resume_from"):
        _lora_config(tmp_path, resume_from=None)
    with pytest.raises(ConfigError, match="pretraining and sft"):
        _lora_config(tmp_path, stage="preference", data={"format": "preferences"})
    with pytest.raises(ConfigError, match="rank"):
        _lora_config(tmp_path, lora={"rank": 0})


def test_validation_checks_the_base_checkpoint_and_estimates_lora_memory(tmp_path: Path) -> None:
    report = validate_training_config(_lora_config(tmp_path))
    checks = {c.name: c for c in report.checks}
    for name in ("lora base checkpoint is readable", "lora base checkpoint has a weights SHA-256 (adapters record it)",
                 "lora base checkpoint matches the configured model", "lora target layers exist in the model"):
        assert checks[name].passed, name
    assert not checks["lora base checkpoint holds trained weights"].passed  # random test base: a warning only
    assert checks["lora base checkpoint holds trained weights"].severity == "warning"
    lora = report.estimates["lora"]
    assert lora["trainable_parameters"] == attach_lora(tiny_model(), SMALL).num_parameters()
    assert report.passed
    mismatched = validate_training_config(_lora_config(tmp_path, model="small"))
    assert not {c.name: c for c in mismatched.checks}["lora base checkpoint matches the configured model"].passed


def test_preflight_measures_lora_without_updating_or_saving(tmp_path: Path) -> None:
    config = _lora_config(tmp_path)
    report = preflight(config, micro_batches=2)
    assert report["weights_unchanged"] is True and report["lora"] is True
    assert report["trainable_parameters"] == attach_lora(tiny_model(), SMALL).num_parameters()
    assert report["trainable_parameters"] < report["parameters"]
    assert report["estimates"]["checkpoint_size_mib"] < 1
    # For memory, the passes also ran on the training set's two largest micro-batches, found in one
    # unshuffled pass over it, largest first.
    spread, largest = report["micro_batch_input_tokens"], report["longest_micro_batches"]
    assert spread["max"] >= spread["p90"] >= spread["median"] > 0 and spread["micro_batches"] >= 2
    assert len(largest) == 2 and largest[0]["input_tokens"] == spread["max"] >= largest[1]["input_tokens"]
    assert all(p["seconds"] > 0 and math.isfinite(p["loss"]) and p["width"] > 0 for p in largest)
    if sys.platform.startswith("linux"):
        assert report["estimates"]["peak_rss_gib_during_passes"] >= max(p["peak_rss_gib"] for p in largest) > 0
    skipped = preflight(config, micro_batches=1, longest=0)
    assert skipped["longest_micro_batches"] == [] and skipped["micro_batch_input_tokens"] is None
    assert not (tmp_path / "out").exists()
    assert training_runs_started() == 0


def test_a_lora_run_still_needs_approval(tmp_path: Path) -> None:
    config = _lora_config(tmp_path)
    with pytest.raises(TrainingLockedError):
        Trainer(config, request=None).run()
    request = TrainingRequest(stage=Stage.SFT, run_id=config.run_id, config_sha256=config.sha256(),
                              readiness_problems=[], dataset_manifest=None)
    with pytest.raises(TrainingLockedError):
        Trainer(config, request).run()
    assert not (tmp_path / "out").exists() and training_runs_started() == 0


# --------------------------------------------------------------------------- the training loop, dry run
class _NoOpOptimizer:
    """Stands in for AdamW so the loop runs without changing a single weight."""

    def __init__(self, module, config):  # type: ignore[no-untyped-def]
        self.params = list(module.parameters())
        self.param_groups = [{"lr": config.learning_rate, "params": self.params}]
        self.steps = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        self.steps += 1  # deliberately does nothing to the parameters

    def state_dict(self) -> dict:
        return {"steps": self.steps}

    def load_state_dict(self, state: dict) -> None:
        self.steps = int(state["steps"])


class _NoOpScheduler:
    def __init__(self, optimizer, config, max_steps):  # type: ignore[no-untyped-def]
        self.optimizer, self.last_epoch = optimizer, 0

    def step(self) -> None:
        self.last_epoch += 1

    def get_last_lr(self) -> list[float]:
        return [self.optimizer.param_groups[0]["lr"]]

    def state_dict(self) -> dict:
        return {"last_epoch": self.last_epoch}

    def load_state_dict(self, state: dict) -> None:
        self.last_epoch = int(state["last_epoch"])


def _dry_run(monkeypatch: pytest.MonkeyPatch, config: TrainingConfig):  # type: ignore[no-untyped-def]
    from foundation_model.training import trainer as trainer_module

    monkeypatch.setattr(trainer_module, "build_optimizer", _NoOpOptimizer)
    monkeypatch.setattr(trainer_module, "build_scheduler", _NoOpScheduler)
    request = TrainingRequest(stage=Stage(config.stage), run_id=config.run_id, config_sha256=config.sha256(),
                              readiness_problems=[], dataset_manifest=None)
    # Called directly, past the gate: nothing is trained (the optimizer never touches a parameter).
    return trainer_module.Trainer(config, request)._run_approved()


def test_loop_dry_run_writes_adapter_checkpoints_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _lora_config(tmp_path)
    base_weights = tmp_path / "base" / "model.pt"
    base_sha = sha256_file(base_weights)
    summary = _dry_run(monkeypatch, config)
    out = tmp_path / "out"
    assert (summary.steps_completed, summary.stopped_because) == (4, "max_steps")
    step0, latest = checkpoint_for_role(out, "original"), checkpoint_for_role(out, "latest")
    assert step0 is not None and latest is not None
    assert (step0.name, latest.name) == ("step_000000000", "step_000000004")
    for ckpt in (step0, latest):
        names = {p.name for p in ckpt.iterdir()}
        assert {ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE, "training_state.pt", "training_progress.json"} <= names
        assert not names & {"model.pt", "model.safetensors", "metadata.json"}  # no copy of the base model
    adapter, _state, progress = load_adapter_training_checkpoint(latest)
    assert progress.step == 4 and adapter.trained and adapter.base["weights_sha256"] == read_checkpoint_metadata(
        tmp_path / "base")[1].weights_sha256
    assert not load_adapter(step0).trained
    assert all(not v.any() for k, v in adapter.state.items() if k.endswith("lora_B"))  # no update happened
    assert sha256_file(base_weights) == base_sha  # the base checkpoint was never rewritten

    resumed = _dry_run(monkeypatch, _lora_config(tmp_path, max_steps=6))
    assert (resumed.steps_completed, resumed.stopped_because) == (6, "max_steps")
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if "loss" in r] == [1, 2, 3, 4, 5, 6]
    assert sha256_file(base_weights) == base_sha
    assert training_runs_started() == 0



def test_a_base_model_above_the_large_model_guard_is_trained_on_only_when_the_config_asks(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.architecture.model import language_model

    config = _lora_config(tmp_path)  # writes the tiny base checkpoint
    monkeypatch.setattr(language_model, "LARGE_MODEL_PARAMETER_THRESHOLD", 1000)  # which now counts as large
    assert "allow_large_model" not in config.to_dict()  # unset, it is left out of the hash: old approvals still match
    asked = _lora_config(tmp_path, allow_large_model=True)
    assert asked.sha256() != config.sha256()  # an approval names the config, so it covers the choice
    guard = "lora base checkpoint is within the large-model guard, or the run asks for it"
    refused = validate_training_config(config)
    check = {c.name: c for c in refused.checks}[guard]
    assert not check.passed and "set allow_large_model: true" in check.detail and not refused.passed
    assert {c.name: c for c in validate_training_config(asked).checks}[guard].passed
    with pytest.raises(ConfigError, match="set allow_large_model: true in the run configuration"):
        preflight(config, micro_batches=1)
    with pytest.raises(ConfigError, match="set allow_large_model: true in the run configuration"):
        _dry_run(monkeypatch, config)
    # refused before any step: only the copy of the run's configuration and the record of its data were
    # written, no checkpoint
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "datasets.json", f"run_config.{config.sha256()[:12]}.json"]
    assert preflight(asked, micro_batches=1)["weights_unchanged"] is True
    summary = _dry_run(monkeypatch, _lora_config(tmp_path, allow_large_model=True, max_steps=2))
    assert summary.steps_completed == 2 and training_runs_started() == 0


# --------------------------------------------------------------------------- inference with an adapter
def _trained_adapter(tmp_path: Path) -> tuple[Path, Path, torch.Tensor]:
    base = save_base(tmp_path / "base")
    loaded = load_checkpoint(base)
    adapters = attach_lora(loaded.model, SMALL)
    randomize(adapters)
    expected = logits(loaded.model)
    save_adapter(tmp_path / "adapter", adapters, base=base_identity(loaded.metadata, base), name="unit-adapter",
                 trained=True, training={"run_id": "unit", "step": 3, "tokens_seen": 99})
    return base, tmp_path / "adapter", expected


def test_runtime_applies_an_adapter_and_reports_it(tmp_path: Path) -> None:
    from foundation_model.generation.config import GenerationConfig
    from foundation_model.runtime.inference import InferenceRuntime

    base, adapter, expected = _trained_adapter(tmp_path)
    runtime = InferenceRuntime.from_checkpoint(base, adapter=adapter)
    status = runtime.status()
    assert status.model_name == "asble-debug+unit-adapter"
    assert status.adapter is not None and status.adapter["trained"] and status.to_dict()["adapter"]["name"] == "unit-adapter"
    backend_model = runtime.backend.model  # type: ignore[union-attr]
    assert torch.allclose(logits(backend_model), expected, atol=1e-6)
    result = runtime.complete(["abc"], GenerationConfig(max_new_tokens=3, do_sample=False, stop_on_eos=False))[0]
    assert len(result.token_ids) == 3
    with pytest.raises(CheckpointError, match="was made for base weights"):
        InferenceRuntime.from_checkpoint(save_base(tmp_path / "other", seed=2), adapter=adapter)


def test_chat_program_shows_the_adapter(tmp_path: Path) -> None:
    from foundation_model.chat_cli import build_parser, run_chat

    base, adapter, _ = _trained_adapter(tmp_path)
    args = build_parser().parse_args(["--model", str(base), "--adapter", str(adapter), "--max-new-tokens", "2",
                                      "--threads", "1"])
    out = io.StringIO()
    assert run_chat(args, stdin=io.StringIO("What is 1 + 1?\n/info\n"), out=out) == 0
    text = out.getvalue()
    assert "with adapter" in text and "Fine-tuned by this project: LoRA adapter unit-adapter (run unit, 3 steps" in text
    assert "model asble-debug+unit-adapter" in text


def test_a_merged_copy_of_random_weights_stays_labelled_random(tmp_path: Path) -> None:
    from foundation_model.adapters.merge import merge_adapter
    from foundation_model.chat_cli import describe_origin

    base, adapter, expected = _trained_adapter(tmp_path)
    before = sha256_file(base / "model.pt")
    meta = merge_adapter(base, adapter, tmp_path / "merged")
    assert sha256_file(base / "model.pt") == before  # the .pt weights were mapped copy-on-write
    merged = load_checkpoint(tmp_path / "merged")
    assert torch.allclose(logits(merged.model), expected, atol=1e-5)
    assert meta.status.value == "random_init" and not merged.metadata.status.is_trained
    lines = describe_origin(meta)
    assert lines[0] == "Weights status: random_init (not a trained assistant)."
    assert "Fine-tuned by this project: LoRA adapter unit-adapter (run unit, 3 steps) merged into the weights." in lines
