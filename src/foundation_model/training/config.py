"""Training-run configuration (torch-free).

A training run needs its *own* YAML file, separate from the model profile.  The shipped
files under ``configs/training/`` are **templates** (``template: true``): the approval gate
refuses templates, so copying and completing one is a deliberate, explicit owner action.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from foundation_model.adapters.config import LoRAConfig
from foundation_model.core.config import (
    OMIT_IF_NONE,
    apply_overrides,
    find_config_dir,
    from_dict,
    load_yaml,
    resolve_config_path,
    stable_hash,
    to_plain,
)
from foundation_model.core.errors import ConfigError

StageName = Literal["pretraining", "sft", "preference", "rl", "tokenizer"]
PrecisionName = Literal["fp32", "bf16", "fp16"]


@dataclass
class HardwareBudget:
    """Upper bounds the owner accepts for a run.  All limits must be set explicitly.

    ``max_cost_usd`` may be ``0`` only for ``local_hardware: true`` runs.  The trainer
    stops (saving a checkpoint) when ``max_wall_clock_hours`` or ``max_device_hours`` is
    reached, or when the process's resident memory exceeds ``max_memory_gib``.  The trainer
    does not meter money: ``max_cost_usd`` records what the owner accepted, and the device-hour
    limit is what bounds the spend on rented hardware.
    """

    device_type: Literal["cpu", "cuda", "mps", "unspecified"] = "unspecified"
    accelerator_model: str = ""
    max_devices: int = 0
    max_nodes: int = 1
    max_wall_clock_hours: float = 0.0
    max_device_hours: float = 0.0
    max_cost_usd: float | None = None
    local_hardware: bool = True
    max_threads: int = 0  # torch intra-op threads; 0 keeps the PyTorch default
    max_memory_gib: float = 0.0  # 0 = no limit; otherwise stop gracefully above this RSS

    def problems(self) -> list[str]:
        issues = []
        if self.device_type == "unspecified":
            issues.append("hardware_budget.device_type is unspecified")
        if self.max_devices < 1:
            issues.append("hardware_budget.max_devices must be >= 1")
        if self.max_nodes < 1:
            issues.append("hardware_budget.max_nodes must be >= 1")
        if self.max_wall_clock_hours <= 0:
            issues.append("hardware_budget.max_wall_clock_hours must be > 0")
        if self.max_device_hours <= 0:
            issues.append("hardware_budget.max_device_hours must be > 0")
        if self.max_cost_usd is None:
            issues.append("hardware_budget.max_cost_usd must be set (0 is allowed only for local hardware)")
        elif self.max_cost_usd < 0 or (self.max_cost_usd == 0 and not self.local_hardware):
            issues.append("hardware_budget.max_cost_usd must be > 0 for non-local hardware")
        if self.device_type in ("cuda", "mps") and not self.accelerator_model.strip():
            issues.append("hardware_budget.accelerator_model must name the accelerator (e.g. 'A100-80GB')")
        if self.max_threads < 0:
            issues.append("hardware_budget.max_threads must be >= 0 (0 = PyTorch default)")
        if self.max_memory_gib < 0:
            issues.append("hardware_budget.max_memory_gib must be >= 0 (0 = no limit)")
        return issues


@dataclass
class MixtureComponent:
    """One dataset in a weighted training mixture (sampled with probability ~ weight)."""

    manifest: str
    weight: float = 1.0
    name: str = ""


@dataclass
class DatasetConfig:
    """Datasets used by the run, by local manifest path (see :mod:`foundation_model.data.manifests`)."""

    train_manifest: str | None = None
    validation_manifest: str | None = None
    format: Literal["text", "jsonl", "conversations", "preferences", "packed"] = "jsonl"
    text_field: str = "text"
    max_documents: int | None = None
    # Record formats: shuffle with a seeded buffer of this many records, reseeded every
    # epoch (0 = read records in manifest order).  Packed shards are always shuffled.
    shuffle_buffer: int = 0
    # Weighted mixture of several manifests, used instead of train_manifest.
    mixture: list[MixtureComponent] = field(default_factory=list)
    # Record formats: right-pad every batch to a multiple of this many tokens (None = pad only
    # to the longest example).  The extra positions are masked out of the loss, so the loss is
    # unchanged; on CPU, a few repeated, aligned shapes run faster than many distinct lengths.
    pad_to_multiple_of: int | None = field(default=None, metadata={OMIT_IF_NONE: True})


@dataclass
class OptimizerConfig:
    name: Literal["adamw"] = "adamw"
    learning_rate: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    fused: bool = False


@dataclass
class SchedulerConfig:
    type: Literal["cosine", "linear", "constant", "wsd"] = "cosine"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    decay_fraction: float = 0.2  # wsd: fraction of steps spent decaying


@dataclass
class CheckpointConfig:
    every_steps: int = 1000
    keep_last: int = 3  # periodic checkpoints kept; "original" and "best" are never rotated away
    save_optimizer: bool = True
    save_original: bool = True  # save the starting weights (step 0) as the protected "original"
    track_best: bool = True  # keep the checkpoint with the lowest validation loss as "best"


@dataclass
class MonitorConfig:
    """Thresholds for training-health warnings (see :mod:`foundation_model.training.monitor`)."""

    grad_norm_explode: float = 100.0  # pre-clip gradient norm above this -> exploding_gradient
    grad_norm_vanish: float = 1e-7  # below this -> vanishing_gradient
    loss_spike_factor: float = 2.0  # loss > factor x recent median -> loss_spike
    loss_window: int = 50  # steps in the recent-loss window
    stop_after_explosions: int = 0  # 0 = warn only; N = stop after N consecutive explosions


@dataclass
class DistributedConfig:
    strategy: Literal["none", "ddp", "fsdp2"] = "none"
    world_size: int = 1
    backend: Literal["nccl", "gloo"] = "nccl"


@dataclass
class TrainingConfig:
    """Complete specification of one training run."""

    template: bool = True
    run_id: str = ""
    stage: StageName = "pretraining"
    description: str = ""
    model: str = "debug"
    tokenizer: str = "byte_level"
    output_dir: str = ""
    seed: int = 1234
    max_steps: int = 0
    seq_len: int = 512
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    precision: PrecisionName = "bf16"
    grad_clip: float = 1.0
    eval_every_steps: int = 500
    eval_max_batches: int = 50
    log_every_steps: int = 10
    resume_from: str | None = None
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    hardware_budget: HardwareBudget = field(default_factory=HardwareBudget)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    data: DatasetConfig = field(default_factory=DatasetConfig)
    # Optional z-loss (PaLM) on the softmax normalizer; 0 disables it.
    z_loss_weight: float = 0.0
    # Stop after this many consecutive non-finite losses.
    max_nonfinite_steps: int = 3
    # Preference optimization (DPO) settings; ignored by other stages.
    dpo_beta: float = 0.1
    # Tokenizer stage: which tokenizer profile to train.
    tokenizer_profile: str | None = None
    # Low-rank adaptation: train small adapter matrices on the frozen checkpoint named by
    # resume_from, and save adapter-only checkpoints.  Unset, it is left out of the config's
    # hash, so configurations written before it existed keep their sha256 (and approvals).
    lora: LoRAConfig | None = field(default=None, metadata={OMIT_IF_NONE: True})
    # Load a checkpoint above the large-model guard (2 billion parameters), such as the max
    # profile's 4B model, as resume_from.  Only the run's own configuration can ask for it, so
    # its approval (which names the config's sha256) covers it.  Unset, it is left out of the
    # hash, so configurations written before it existed keep their sha256 (and approvals).
    allow_large_model: bool | None = field(default=None, metadata={OMIT_IF_NONE: True})

    # ------------------------------------------------------------------ checks
    def structural_problems(self) -> list[str]:
        """Problems that make the config unusable regardless of approval."""
        issues = []
        if self.max_steps < 0:
            issues.append("max_steps must be >= 0")
        for name in ("seq_len", "micro_batch_size", "gradient_accumulation_steps", "log_every_steps"):
            if getattr(self, name) < 1:
                issues.append(f"{name} must be >= 1")
        if self.grad_clip < 0:
            issues.append("grad_clip must be >= 0 (0 disables clipping)")
        if self.optimizer.learning_rate <= 0:
            issues.append("optimizer.learning_rate must be > 0")
        if not 0 <= self.scheduler.min_lr_ratio <= 1:
            issues.append("scheduler.min_lr_ratio must be in [0, 1]")
        if self.scheduler.warmup_steps < 0:
            issues.append("scheduler.warmup_steps must be >= 0")
        if self.distributed.world_size < 1:
            issues.append("distributed.world_size must be >= 1")
        if self.distributed.strategy == "none" and self.distributed.world_size != 1:
            issues.append("distributed.strategy 'none' requires world_size 1")
        if self.checkpoint.every_steps < 1 or self.checkpoint.keep_last < 1:
            issues.append("checkpoint.every_steps and checkpoint.keep_last must be >= 1")
        if self.stage == "tokenizer" and not self.tokenizer_profile:
            issues.append("tokenizer stage requires tokenizer_profile")
        if self.dpo_beta <= 0:
            issues.append("dpo_beta must be > 0")
        if self.z_loss_weight < 0:
            issues.append("z_loss_weight must be >= 0")
        if self.max_nonfinite_steps < 1:
            issues.append("max_nonfinite_steps must be >= 1")
        if self.lora is not None:
            issues.extend(self.lora.problems())
            if self.stage not in ("pretraining", "sft"):
                issues.append("lora is supported for the pretraining and sft stages")
            if not self.resume_from:
                issues.append("lora needs resume_from (the frozen base checkpoint the adapters are trained on)")
            if self.distributed.world_size != 1:
                issues.append("lora training runs in one process (distributed.world_size 1)")
        if self.data.shuffle_buffer < 0:
            issues.append("data.shuffle_buffer must be >= 0")
        if self.data.pad_to_multiple_of is not None:
            if not 1 <= self.data.pad_to_multiple_of <= 1024:
                issues.append("data.pad_to_multiple_of must be in 1..1024")
            elif self.seq_len % self.data.pad_to_multiple_of:
                issues.append("data.pad_to_multiple_of must divide seq_len, so that padded batches never exceed it")
            if self.data.format == "packed":
                issues.append("data.pad_to_multiple_of applies to record formats, not packed shards")
        if self.data.mixture:
            if self.data.train_manifest:
                issues.append("set either data.train_manifest or data.mixture, not both")
            for i, comp in enumerate(self.data.mixture):
                if not comp.manifest.strip():
                    issues.append(f"data.mixture[{i}].manifest is empty")
                if not (comp.weight > 0 and math.isfinite(comp.weight)):
                    issues.append(f"data.mixture[{i}].weight must be a positive number")
        m = self.monitor
        if not (m.grad_norm_explode > m.grad_norm_vanish >= 0):
            issues.append("monitor: need grad_norm_explode > grad_norm_vanish >= 0")
        if m.loss_spike_factor <= 1 or m.loss_window < 5 or m.stop_after_explosions < 0:
            issues.append("monitor: need loss_spike_factor > 1, loss_window >= 5, stop_after_explosions >= 0")
        expected = {
            "pretraining": ("text", "jsonl", "packed"),
            "sft": ("conversations",),
            "preference": ("preferences",),
            "rl": ("conversations",),
            "tokenizer": ("text", "jsonl"),
        }[self.stage]
        if self.data.format not in expected:
            issues.append(f"stage {self.stage!r} needs data.format in {expected}, got {self.data.format!r}")
        return issues

    def readiness_problems(self) -> list[str]:
        """Problems that block an *approved* run (templates, missing budget or data)."""
        issues = []
        if self.template:
            issues.append("this is a template configuration (template: true); create a dedicated run config")
        if not self.run_id.strip():
            issues.append("run_id must be set")
        if not self.output_dir.strip() and self.stage != "tokenizer":
            issues.append("output_dir must be set")
        if self.max_steps < 1 and self.stage != "tokenizer":
            issues.append("max_steps must be >= 1")
        issues.extend(self.hardware_budget.problems())
        if not self.data.train_manifest and not self.data.mixture:
            issues.append("data.train_manifest (or data.mixture) must reference local dataset manifests")
        return issues + self.structural_problems()

    # ------------------------------------------------------------------ identity / io
    @property
    def tokens_per_step(self) -> int:
        return self.seq_len * self.micro_batch_size * self.gradient_accumulation_steps * self.distributed.world_size

    def train_manifests(self) -> list[tuple[str, float]]:
        """``(manifest, weight)`` pairs: the mixture, or the single training manifest."""
        if self.data.mixture:
            return [(c.manifest, c.weight) for c in self.data.mixture]
        return [(self.data.train_manifest, 1.0)] if self.data.train_manifest else []

    def sha256(self) -> str:
        return stable_hash(self)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)

    def resolve_path(self, value: str | None) -> Path | None:
        """Resolve a config-relative path against the repository root."""
        if not value:
            return None
        path = Path(value).expanduser()
        return path if path.is_absolute() else (find_config_dir().parent / path)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingConfig:
        config = from_dict(cls, data)
        problems = config.structural_problems()
        if problems:
            raise ConfigError("invalid training config: " + "; ".join(problems))
        return config


def load_training_config(name_or_path: str | Path, overrides: Sequence[str] | None = None) -> TrainingConfig:
    data = apply_overrides(load_yaml(resolve_config_path(name_or_path, "training")), overrides)
    if "training" in data and len(data) == 1:
        data = data["training"]
    return TrainingConfig.from_dict(data)
