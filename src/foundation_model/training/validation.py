"""Pre-training validation report (``fm train validate``) — static checks only.

Validation never trains, never reads the dataset contents and never allocates the model:
it checks the configuration, resolves the model and tokenizer, inspects the dataset
manifest (license review and authorization included), estimates memory and compute, and
builds the model on PyTorch's ``meta`` device (no memory) to confirm it constructs and that
its parameter count matches the analytic count.  The approval gate requires a *passing*
report for the same configuration hash, produced within the last 7 days.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.core.config import load_model_config
from foundation_model.core.device import describe_hardware, torch_available
from foundation_model.core.estimates import (
    count_parameters,
    format_bytes,
    format_count,
    training_flops_per_token,
    training_memory_estimate,
)
from foundation_model.core.metadata import framework_info, utc_now_iso
from foundation_model.data.manifests import DatasetManifest
from foundation_model.training.config import TrainingConfig

REPORT_FORMAT_VERSION = 1


@dataclass
class ValidationCheck:
    name: str
    passed: bool
    detail: str = ""
    severity: str = "error"  # "error" blocks the run; "warning" is informational


@dataclass
class ValidationReport:
    run_id: str
    stage: str
    config_sha256: str
    created_at: str = field(default_factory=utc_now_iso)
    checks: list[ValidationCheck] = field(default_factory=list)
    estimates: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=describe_hardware)
    software: dict[str, str] = field(default_factory=framework_info)
    format_version: int = REPORT_FORMAT_VERSION

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")

    def add(self, name: str, passed: bool, detail: str = "", severity: str = "error") -> None:
        self.checks.append(ValidationCheck(name, bool(passed), detail, severity))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["passed"] = self.passed
        return data

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out

    def summary(self) -> str:
        lines = [f"Pre-training validation for run {self.run_id or '<unset>'} ({self.stage}): "
                 f"{'PASSED' if self.passed else 'FAILED'}"]
        for c in self.checks:
            mark = "ok  " if c.passed else ("FAIL" if c.severity == "error" else "warn")
            lines.append(f"  [{mark}] {c.name}" + (f" — {c.detail}" if c.detail and not c.passed else ""))
        lines.append("Validation is static: no training was started (data files are read only to check "
                     "hashes, with --verify-hashes).")
        return "\n".join(lines)


def _manifest_checks(report: ValidationReport, config: TrainingConfig, verify_hashes: bool) -> None:
    manifests = config.train_manifests()
    if not manifests:
        report.add("training data manifest", False, "set data.train_manifest or data.mixture")
        return
    for raw, _weight in manifests:
        path = config.resolve_path(raw)
        tag = "" if len(manifests) == 1 else f" [{raw}]"
        try:
            manifest = DatasetManifest.load(path)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001 - report, never raise
            report.add(f"training data manifest{tag}", False, f"{path}: {exc}")
            continue
        problems = manifest.problems(check_files=True, verify_hashes=verify_hashes)
        report.add(f"training data manifest is well-formed and its files exist{tag}", not problems, "; ".join(problems))
        licensing = manifest.training_problems()
        report.add(f"training data license reviewed and authorized for training{tag}", not licensing,
                   "; ".join(licensing))
        formats = {f.format for f in manifest.files}
        wanted = {"packed": {"tokens"}, "jsonl": {"jsonl", "csv", "parquet"}, "text": {"text"},
                  "conversations": {"conversations"}, "preferences": {"preferences"}}[config.data.format]
        report.add(f"manifest file formats match data.format{tag}", formats <= wanted,
                   f"manifest has {sorted(formats)}, data.format={config.data.format} expects {sorted(wanted)}")
        if not problems and formats - {"tokens"}:
            from foundation_model.data.personal_data import personal_data_problem

            try:
                personal = personal_data_problem(manifest, manifest_path=str(raw))
            except Exception as exc:  # noqa: BLE001 - report, never raise
                personal = f"the records could not be scanned: {exc}"
            report.add(f"training data holds no personal data the owner has not reviewed{tag}", personal is None,
                       personal or "")
    if config.data.validation_manifest:
        vpath = config.resolve_path(config.data.validation_manifest)
        try:
            vman = DatasetManifest.load(vpath)  # type: ignore[arg-type]
            vprob = vman.problems(check_files=True)
            report.add("validation data manifest", not vprob, "; ".join(vprob))
        except Exception as exc:  # noqa: BLE001 - recorded as a failed check
            report.add("validation data manifest", False, str(exc))
    else:
        report.add("validation data manifest", False, "no validation_manifest: evaluation during training is disabled",
                   severity="warning")


def _lora_checks(report: ValidationReport, config: TrainingConfig, model_config: Any, build_meta_model: bool) -> None:
    """A LoRA run trains adapters on the frozen checkpoint ``resume_from``."""
    from foundation_model.core.estimates import dtype_bytes
    from foundation_model.core.metadata import WeightsStatus
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    assert config.lora is not None
    src = config.resolve_path(config.resume_from)
    try:
        assert src is not None
        base_config, base_meta = read_checkpoint_metadata(src)
    except Exception as exc:  # noqa: BLE001 - recorded as a failed check
        report.add("lora base checkpoint is readable", False, str(exc))
        return
    report.add("lora base checkpoint is readable", True)
    report.add("lora base checkpoint has a weights SHA-256 (adapters record it)", bool(base_meta.weights_sha256),
               "metadata.json has no weights_sha256")
    if model_config is not None:
        report.add("lora base checkpoint matches the configured model", base_config.sha256() == model_config.sha256(),
                   f"resume_from holds model {base_config.name!r}; set model: to its config.yaml")
    report.add("lora base checkpoint holds trained weights", base_meta.status is WeightsStatus.TRAINED,
               f"weights_status is {base_meta.status.value}", severity="warning")
    if torch_available():  # the guard lives with the model, which needs torch (training does too)
        from foundation_model.architecture.model import language_model
        from foundation_model.core.estimates import count_parameters

        total, limit = count_parameters(base_config).total, language_model.LARGE_MODEL_PARAMETER_THRESHOLD
        report.add("lora base checkpoint is within the large-model guard, or the run asks for it",
                   total <= limit or bool(config.allow_large_model),
                   f"resume_from holds {format_count(total)} parameters, above the {format_count(limit)} "
                   "guard; set allow_large_model: true to train on it")
    if not (build_meta_model and torch_available()):
        return
    try:
        import torch

        from foundation_model.adapters.lora import attach_lora
        from foundation_model.architecture.model.language_model import FoundationLM

        with torch.device("meta"):
            meta_model = FoundationLM(base_config, init_weights=False)
        adapters = attach_lora(meta_model, config.lora)
    except Exception as exc:  # noqa: BLE001 - recorded as a failed check
        report.add("lora target layers exist in the model", False, repr(exc))
        return
    report.add("lora target layers exist in the model", True)
    trainable = adapters.num_parameters()
    frozen = meta_model.num_parameters()
    weight_bytes = dtype_bytes(str(base_meta.extras.get("dtype", "float32")))
    compute = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[config.precision]
    memory = training_memory_estimate(base_config, config.micro_batch_size, config.seq_len,
                                      activation_checkpointing=config.lora.activation_checkpointing, compute_dtype=compute)
    one_layer = training_memory_estimate(base_config, config.micro_batch_size, config.seq_len, compute_dtype=compute)
    recompute = one_layer.activations // max(base_config.num_layers, 1) if config.lora.activation_checkpointing else 0
    logits = config.micro_batch_size * config.seq_len * base_config.vocab_size * (2 + 4 + 4 + 4)
    total = int(frozen * weight_bytes + 16 * trainable + memory.activations + recompute + logits)
    report.estimates.update({
        "per_device_training_memory_bytes": total,
        "per_device_training_memory_human": format_bytes(total),
        "lora": {
            "trainable_parameters": trainable, "trainable_parameters_human": format_count(trainable),
            "frozen_parameters": frozen, "trainable_fraction": round(trainable / max(frozen, 1), 5),
            "adapted_layers": len(adapters.targets),
            "memory_breakdown_bytes": {
                "frozen_weights": int(frozen * weight_bytes), "adapter_weights_grads_adamw": 16 * trainable,
                "activations": memory.activations + recompute, "logits": logits},
            "adapter_checkpoint_bytes": 4 * trainable,
        },
        "note": "Analytic estimates (LoRA: frozen base in its stored precision, float32 adapter with AdamW; "
                "16-bit logits plus float32 copies and gradient); not measurements. Use `fm train preflight` to measure.",
    })


def validate_training_config(config: TrainingConfig, *, verify_hashes: bool = False, build_meta_model: bool = True) -> ValidationReport:
    report = ValidationReport(run_id=config.run_id, stage=config.stage, config_sha256=config.sha256())
    report.add("configuration is complete and not a template", not config.readiness_problems(),
               "; ".join(config.readiness_problems()))

    if config.stage == "rl":
        report.add("stage is implemented", False, "online RL is INTERFACE ONLY (no rollout engine or reward model)")

    # ---------------------------------------------------------------- tokenizer
    tokenizer = None
    if config.stage != "tokenizer":
        try:
            from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

            tokenizer = load_tokenizer(config.tokenizer)
            report.add("tokenizer resolves", True)
        except Exception as exc:  # noqa: BLE001 - recorded as a failed check
            report.add("tokenizer resolves", False, str(exc))
    else:
        report.add("tokenizer_profile is set", bool(config.tokenizer_profile), "tokenizer stage needs tokenizer_profile")

    # ---------------------------------------------------------------- model
    if config.stage != "tokenizer":
        try:
            model_config = load_model_config(config.model)
        except Exception as exc:  # noqa: BLE001 - recorded as a failed check
            report.add("model configuration resolves", False, str(exc))
            model_config = None
        if model_config is not None:
            report.add("model configuration resolves", True)
            params = count_parameters(model_config)
            report.add("seq_len <= model max_seq_len", config.seq_len <= model_config.max_seq_len,
                       f"seq_len {config.seq_len} > max_seq_len {model_config.max_seq_len}")
            if tokenizer is not None:
                report.add("tokenizer vocabulary fits the model", tokenizer.vocab_size <= model_config.vocab_size,
                           f"tokenizer {tokenizer.vocab_size} > model {model_config.vocab_size}")
            compute = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[config.precision]
            memory = training_memory_estimate(model_config, config.micro_batch_size, config.seq_len, compute_dtype=compute)
            tokens_total = config.max_steps * config.tokens_per_step
            flops = training_flops_per_token(model_config, config.seq_len) * tokens_total
            report.estimates.update({
                "parameters": params.total,
                "parameters_human": format_count(params.total),
                "per_device_training_memory_bytes": memory.total,
                "per_device_training_memory_human": format_bytes(memory.total),
                "memory_breakdown_bytes": memory.as_dict(),
                "tokens_per_step": config.tokens_per_step,
                "total_training_tokens": tokens_total,
                "total_training_flops": flops,
                "note": "Analytic estimates (unsharded AdamW, no activation checkpointing); not measurements.",
            })
            if config.distributed.world_size > config.hardware_budget.max_devices:
                report.add("world_size within hardware budget", False,
                           f"world_size {config.distributed.world_size} > max_devices {config.hardware_budget.max_devices}")
            if config.precision == "fp16" and config.hardware_budget.device_type != "cuda":
                report.add("precision supported on device", False, "fp16 training requires CUDA")
            if build_meta_model:
                if torch_available():
                    try:
                        import torch

                        from foundation_model.architecture.model.language_model import FoundationLM

                        with torch.device("meta"):
                            meta_model = FoundationLM(model_config, init_weights=False)
                        built = meta_model.num_parameters()
                        report.add("model builds on the meta device with the analytic parameter count",
                                   built == params.total, f"built {built} vs analytic {params.total}")
                    except Exception as exc:  # noqa: BLE001 - recorded as a failed check
                        report.add("model builds on the meta device with the analytic parameter count", False, repr(exc))
                else:
                    report.add("model builds on the meta device", False, "PyTorch is not installed", severity="warning")

    if config.lora is not None and config.stage != "tokenizer":
        _lora_checks(report, config, model_config, build_meta_model)

    # ---------------------------------------------------------------- data
    _manifest_checks(report, config, verify_hashes)

    # ---------------------------------------------------------------- output / resume
    out = config.resolve_path(config.output_dir)
    if out is not None and out.exists() and any(out.iterdir()) and not config.resume_from:
        report.add("output_dir is empty (or the run resumes)", False, f"{out} already contains files")
    if config.resume_from:
        rpath = config.resolve_path(config.resume_from)
        report.add("resume_from exists", bool(rpath and rpath.is_dir()), f"{rpath} not found")
    if config.stage == "preference":
        report.add("preference stage starts from a checkpoint", bool(config.resume_from),
                   "DPO needs resume_from (the SFT policy, also used as the frozen reference)")

    budget = config.hardware_budget
    if budget.max_wall_clock_hours * max(budget.max_devices, 1) > budget.max_device_hours > 0:
        report.add("device-hour budget covers the wall-clock budget", False,
                   "the run will stop at max_device_hours before max_wall_clock_hours", severity="warning")
    return report
