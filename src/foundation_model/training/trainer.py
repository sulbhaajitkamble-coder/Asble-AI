"""The training loop — LOCKED behind the approval gate.

:class:`Trainer` construction has no side effects.  :meth:`Trainer.run` performs pure
consistency checks and then calls :func:`~foundation_model.training.approval.begin_training_run`
**before** it builds a model, opens data, creates an optimizer or touches a device.  During
development (and always under the test harness) that call raises
:class:`~foundation_model.core.errors.TrainingLockedError`.

An approved run:

* saves the starting weights as the protected ``original`` checkpoint (step 0), periodic
  checkpoints (rotated), the protected ``best`` checkpoint (lowest validation loss) and a final
  checkpoint, so the starting model is never overwritten;
* resumes from its own ``latest`` checkpoint when restarted (``resume_from`` is only the
  starting point of a *new* run, e.g. the base model of a fine-tuning stage);
* trains only on data whose files match the sha256 their reviewed manifests record, writes the
  names, versions and hashes of its data to ``datasets.json``, and refuses to resume when they
  have changed since it started;
* stops gracefully, with a checkpoint, on ``fm train stop`` (a ``STOP`` file), SIGINT/SIGTERM,
  the wall-clock / device-hour / memory limits, out-of-memory, a dataset error, repeated
  non-finite losses or gradients (such steps are skipped, never applied) or, optionally,
  repeated gradient explosions;
* logs loss, perplexity, learning rate, pre-clip gradient norm, tokens/s and memory to
  ``metrics.jsonl`` and health warnings to ``warnings.jsonl``.

:func:`preflight` runs a few forward/backward passes on the real data pipeline **without an
optimizer** (no weight ever changes, nothing is saved) to check the data and measure speed
and memory for the run estimates.  It does not call the approval gate because it does not
train; it is bounded to at most 20 micro-batches.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import json
import math
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from foundation_model.adapters.lora import (
    LoRAAdapters,
    attach_lora,
    base_identity,
    check_base,
    set_activation_checkpointing,
)
from foundation_model.architecture.cpu_math import math_environment
from foundation_model.architecture.experts.load_balancing import AuxLossFreeBalancer
from foundation_model.architecture.experts.moe import MoEFeedForward
from foundation_model.architecture.model.language_model import FoundationLM
from foundation_model.conversation.chatml import chat_template_for
from foundation_model.core.config import load_model_config
from foundation_model.core.device import peak_memory_bytes, peak_memory_since_reset, reset_peak_memory
from foundation_model.core.errors import CheckpointError, ConfigError, DatasetError, TrainingLockedError
from foundation_model.core.metadata import utc_now_iso
from foundation_model.data.manifests import DatasetManifest
from foundation_model.data.packing import TokenShard
from foundation_model.runtime.model_loader import load_checkpoint, read_checkpoint_metadata
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer
from foundation_model.training import data as tdata
from foundation_model.training.approval import Stage, TrainingRequest, begin_training_run
from foundation_model.training.checkpointing import (
    STATE_FILE,
    TrainingProgress,
    checkpoint_for_role,
    latest_checkpoint,
    load_adapter_training_checkpoint,
    load_training_checkpoint,
    mark_checkpoint,
    read_progress,
    restore_rng_state,
    save_training_checkpoint,
)
from foundation_model.training.config import TrainingConfig
from foundation_model.training.control import StopController
from foundation_model.training.data_versions import dataset_labels, record_datasets
from foundation_model.training.distributed import DistributedContext, all_reduce_mean, init_process_group, wrap_model
from foundation_model.training.loss import IGNORE_INDEX, causal_lm_loss, dpo_loss, sequence_logprobs
from foundation_model.training.mixed_precision import autocast, make_grad_scaler, make_precision_plan
from foundation_model.training.monitor import (
    HealthMonitor,
    HealthWarning,
    ThroughputMeter,
    append_jsonl,
    current_rss_gib,
    memory_usage,
)
from foundation_model.training.optimizer import build_optimizer
from foundation_model.training.run_lock import hold_run_lock, refuse_if_active
from foundation_model.training.scheduler import build_scheduler

MAX_PREFLIGHT_MICRO_BATCHES = 20
MAX_PREFLIGHT_LONGEST = 5  # the run's largest micro-batches, measured for memory


@dataclass
class TrainingSummary:
    run_id: str
    stage: str
    steps_completed: int
    tokens_seen: int
    stopped_because: str
    final_checkpoint: str | None
    started_at: str
    finished_at: str = field(default_factory=utc_now_iso)
    last_loss: float | None = None
    best_checkpoint: str | None = None
    best_eval_loss: float | None = None
    original_checkpoint: str | None = None
    warnings: dict[str, int] = field(default_factory=dict)
    mean_tokens_per_second: float | None = None
    datasets: list[str] = field(default_factory=list)  # "train: NAME VERSION", ...; details in datasets.json


def micro_batch_weights(batches: list[dict[str, Any]], *, per_token: bool) -> list[float] | None:
    """Weights for accumulating the micro-batches of one optimizer step.

    The loss of a micro-batch is a mean over its target tokens.  When the micro-batches hold
    different numbers of target tokens (conversations of different lengths), each one is
    weighted by its share of the step's target tokens, so that every token counts the same and
    short examples are not over-weighted.  ``None`` means plain averaging (``1 / n``): used when
    every micro-batch holds the same number of target tokens (pre-training windows, where the
    two are identical) and for preference pairs, whose loss is per pair rather than per token.
    """
    if not per_token:
        return None
    counts = [int((b["labels"] != IGNORE_INDEX).sum()) for b in batches]
    total = sum(counts)
    if total == 0 or len(set(counts)) == 1:
        return None
    return [c / total for c in counts]


def run_chat_template(tokenizer: Any, base: Path | None) -> Any:
    """The chat template that a run's conversations are written in: the tokenizer's format,
    with the thinking mode recorded in the base checkpoint (``resume_from``), if any.

    The thinking mode decides how a Qwen3 model's last assistant turn is written (after its
    reasoning block, empty with thinking off), so that what is trained on follows the prompt
    the model answers from.  A base without recorded chat settings (or none) has none.
    """
    thinking = "none"
    if base is not None:
        try:
            _config, meta = read_checkpoint_metadata(base)
        except CheckpointError:
            meta = None  # not an inspectable checkpoint: the starting point reports the problem itself
        extras = meta.extras if meta is not None and isinstance(meta.extras, dict) else {}
        chat = extras.get("chat")
        if isinstance(chat, dict):
            thinking = str(chat.get("thinking", "none"))
    return chat_template_for(tokenizer, thinking=thinking)


def _load_base(cfg: TrainingConfig, loader: Callable[..., Any], path: Any, device: Any) -> Any:
    """Load a checkpoint for training; one above the large-model guard only when the run's own
    configuration says ``allow_large_model: true``."""
    from foundation_model.core.errors import LargeModelRefusedError

    try:
        return loader(path, device=device, allow_large_allocation=bool(cfg.allow_large_model))
    except LargeModelRefusedError as exc:
        raise ConfigError(f"{exc} To train on it on purpose, set allow_large_model: true in the run "
                          "configuration; its approval then covers it.") from exc


class Trainer:
    def __init__(self, config: TrainingConfig, request: TrainingRequest | None) -> None:
        self.config = config
        self.request = request  # stored only; nothing else happens here

    # ------------------------------------------------------------------ preconditions (pure)
    def _check_consistency(self) -> None:
        if self.request is None:
            raise TrainingLockedError("no approval request was supplied")
        if self.config.stage in ("tokenizer",):
            raise ConfigError("use `fm tokenizer train` for the tokenizer stage")
        if self.config.stage == "rl":
            raise NotImplementedError("online RL is INTERFACE ONLY: no rollout engine, reward model or verifier exists")
        if self.request.stage != Stage(self.config.stage):
            raise ConfigError("approval request stage does not match the training configuration")
        if self.request.config_sha256 != self.config.sha256():
            raise ConfigError("approval request was made for a different configuration (sha256 mismatch)")
        if self.request.run_id != self.config.run_id:
            raise ConfigError("approval request run_id does not match the configuration")
        if self.config.stage == "preference" and not self.config.resume_from:
            raise ConfigError("preference optimization needs resume_from (the starting / reference policy)")

    # ------------------------------------------------------------------ entry point
    def run(self) -> TrainingSummary:
        self._check_consistency()
        assert self.request is not None
        out_dir = self.config.resolve_path(self.config.output_dir)
        main = DistributedContext.from_env().is_main
        if main and out_dir is not None:
            refuse_if_active(out_dir)  # one run at a time, checked before the gate counts a run
        begin_training_run(self.request)  # raises TrainingLockedError unless every approval condition holds
        if not main or out_dir is None:
            return self._run_approved()
        with hold_run_lock(out_dir, run_id=str(self.config.run_id), config_sha256=self.config.sha256()):
            return self._run_approved()

    # ------------------------------------------------------------------ approved run
    def _starting_point(self, out_dir: Path, device: torch.device) -> tuple[Any, dict[str, Any] | None, int, int, Path | None, float]:  # pragma: no cover
        """``(model, training_state, step, tokens_seen, resumed_checkpoint, prior_elapsed_seconds)``."""
        cfg = self.config
        own = latest_checkpoint(out_dir)
        if own is not None:  # this run was interrupted: continue it
            loaded, state, progress = _load_base(cfg, load_training_checkpoint, own, device)
            if progress.run_id != cfg.run_id:
                raise ConfigError(f"{out_dir} holds checkpoints of run {progress.run_id!r}; use a new output_dir")
            return loaded.model, state, progress.step, progress.tokens_seen, own, progress.elapsed_seconds
        if cfg.resume_from:  # a new run starting from another run's (or an exported) checkpoint
            src = cfg.resolve_path(cfg.resume_from)
            assert src is not None
            if src.resolve().is_relative_to(out_dir.resolve()):
                raise ConfigError("resume_from must not be inside this run's output_dir (it would be overwritten)")
            loaded = _load_base(cfg, load_checkpoint, src, device) if not (src / STATE_FILE).is_file() \
                else _load_base(cfg, load_training_checkpoint, src, device)[0]
            return loaded.model, None, 0, 0, None, 0.0
        with torch.device(device):
            model = FoundationLM(load_model_config(cfg.model), seed=cfg.seed, allow_large_allocation=True)
        return model, None, 0, 0, None, 0.0

    def _lora_starting_point(self, out_dir: Path, device: torch.device) -> tuple[
            Any, LoRAAdapters, dict[str, Any], dict[str, Any] | None, int, int, Path | None, float]:
        """``(model, adapters, base, training_state, step, tokens_seen, resumed_checkpoint, prior_elapsed)``.

        The base checkpoint (``resume_from``) is loaded and frozen; new adapters are attached,
        or this run's latest adapter checkpoint is restored when the run was interrupted.
        """
        cfg = self.config
        assert cfg.lora is not None
        src = cfg.resolve_path(cfg.resume_from)
        if src is None:
            raise ConfigError("lora needs resume_from (the base checkpoint)")
        if src.resolve().is_relative_to(out_dir.resolve()):
            raise ConfigError("resume_from must not be inside this run's output_dir (it would be overwritten)")
        loaded = _load_base(cfg, load_checkpoint, src, device)
        model = loaded.model
        base = base_identity(loaded.metadata, cfg.resume_from)
        adapters = attach_lora(model, cfg.lora, seed=cfg.seed)
        set_activation_checkpointing(model, cfg.lora.activation_checkpointing)
        own = latest_checkpoint(out_dir)
        if own is None:
            return model, adapters, base, None, 0, 0, None, 0.0
        adapter_file, state, progress = load_adapter_training_checkpoint(own, device=device)
        if progress.run_id != cfg.run_id:
            raise ConfigError(f"{out_dir} holds checkpoints of run {progress.run_id!r}; use a new output_dir")
        check_base(adapter_file, loaded.metadata)
        adapters.load_adapter_state(adapter_file.state)
        return model, adapters, base, state, progress.step, progress.tokens_seen, own, progress.elapsed_seconds

    def _run_approved(self) -> TrainingSummary:  # pragma: no cover - never executed during development
        cfg = self.config
        started_at = utc_now_iso()
        ctx = DistributedContext.from_env()
        if ctx.world_size != cfg.distributed.world_size:
            raise ConfigError(f"launched with WORLD_SIZE={ctx.world_size}, config expects {cfg.distributed.world_size}")
        init_process_group(cfg.distributed, ctx)
        if cfg.hardware_budget.max_threads > 0:
            torch.set_num_threads(cfg.hardware_budget.max_threads)
        random.seed(cfg.seed + ctx.rank)
        np.random.seed(cfg.seed + ctx.rank)
        torch.manual_seed(cfg.seed + ctx.rank)

        device = self._device(ctx)
        plan = make_precision_plan(cfg.precision, device)
        out_dir = cfg.resolve_path(cfg.output_dir)
        assert out_dir is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = load_tokenizer(cfg.tokenizer)
        if ctx.is_main:
            (out_dir / f"run_config.{cfg.sha256()[:12]}.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
        # Before any model is loaded: the data must be authorized and unchanged since it was reviewed,
        # and a resumed run must still have the data it started with.
        datasets = self._dataset_versions(authorize=True)
        if ctx.is_main:
            record_datasets(out_dir, datasets, resuming=latest_checkpoint(out_dir) is not None)

        adapters: LoRAAdapters | None = None
        base: dict[str, Any] | None = None
        if cfg.lora is not None:  # frozen base + trainable low-rank adapters
            model, adapters, base, state, step, tokens_seen, resumed, prior_elapsed = self._lora_starting_point(out_dir, device)
        else:
            model, state, step, tokens_seen, resumed, prior_elapsed = self._starting_point(out_dir, device)
        model.train()
        if adapters is None:
            for p in model.parameters():
                p.requires_grad_(True)
        trainable = list(adapters.parameters()) if adapters is not None else list(model.parameters())
        reference = None
        if cfg.stage == "preference":
            reference = copy.deepcopy(model).eval()
            for p in reference.parameters():
                p.requires_grad_(False)
        wrapped = wrap_model(model, cfg.distributed, ctx)
        optimizer = build_optimizer(adapters if adapters is not None else model, cfg.optimizer)
        scheduler = build_scheduler(optimizer, cfg.scheduler, cfg.max_steps)
        scaler = make_grad_scaler(plan, device)
        if state is not None:
            if "optimizer" in state:
                optimizer.load_state_dict(state["optimizer"])
            if "scheduler" in state:
                scheduler.load_state_dict(state["scheduler"])
            if scaler is not None and "scaler" in state:
                scaler.load_state_dict(state["scaler"])
            restore_rng_state(state["rng"])

        train_batches = self._batches(tokenizer, cfg.train_manifests(), ctx, skip=step * cfg.gradient_accumulation_steps)
        balancer = AuxLossFreeBalancer(model.config.moe.aux_free_update_rate) if (
            model.config.moe.enabled and model.config.moe.balancing == "aux_free") else None
        moe_layers = {m.layer_idx: m for m in model.modules() if isinstance(m, MoEFeedForward)}
        metrics_path, warnings_path = out_dir / "metrics.jsonl", out_dir / "warnings.jsonl"
        budget = cfg.hardware_budget
        monitor = HealthMonitor(cfg.monitor, warmup_steps=cfg.scheduler.warmup_steps)
        meter = ThroughputMeter()
        t0 = time.monotonic() - prior_elapsed  # budgets count time across resumed processes
        last_loss: float | None = None
        last_eval: float | None = None
        nonfinite = 0
        stopped = "max_steps"
        final_ckpt: str | None = None
        last_saved: tuple[int, Path] | None = (step, resumed) if resumed is not None else None
        best = checkpoint_for_role(out_dir, "best")
        best_eval = read_progress(best).eval_loss if best is not None else None

        def warn(warning: HealthWarning) -> None:
            if ctx.is_main:
                append_jsonl(warnings_path, {**warning.to_dict(), "time": utc_now_iso()})
                print(f"WARNING step {warning.step} [{warning.kind}]: {warning.message}", flush=True)

        def save(reason: str, roles: Sequence[str] = ()) -> str | None:
            nonlocal last_saved
            if not ctx.is_main:
                return None
            if last_saved is not None and last_saved[0] == step:  # already saved at this step
                for role in roles:
                    mark_checkpoint(out_dir, role, last_saved[1].name)
                return str(last_saved[1])
            progress = TrainingProgress(cfg.run_id, cfg.stage, step, tokens_seen, cfg.sha256(),
                                        time.monotonic() - t0, last_loss, last_eval)
            record = {"reason": reason, "config": cfg.to_dict(), "warnings": dict(monitor.counts)}
            if step == 0:
                record["note"] = "starting weights before any update by this run"
                record["starting_point"] = cfg.resume_from or "random initialization"
                if adapters is not None:
                    record["note"] = "zero-initialised adapter before any update by this run (no effect on the base model)"
            path = save_training_checkpoint(out_dir, model=model, progress=progress,
                                            optimizer=optimizer if cfg.checkpoint.save_optimizer else None,
                                            scheduler=scheduler, scaler=scaler, tokenizer=tokenizer,
                                            keep_last=cfg.checkpoint.keep_last, training_record=record, roles=roles,
                                            adapters=adapters, base_checkpoint=base)
            last_saved = (step, path)
            return str(path)

        original: str | None = None
        if resumed is None and cfg.checkpoint.save_original:
            original = save("original", roles=("original",))
        stopper = StopController(out_dir).start()
        if stopper.archived:
            print(f"note: an earlier stop request was archived as {stopper.archived}", flush=True)
        try:
            while step < cfg.max_steps:
                elapsed_h = (time.monotonic() - t0) / 3600
                if elapsed_h >= budget.max_wall_clock_hours:
                    stopped = "wall_clock_budget"
                    break
                if elapsed_h * ctx.world_size >= budget.max_device_hours:
                    stopped = "device_hour_budget"
                    break
                request = stopper.stop_reason()
                flag = all_reduce_mean(torch.tensor(1.0 if request else 0.0, device=device), ctx)
                if float(flag) > 0:
                    stopped = request or "stop_requested:other_rank"
                    break
                rss = current_rss_gib()
                if budget.max_memory_gib > 0 and rss is not None and rss > budget.max_memory_gib:
                    warn(monitor.record(HealthWarning(step, "memory_limit", f"RSS {rss:.2f} GiB > limit {budget.max_memory_gib} GiB",
                                                      rss, budget.max_memory_gib)))
                    stopped = "memory_limit"
                    break
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                step_tokens = 0
                loads: dict[int, torch.Tensor] = {}
                try:
                    micro_batches = [next(train_batches) for _ in range(cfg.gradient_accumulation_steps)]
                    weights = micro_batch_weights(micro_batches, per_token=cfg.stage != "preference")
                    for micro, batch in enumerate(micro_batches):
                        sync = micro == cfg.gradient_accumulation_steps - 1
                        no_sync = getattr(wrapped, "no_sync", None)
                        with (contextlib.nullcontext() if sync or no_sync is None else no_sync()):
                            with autocast(plan, device):
                                loss, n_tokens, moe_aux = self._loss(wrapped, reference, batch, device)
                            scaled = loss / cfg.gradient_accumulation_steps if weights is None else loss * weights[micro]
                            (scaler.scale(scaled) if scaler else scaled).backward()
                        step_loss += (float(loss.detach()) / cfg.gradient_accumulation_steps if weights is None
                                      else float(loss.detach()) * weights[micro])
                        step_tokens += n_tokens
                        for aux in moe_aux:
                            loads[aux.layer_idx] = loads.get(aux.layer_idx, 0) + aux.tokens_per_expert.detach()
                except (torch.OutOfMemoryError, MemoryError) as exc:
                    optimizer.zero_grad(set_to_none=True)
                    gc.collect()
                    warn(monitor.record(HealthWarning(step, "out_of_memory", f"{type(exc).__name__}: {exc}"[:300])))
                    stopped = "out_of_memory"
                    break
                except DatasetError as exc:
                    warn(monitor.record(HealthWarning(step, "data_error", str(exc)[:300])))
                    stopped = "data_error"
                    break
                if not math.isfinite(step_loss):
                    for w in monitor.check_step(step + 1, step_loss, None):
                        warn(w)
                    optimizer.zero_grad(set_to_none=True)
                    nonfinite += 1
                    if nonfinite >= cfg.max_nonfinite_steps:
                        stopped = "non_finite_loss"
                        break
                    continue
                if scaler is not None:
                    scaler.unscale_(optimizer)
                max_norm = cfg.grad_clip if cfg.grad_clip > 0 else float("inf")
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm))  # pre-clip norm
                if scaler is None and not math.isfinite(grad_norm):
                    for w in monitor.check_step(step + 1, step_loss, grad_norm):
                        warn(w)
                    optimizer.zero_grad(set_to_none=True)
                    nonfinite += 1
                    if nonfinite >= cfg.max_nonfinite_steps:
                        stopped = "non_finite_gradient"
                        break
                    continue
                nonfinite = 0
                for w in monitor.check_step(step + 1, step_loss, grad_norm):
                    warn(w)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                if balancer is not None:
                    for idx, load in loads.items():
                        balancer.update(moe_layers[idx].router, load)
                step += 1
                tokens_seen += step_tokens * ctx.world_size
                meter.add(step_tokens * ctx.world_size)
                last_loss = float(all_reduce_mean(torch.tensor(step_loss, device=device), ctx))
                if ctx.is_main and step % cfg.log_every_steps == 0:
                    record: dict[str, Any] = {
                        "step": step, "loss": last_loss, "lr": scheduler.get_last_lr()[0], "grad_norm": grad_norm,
                        "grad_clipped": bool(cfg.grad_clip > 0 and grad_norm > cfg.grad_clip),
                        "tokens_seen": tokens_seen, "tokens_per_second": round(meter.window_rate(), 1),
                        "elapsed_s": round(time.monotonic() - t0, 1), **memory_usage(device.type), "time": utc_now_iso()}
                    if cfg.stage in ("pretraining", "sft"):
                        record["perplexity"] = math.exp(min(last_loss, 50.0))
                    append_jsonl(metrics_path, record)
                if monitor.should_stop_for_explosions:
                    stopped = "exploding_gradient"
                    break
                if cfg.data.validation_manifest and step % cfg.eval_every_steps == 0:
                    last_eval = self._evaluate(wrapped, reference, tokenizer, ctx, device, plan, metrics_path, step)
                    if cfg.checkpoint.track_best and last_eval is not None and (best_eval is None or last_eval < best_eval):
                        best_eval = last_eval
                        save("best_validation", roles=("best",))
                if step % cfg.checkpoint.every_steps == 0:
                    final_ckpt = save("periodic")
        finally:
            stopper.close()
        final_ckpt = save(stopped) or final_ckpt
        best = checkpoint_for_role(out_dir, "best")
        summary = TrainingSummary(cfg.run_id, cfg.stage, step, tokens_seen, stopped, final_ckpt, started_at,
                                  last_loss=last_loss, best_checkpoint=str(best) if best else None, best_eval_loss=best_eval,
                                  original_checkpoint=original or (str(c) if (c := checkpoint_for_role(out_dir, "original")) else None),
                                  warnings=dict(monitor.counts), mean_tokens_per_second=round(meter.overall_rate(), 1),
                                  datasets=dataset_labels(datasets))
        if ctx.is_main:
            (out_dir / "training_summary.json").write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")
        return summary

    # ------------------------------------------------------------------ helpers
    def _device(self, ctx: DistributedContext) -> torch.device:  # pragma: no cover
        kind = self.config.hardware_budget.device_type
        if kind == "cuda":
            return torch.device("cuda", ctx.local_rank)
        return torch.device(kind)

    def _loss(self, model: Any, reference: Any, batch: dict[str, Any], device: torch.device):  # type: ignore[no-untyped-def]
        cfg = self.config
        if cfg.stage == "preference":
            chosen, rejected = batch["chosen"], batch["rejected"]
            ids = torch.cat([chosen["input_ids"], rejected["input_ids"]]).to(device)
            labels = torch.cat([chosen["labels"], rejected["labels"]]).to(device)
            out = model(ids)
            logps = sequence_logprobs(out.logits, labels, shift=False)
            with torch.no_grad():
                ref_logps = sequence_logprobs(reference(ids).logits, labels, shift=False)
            n = chosen["input_ids"].shape[0]
            loss, _margins = dpo_loss(logps[:n], logps[n:], ref_logps[:n], ref_logps[n:], beta=cfg.dpo_beta)
            tokens = int((labels != -100).sum())
        else:
            ids, labels = batch["input_ids"].to(device), batch["labels"].to(device)
            out = model(ids)
            result = causal_lm_loss(out.logits, labels, shift=False, z_loss_weight=cfg.z_loss_weight)
            loss, tokens = result.loss, result.num_tokens
        if out.aux_loss is not None:
            loss = loss + out.aux_loss
        return loss, tokens, out.moe_aux

    def _manifest(self, manifest_path: str | None, *, authorize: bool) -> DatasetManifest:
        path = self.config.resolve_path(manifest_path)
        if path is None:
            raise ConfigError("no dataset manifest configured")
        manifest = DatasetManifest.load(path)
        problems = manifest.training_problems()
        if authorize and not problems:  # the files must be the ones that were reviewed
            problems = manifest.problems(check_files=True, verify_hashes=True)
        if authorize and not problems:
            from foundation_model.data.personal_data import personal_data_problem

            personal = personal_data_problem(manifest, manifest_path=str(path))
            problems = [personal] if personal else []
        if problems and authorize:
            raise TrainingLockedError(f"dataset {manifest.name!r} is not authorized for training: " + "; ".join(problems))
        return manifest

    def _dataset_versions(self, *, authorize: bool) -> dict[str, Any]:
        """The run's data: each manifest's name, version and file hashes (``DatasetManifest.version_record``).

        With ``authorize`` every manifest must pass the checks training applies (see ``_manifest``), the
        validation manifest included, because evaluation reads it the same way."""
        cfg = self.config
        train = []
        for raw, weight in cfg.train_manifests():
            manifest = self._manifest(raw, authorize=authorize)
            train.append({"weight": weight, **manifest.version_record(cfg.resolve_path(raw))})  # type: ignore[arg-type]
        validation = None
        if cfg.data.validation_manifest:
            manifest = self._manifest(cfg.data.validation_manifest, authorize=authorize)
            validation = manifest.version_record(cfg.resolve_path(cfg.data.validation_manifest))  # type: ignore[arg-type]
        return {"train": train, "validation": validation}

    def _single_stream(self, tokenizer: Any, manifest: DatasetManifest, ctx: DistributedContext, *,
                       infinite: bool, seed: int, shuffle: bool) -> Iterator[Any]:
        cfg = self.config
        max_tokens = cfg.seq_len + 1
        epoch = 0
        while True:
            produced = 0
            if cfg.data.format == "packed":
                shards = [TokenShard(manifest.resolve(f)) for f in manifest.files]
                for ex in tdata.shard_windows(shards, cfg.seq_len, seed=seed + epoch, rank=ctx.rank, world_size=ctx.world_size):
                    produced += 1
                    yield ex
            else:
                records: Iterator[dict] = tdata.record_stream(manifest, rank=ctx.rank, world_size=ctx.world_size,
                                                             max_records=cfg.data.max_documents)
                if shuffle and cfg.data.shuffle_buffer > 1:
                    records = tdata.buffer_shuffle(records, cfg.data.shuffle_buffer, seed=[seed, epoch])
                if cfg.data.format in ("jsonl", "text"):
                    field_name = manifest.text_field or cfg.data.text_field
                    examples: Iterator[Any] = tdata.packed_text_windows(
                        (r.get(field_name, r.get("text", "")) for r in records), tokenizer, cfg.seq_len)
                elif cfg.data.format == "conversations":
                    template = run_chat_template(tokenizer, cfg.resolve_path(cfg.resume_from))
                    examples = (tdata.conversation_example(r, template, max_tokens) for r in records)
                else:  # preferences
                    template = run_chat_template(tokenizer, cfg.resolve_path(cfg.resume_from))
                    examples = (tdata.preference_example(r, template, max_tokens) for r in records)
                for ex in examples:
                    produced += ex is not None
                    yield ex
            if produced == 0:
                raise DatasetError(f"dataset {manifest.name!r} produced no usable examples in a full pass "
                                   f"(empty, or every example longer than seq_len={cfg.seq_len})")
            epoch += 1
            if not infinite:
                return

    def _example_stream(self, tokenizer: Any, manifests: Sequence[tuple[str | None, float]], ctx: DistributedContext, *,
                        infinite: bool, authorize: bool, shuffle: bool) -> Iterator[Any]:
        loaded = [self._manifest(path, authorize=authorize) for path, _w in manifests]
        streams = [self._single_stream(tokenizer, m, ctx, infinite=infinite, seed=self.config.seed + 7919 * i, shuffle=shuffle)
                   for i, m in enumerate(loaded)]
        if len(streams) == 1:
            yield from streams[0]
            return
        yield from tdata.interleave_by_weight(streams, [w for _p, w in manifests], seed=self.config.seed,
                                              names=[m.name for m in loaded])

    def _batches(self, tokenizer: Any, manifests: Sequence[tuple[str | None, float]], ctx: DistributedContext, *,
                 skip: int = 0, infinite: bool = True, authorize: bool = True, shuffle: bool = True,
                 drop_last: bool = True) -> Iterator[dict[str, Any]]:
        pad = tokenizer.pad_id
        multiple = self.config.data.pad_to_multiple_of
        examples = self._example_stream(tokenizer, manifests, ctx, infinite=infinite, authorize=authorize, shuffle=shuffle)
        for i, group in enumerate(tdata.batches(examples, self.config.micro_batch_size, drop_last=drop_last)):
            if i < skip:  # resume: fast-forward the deterministic stream
                continue
            if self.config.stage == "preference":
                yield {"chosen": tdata.collate([g.chosen for g in group], pad, pad_to_multiple_of=multiple),
                       "rejected": tdata.collate([g.rejected for g in group], pad, pad_to_multiple_of=multiple)}
            else:
                yield tdata.collate(group, pad, pad_to_multiple_of=multiple)

    @torch.no_grad()
    def _evaluate(self, model: Any, reference: Any, tokenizer: Any, ctx: DistributedContext, device: torch.device,
                  plan: Any, metrics_path: Path | None, step: int, *, authorize: bool = True) -> float | None:
        """Mean validation loss over at most ``eval_max_batches`` batches (logged when a path is given)."""
        cfg = self.config
        model.eval()
        losses, counts = [], []
        try:
            batches = self._batches(tokenizer, [(cfg.data.validation_manifest, 1.0)], ctx, infinite=False,
                                    authorize=authorize, shuffle=False, drop_last=False)
            for i, batch in enumerate(batches):
                if i >= cfg.eval_max_batches:
                    break
                with autocast(plan, device):
                    loss, n_tokens, _aux = self._loss(model, reference, batch, device)
                losses.append(float(loss))
                counts.append(n_tokens)
        finally:
            model.train()
        if not losses:
            return None
        # Per token, as in training: batches of conversations hold different numbers of target tokens.
        per_token = cfg.stage != "preference" and len(set(counts)) > 1 and sum(counts) > 0
        mean = float(np.average(losses, weights=counts)) if per_token else float(np.mean(losses))
        if ctx.is_main and metrics_path is not None:
            record: dict[str, Any] = {"step": step, "eval_loss": mean, "eval_batches": len(losses), "time": utc_now_iso()}
            if cfg.stage in ("pretraining", "sft"):
                record["eval_perplexity"] = math.exp(min(mean, 50.0))
            append_jsonl(metrics_path, record)
        return mean


# --------------------------------------------------------------------------------------
# Preflight: measure the real pipeline without training
# --------------------------------------------------------------------------------------


def _weights_fingerprint(module: torch.nn.Module) -> str:
    """SHA-256 of every parameter's name, shape, dtype and bytes: any change to any weight changes it.

    It reads the weights where they are: a parameter is copied only if it is not contiguous or not
    on the CPU, one parameter at a time (summing float64 copies, as this once did, held two float64
    copies of the largest weight: 6 GiB for qwen3-4b's embedding)."""
    digest = hashlib.sha256()
    with torch.no_grad():
        for name, p in module.named_parameters():
            flat = p.detach().cpu().contiguous().reshape(-1)
            digest.update(f"{name}|{tuple(p.shape)}|{p.dtype}|".encode())
            if flat.numel():
                digest.update(flat.view(torch.uint8).numpy())
    return digest.hexdigest()


def _micro_batch_size(batch: dict[str, Any]) -> tuple[int, int]:
    """A micro-batch's input tokens (both sides of a preference pair) and its width."""
    parts = [batch["chosen"], batch["rejected"]] if "chosen" in batch else [batch]
    return sum(int(p["input_ids"].numel()) for p in parts), max(int(p["input_ids"].shape[-1]) for p in parts)


def _largest_micro_batches(trainer: Trainer, tokenizer: Any, ctx: DistributedContext,
                           count: int) -> tuple[list[tuple[tuple[int, int], dict[str, Any]]], dict[str, Any]]:
    """The ``count`` largest micro-batches of one pass over the training data, unshuffled, by input
    tokens and then width, and the spread of the micro-batches' sizes in input tokens.

    The largest is also the largest any shuffled order makes: the micro-batch that holds the
    longest example is padded to it either way."""
    sizes: list[int] = []
    largest: list[tuple[tuple[int, int], dict[str, Any]]] = []
    for batch in trainer._batches(tokenizer, trainer.config.train_manifests(), ctx, infinite=False, authorize=False,
                                  shuffle=False, drop_last=False):
        size = _micro_batch_size(batch)
        sizes.append(size[0])
        if count and (len(largest) < count or size > largest[-1][0]):
            largest = sorted([*largest, (size, batch)], key=lambda item: item[0], reverse=True)[:count]
    ordered = sorted(sizes)
    spread = {"micro_batches": len(ordered), "mean": round(float(np.mean(ordered)), 1) if ordered else None,
              "median": ordered[len(ordered) // 2] if ordered else None,
              "p90": ordered[int(0.9 * len(ordered))] if ordered else None, "max": ordered[-1] if ordered else None}
    return largest, spread


def preflight(config: TrainingConfig, *, micro_batches: int = 3, device: str | None = None,
              longest: int = 2) -> dict[str, Any]:
    """Forward/backward passes on the run's data with **no optimizer**; returns measurements and estimates.

    Weights are never updated (checked with a SHA-256 of every weight before and after) and nothing
    is written.  Dataset authorization problems are reported, not enforced: no training happens.
    The memory figures separate the passes from the loading: on Linux the peak mark is reset once the
    model has loaded, so ``peak_rss_gib_during_passes`` is the most memory held while the passes ran.
    The passes are timed on the run's first micro-batches; for memory, the ``longest`` largest
    micro-batches of the whole training set are passed too (one pass over the data finds them; not
    for pretraining, whose micro-batches are all ``seq_len`` long; 0 skips them and that pass).
    """
    if not 1 <= micro_batches <= MAX_PREFLIGHT_MICRO_BATCHES:
        raise ConfigError(f"micro_batches must be in 1..{MAX_PREFLIGHT_MICRO_BATCHES}")
    if not 0 <= longest <= MAX_PREFLIGHT_LONGEST:
        raise ConfigError(f"longest must be in 0..{MAX_PREFLIGHT_LONGEST}")
    cfg = config
    if cfg.stage in ("tokenizer", "rl"):
        raise ConfigError(f"preflight supports pretraining, sft and preference, not {cfg.stage!r}")
    if not cfg.train_manifests():
        raise ConfigError("preflight needs data.train_manifest or data.mixture")
    report: dict[str, Any] = {
        "note": "PREFLIGHT ONLY: no optimizer was created and no weight was updated; nothing was saved",
        "run_id": cfg.run_id, "config_sha256": cfg.sha256(), "stage": cfg.stage,
        "readiness_problems": cfg.readiness_problems(),
    }
    trainer = Trainer(cfg, request=None)
    report["dataset_authorization_problems"] = {}
    for path, _w in cfg.train_manifests():
        manifest = trainer._manifest(path, authorize=False)
        report["dataset_authorization_problems"][str(path)] = (
            manifest.training_problems() + manifest.problems(check_files=True, verify_hashes=True))
    report["datasets"] = trainer._dataset_versions(authorize=False)
    kind = device or cfg.hardware_budget.device_type
    if kind == "unspecified" or (kind == "cuda" and not torch.cuda.is_available()):
        kind = "cpu"
    dev = torch.device(kind)
    plan = make_precision_plan(cfg.precision, dev)
    tokenizer = load_tokenizer(cfg.tokenizer)
    adapters: LoRAAdapters | None = None
    if cfg.resume_from:
        src = cfg.resolve_path(cfg.resume_from)
        assert src is not None
        model = _load_base(cfg, load_checkpoint, src, dev).model
        if cfg.lora is not None:
            adapters = attach_lora(model, cfg.lora, seed=cfg.seed)
            set_activation_checkpointing(model, cfg.lora.activation_checkpointing)
    else:
        with torch.device(dev):
            model = FoundationLM(load_model_config(cfg.model), seed=cfg.seed)  # refuses > 2B parameters
    reference = copy.deepcopy(model).eval() if cfg.stage == "preference" else None
    model.train()
    params = model.num_parameters()
    trainable_params = adapters.num_parameters() if adapters is not None else params
    before = (_weights_fingerprint(model), _weights_fingerprint(adapters) if adapters is not None else None)
    ctx = DistributedContext()
    batches = trainer._batches(tokenizer, cfg.train_manifests(), ctx, authorize=False)
    largest, spread = (_largest_micro_batches(trainer, tokenizer, ctx, longest)
                       if longest and cfg.stage != "pretraining" else ([], None))
    peak_before_passes = peak_memory_bytes() or 0  # loading the model, the fingerprint and the scan
    passes_peak_measured = reset_peak_memory()  # Linux: from here on, the passes' own peak

    def forward_backward(batch: dict[str, Any]) -> tuple[float, float, int]:
        start = time.perf_counter()
        with autocast(plan, dev):
            loss, n_tokens, _aux = trainer._loss(model, reference, batch, dev)
        (loss / cfg.gradient_accumulation_steps).backward()
        model.zero_grad(set_to_none=True)
        if adapters is not None:
            adapters.zero_grad(set_to_none=True)
        return time.perf_counter() - start, float(loss.detach()), n_tokens

    times, label_tokens, input_tokens, losses, measured = [], [], [], [], []
    for i in range(micro_batches + 1):  # the first micro-batch is an untimed warm-up
        batch = next(batches)
        elapsed, loss_value, n_tokens = forward_backward(batch)
        losses.append(loss_value)
        if i > 0:
            measured.append(batch)
            times.append(elapsed)
            label_tokens.append(n_tokens)
            ids = batch["chosen"]["input_ids"] if cfg.stage == "preference" else batch["input_ids"]
            input_tokens.append(int(ids.numel()))
        if not math.isfinite(loss_value):
            report.setdefault("problems", []).append(f"micro-batch {i}: non-finite loss {loss_value}")
    # The same micro-batches again: CPU kernels are set up once per tensor shape, so the first
    # time a shape is seen costs extra.  A long run sees each shape many times (few shapes with
    # data.pad_to_multiple_of), so the repeat pass is its steady state; the first pass is an
    # upper bound.
    repeat_times = [forward_backward(batch)[0] for batch in measured]
    passes_peak = (peak_memory_since_reset() or 0) if passes_peak_measured else None
    gib = 2**30
    longest_passes: list[dict[str, Any]] = []
    for (size, width), batch in largest:  # for memory: the run's largest micro-batches, each once
        marked = reset_peak_memory()
        elapsed, loss_value, _n = forward_backward(batch)
        peak = peak_memory_since_reset() if marked else None
        longest_passes.append({"input_tokens": size, "width": width, "seconds": round(elapsed, 3),
                               "loss": round(loss_value, 4),
                               "peak_rss_gib": round(peak / gib, 3) if peak is not None else None})
        passes_peak = max(passes_peak, peak) if passes_peak is not None and peak is not None else None
        if not math.isfinite(loss_value):
            report.setdefault("problems", []).append(f"largest micro-batch ({size} tokens): non-finite loss {loss_value}")
    after = (_weights_fingerprint(model), _weights_fingerprint(adapters) if adapters is not None else None)

    def hours(micro_s: float) -> float:
        eval_s = (micro_s / 3) * cfg.eval_max_batches if cfg.data.validation_manifest else 0.0  # forward ~ 1/3
        return (micro_s * cfg.gradient_accumulation_steps * cfg.max_steps + eval_s * n_evals) / 3600

    micro_s = float(np.mean(times))
    repeat_s = float(np.mean(repeat_times))
    step_s = micro_s * cfg.gradient_accumulation_steps
    n_evals = cfg.max_steps // max(cfg.eval_every_steps, 1) if cfg.data.validation_manifest else 0
    total_h, repeat_h = hours(micro_s), hours(repeat_s)
    # Checkpoints hold what trains: the whole model, or only the adapter (float32) for LoRA.
    bytes_per_param = 4 if adapters is not None else next(model.parameters()).element_size()
    ckpt_mib = trainable_params * (bytes_per_param + (8 if cfg.checkpoint.save_optimizer else 0)) / 2**20
    retained = cfg.checkpoint.keep_last + int(cfg.checkpoint.save_original) + int(cfg.checkpoint.track_best) + 1
    whole_peak = peak_memory_bytes() or 0
    # What training holds besides the passes: AdamW's m and v, and the gradients, which are kept from
    # one micro-batch to the next while they accumulate (the preflight frees them after each pass).
    held = trainable_params * 8 + sum(p.numel() * p.element_size()
                                      for p in (adapters if adapters is not None else model).parameters()
                                      if p.requires_grad)
    training_peak = (max(peak_before_passes, passes_peak + held) if passes_peak is not None
                     else whole_peak + held)
    report.update({
        "device": str(dev), "precision": cfg.precision, "threads": torch.get_num_threads(), "parameters": params,
        "environment": math_environment(),
        "trainable_parameters": trainable_params, "lora": cfg.lora is not None,
        "weights_unchanged": before == after,
        "losses": [round(v, 4) for v in losses], "measured_micro_batches": micro_batches,
        "seconds_per_micro_batch": round(micro_s, 4),
        "seconds_per_micro_batch_repeat": round(repeat_s, 4),
        "trained_tokens_per_second": round(float(np.sum(label_tokens)) / float(np.sum(times)), 1),
        "input_tokens_per_second": round(float(np.sum(input_tokens)) / float(np.sum(times)), 1),
        "input_tokens_per_second_repeat": round(float(np.sum(input_tokens)) / float(np.sum(repeat_times)), 1),
        "input_lengths": [int(t) for t in input_tokens],
        "micro_batch_input_tokens": spread,
        "longest_micro_batches": longest_passes,
        "estimates": {
            "seconds_per_optimizer_step": round(step_s, 3),
            "seconds_per_optimizer_step_repeat": round(repeat_s * cfg.gradient_accumulation_steps, 3),
            "optimizer_steps": cfg.max_steps,
            "tokens_per_step": cfg.tokens_per_step,
            "total_tokens": cfg.tokens_per_step * cfg.max_steps,
            "evaluations": n_evals,
            "hours_total": round(total_h, 3),
            "fits_wall_clock_budget": total_h <= cfg.hardware_budget.max_wall_clock_hours,
            "hours_total_repeat": round(repeat_h, 3),
            "fits_wall_clock_budget_repeat": repeat_h <= cfg.hardware_budget.max_wall_clock_hours,
            "peak_rss_gib_during_preflight": round(whole_peak / gib, 3),
            "peak_rss_gib_before_passes": round(peak_before_passes / gib, 3),
            "peak_rss_gib_during_passes": round(passes_peak / gib, 3) if passes_peak is not None else None,
            "estimated_training_rss_gib": round(training_peak / gib, 3),
            "checkpoint_size_mib": round(ckpt_mib, 1),
            "checkpoints_retained_max": retained,
            "checkpoint_disk_mib_max": round(ckpt_mib * retained, 1),
            "assumptions": "optimizer-step cost (AdamW) not measured; eval forward ~1/3 of a training micro-batch; "
                           "estimated_training_rss_gib is the larger of the peak before the passes (loading) and "
                           "the passes' own peak plus AdamW state (8 bytes per trainable parameter, fp32 m and v) "
                           "and the trainable parameters' gradients (where the passes' peak cannot be measured, "
                           "the whole preflight's peak plus the same); the passes' peak includes the run's "
                           "largest micro-batches (longest_micro_batches); memory that the allocator keeps over a "
                           "long run, evaluations and checkpoint writes are not measured; hours_total uses the first "
                           "pass over the measured micro-batches (each shape new), hours_total_repeat the second "
                           "pass over the same ones (shapes already seen, as in most of a long run)",
        },
    })
    return report


__all__ = ["MAX_PREFLIGHT_LONGEST", "MAX_PREFLIGHT_MICRO_BATCHES", "Trainer", "TrainingSummary", "preflight", "run_chat_template"]
