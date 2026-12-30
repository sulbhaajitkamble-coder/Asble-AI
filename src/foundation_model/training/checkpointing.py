"""Training checkpoints: model + optimizer + scheduler + RNG + progress, with rotation.

Layout::

    <output_dir>/checkpoints/step_000001000/
        (a model checkpoint directory — see runtime.model_loader)
        training_state.pt     optimizer / scheduler / scaler / RNG / step (weights_only-safe)
        training_progress.json
    <output_dir>/checkpoints/latest    -> name of the newest complete checkpoint (text file)
    <output_dir>/checkpoints/best      -> lowest validation loss so far (protected)
    <output_dir>/checkpoints/original  -> the starting weights, step 0 (protected)

A LoRA run (``lora:`` in its config) writes adapter-only checkpoints instead: each step
directory holds ``adapter.safetensors`` and ``adapter_config.json`` (see
:mod:`foundation_model.adapters.lora`) in place of the full model, plus the same training
state and progress files.  The frozen base checkpoint is referenced by its weights SHA-256.

Checkpoints are written to a temporary directory and renamed when complete, so a crash
mid-save never leaves a half-written "latest" checkpoint.  Rotation (``keep_last``) never
removes a checkpoint that a protected role (``best``, ``original``) points to, and a save
never overwrites one.
"""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from foundation_model.core.errors import CheckpointError
from foundation_model.core.metadata import WeightsStatus
from foundation_model.runtime.model_loader import load_checkpoint, save_checkpoint
from foundation_model.tokenizer.interface import BaseTokenizer

STATE_FILE = "training_state.pt"
PROGRESS_FILE = "training_progress.json"
LATEST_FILE = "latest"
ROLES = ("latest", "best", "original")
PROTECTED_ROLES = ("best", "original")


@dataclass
class TrainingProgress:
    run_id: str
    stage: str
    step: int
    tokens_seen: int
    config_sha256: str
    elapsed_seconds: float = 0.0
    last_loss: float | None = None
    eval_loss: float | None = None


def rng_state() -> dict[str, Any]:
    """Python, NumPy and torch RNG states as tensors and plain numbers only.

    Keeping the state free of arbitrary Python/NumPy objects lets training checkpoints be
    read with ``torch.load(weights_only=True)``, so a tampered checkpoint cannot run code.
    """
    py_version, py_internal, py_gauss = random.getstate()
    np_name, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    state: dict[str, Any] = {
        "python": {
            "version": int(py_version),
            "internal": torch.tensor(py_internal, dtype=torch.int64),
            "gauss_next": py_gauss,
        },
        "numpy": {
            "name": str(np_name),
            "keys": torch.from_numpy(np.asarray(np_keys, dtype=np.int64)),
            "pos": int(np_pos),
            "has_gauss": int(np_has_gauss),
            "cached_gaussian": float(np_cached),
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    py = state["python"]
    random.setstate((py["version"], tuple(int(x) for x in py["internal"].tolist()), py["gauss_next"]))
    nps = state["numpy"]
    np.random.set_state(
        (nps["name"], nps["keys"].numpy().astype(np.uint32), nps["pos"], nps["has_gauss"], nps["cached_gaussian"])
    )
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def checkpoint_name(step: int) -> str:
    return f"step_{step:09d}"


def save_training_checkpoint(
    root: str | Path,
    *,
    model: Any,
    progress: TrainingProgress,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    scaler: Any | None = None,
    tokenizer: BaseTokenizer | None = None,
    keep_last: int = 3,
    training_record: dict[str, Any] | None = None,
    roles: Sequence[str] = (),
    adapters: Any | None = None,
    base_checkpoint: dict[str, Any] | None = None,
) -> Path:
    """Write one training checkpoint; it always becomes ``latest``, plus any ``roles``.

    With ``adapters`` (a :class:`~foundation_model.adapters.lora.LoRAAdapters`), only the
    adapter is written, together with ``base_checkpoint``, the identity of the frozen base.
    """
    unknown = set(roles) - set(ROLES)
    if unknown:
        raise CheckpointError(f"unknown checkpoint role(s) {sorted(unknown)}; known: {ROLES}")
    base = Path(root) / "checkpoints"
    base.mkdir(parents=True, exist_ok=True)
    final = base / checkpoint_name(progress.step)
    if final.exists() and final.name in protected_checkpoints(root):
        raise CheckpointError(f"refusing to overwrite protected checkpoint {final.name} "
                              f"(roles: {', '.join(roles_of(root, final.name))})")
    tmp = base / f".tmp_{checkpoint_name(progress.step)}"
    if tmp.exists():
        shutil.rmtree(tmp)
    record = {**(training_record or {}), **asdict(progress)}
    # Provenance: weights count as "trained" only once an optimizer step has updated them.
    # A step-0 checkpoint keeps the model's own status (random_init for a fresh model).
    if progress.step > 0:
        status = WeightsStatus.TRAINED
    else:
        status = WeightsStatus.parse(getattr(model, "weights_status", None))
    if adapters is None:
        save_checkpoint(model, tmp, tokenizer=tokenizer, weights_status=status, training=record)
    else:
        from foundation_model.adapters.lora import save_adapter

        if not base_checkpoint:
            raise CheckpointError("an adapter checkpoint needs the identity of its base checkpoint")
        save_adapter(tmp, adapters, base=base_checkpoint, name=f"{progress.run_id}-{checkpoint_name(progress.step)}",
                     trained=progress.step > 0, training=record)
    state: dict[str, Any] = {"step": progress.step, "rng": rng_state()}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    torch.save(state, tmp / STATE_FILE)
    (tmp / PROGRESS_FILE).write_text(json.dumps(asdict(progress), indent=2) + "\n", encoding="utf-8")
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    for role in ("latest", *roles):
        mark_checkpoint(root, role, final.name)
    protected = protected_checkpoints(root)
    rotating = sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("step_") and p.name not in protected)
    for old in rotating[: max(len(rotating) - keep_last, 0)]:
        if old.name != final.name:
            shutil.rmtree(old)
    return final


def mark_checkpoint(root: str | Path, role: str, name: str) -> None:
    if role not in ROLES:
        raise CheckpointError(f"unknown checkpoint role {role!r}; known: {ROLES}")
    base = Path(root) / "checkpoints"
    if not (base / name).is_dir():
        raise CheckpointError(f"no checkpoint {name!r} under {base}")
    tmp = base / f".{role}.tmp"
    tmp.write_text(name + "\n", encoding="utf-8")
    tmp.replace(base / role)


def checkpoint_for_role(root: str | Path, role: str) -> Path | None:
    marker = Path(root) / "checkpoints" / role
    if not marker.is_file():
        return None
    path = marker.parent / marker.read_text(encoding="utf-8").strip()
    return path if path.is_dir() else None


def roles_of(root: str | Path, name: str) -> list[str]:
    return [r for r in ROLES if (c := checkpoint_for_role(root, r)) is not None and c.name == name]


def protected_checkpoints(root: str | Path) -> set[str]:
    return {c.name for r in PROTECTED_ROLES if (c := checkpoint_for_role(root, r)) is not None}


def latest_checkpoint(root: str | Path) -> Path | None:
    return checkpoint_for_role(root, LATEST_FILE)


def load_training_checkpoint(path: str | Path, *, device: str | torch.device = "cpu",
                             allow_large_allocation: bool = False) -> tuple[Any, dict[str, Any], TrainingProgress]:
    """Returns ``(LoadedCheckpoint, training_state, progress)``; the caller restores states."""
    root = Path(path)
    if not (root / STATE_FILE).is_file() or not (root / PROGRESS_FILE).is_file():
        raise CheckpointError(f"{root} is not a training checkpoint")
    loaded = load_checkpoint(root, device=device, allow_large_allocation=allow_large_allocation)
    # Optimizer/scheduler/scaler state and RNG state (see rng_state) are tensors and plain
    # Python values, so the restricted unpickler suffices: no code runs while loading.
    try:
        state = torch.load(root / STATE_FILE, map_location=device, weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"could not read {STATE_FILE}: {exc}") from exc
    progress = read_progress(root)
    return loaded, state, progress


def load_adapter_training_checkpoint(path: str | Path, *, device: str | torch.device = "cpu") -> tuple[Any, dict[str, Any], TrainingProgress]:
    """Returns ``(AdapterFile, training_state, progress)`` for a LoRA run's checkpoint."""
    from foundation_model.adapters.lora import is_adapter_directory, load_adapter

    root = Path(path)
    if not is_adapter_directory(root) or not (root / STATE_FILE).is_file() or not (root / PROGRESS_FILE).is_file():
        raise CheckpointError(f"{root} is not an adapter training checkpoint")
    adapter = load_adapter(root)
    try:
        state = torch.load(root / STATE_FILE, map_location=device, weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"could not read {STATE_FILE}: {exc}") from exc
    return adapter, state, read_progress(root)


def read_progress(path: str | Path) -> TrainingProgress:
    data = json.loads((Path(path) / PROGRESS_FILE).read_text(encoding="utf-8"))
    known = set(TrainingProgress.__dataclass_fields__)
    return TrainingProgress(**{k: v for k, v in data.items() if k in known})
