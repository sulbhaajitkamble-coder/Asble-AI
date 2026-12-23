"""Checkpoint management: list, validate, compare and export.

* :func:`list_checkpoints` - every checkpoint of a run directory with its step, weights status,
  roles (``latest``/``best``/``original``), validation loss and size.
* :func:`validate_checkpoint` - integrity checks: metadata, weights hash, architecture match,
  parameter count, tokenizer fingerprint, a finite forward pass, and (for training
  checkpoints) readable optimizer/RNG state.  Returns problems instead of raising.
* :func:`compare_checkpoints` - configuration differences and per-tensor relative change.
* :func:`export_checkpoint` - an inference-only copy (no optimizer state) in a **new** directory;
  it never overwrites anything and keeps the weights-status label and training record.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import torch

from foundation_model.core.errors import CheckpointError, ConfigError
from foundation_model.core.metadata import utc_now_iso
from foundation_model.runtime.model_loader import load_checkpoint, read_checkpoint_metadata, save_checkpoint
from foundation_model.training.checkpointing import (
    PROGRESS_FILE,
    STATE_FILE,
    read_progress,
    roles_of,
)

#: What reading a damaged or foreign checkpoint can raise; reported as problems, not crashes.
_READ_ERRORS = (CheckpointError, ConfigError, OSError, RuntimeError, ValueError, TypeError, KeyError,
                pickle.UnpicklingError)


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def list_checkpoints(output_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(output_dir)
    base = root / "checkpoints"
    if not base.is_dir():
        return []
    rows = []
    for path in sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("step_")):
        row: dict[str, Any] = {"name": path.name, "path": str(path), "roles": roles_of(root, path.name),
                               "size_mib": round(_dir_size(path) / 2**20, 2)}
        try:
            _config, meta = read_checkpoint_metadata(path)
            row["weights_status"] = meta.status.value
            row["num_parameters"] = meta.num_parameters
        except _READ_ERRORS as exc:  # report, do not crash the listing
            row["error"] = f"{type(exc).__name__}: {exc}"
        if (path / PROGRESS_FILE).is_file():
            progress = read_progress(path)
            row.update({"step": progress.step, "tokens_seen": progress.tokens_seen,
                        "last_loss": progress.last_loss, "eval_loss": progress.eval_loss})
        rows.append(row)
    return rows


def validate_checkpoint(path: str | Path, *, device: str = "cpu") -> dict[str, Any]:
    root = Path(path)
    problems: list[str] = []
    info: dict[str, Any] = {"path": str(root)}
    try:
        config, meta = read_checkpoint_metadata(root)
        info.update({"recorded_status": meta.weights_status, "model_config": config.name,
                     "num_parameters_recorded": meta.num_parameters})
    except _READ_ERRORS as exc:
        return {"ok": False, "problems": [f"metadata: {exc}"], "info": info}
    try:
        loaded = load_checkpoint(root, device=device)  # verifies weights sha256 + tokenizer fingerprint
    except _READ_ERRORS as exc:
        return {"ok": False, "problems": [f"load: {exc}"], "info": info}
    model = loaded.model
    info["weights_status"] = loaded.metadata.status.value
    if loaded.metadata.status.value != meta.weights_status:
        problems.append(f"recorded status {meta.weights_status!r} was downgraded to "
                        f"{loaded.metadata.status.value!r} on load (missing training record)")
    actual = model.num_parameters()
    info["num_parameters"] = actual
    if meta.num_parameters and actual != meta.num_parameters:
        problems.append(f"parameter count {actual} != recorded {meta.num_parameters}")
    if loaded.tokenizer is None:
        problems.append("no tokenizer stored with the checkpoint")
    elif loaded.tokenizer.vocab_size > model.config.vocab_size:
        problems.append(f"tokenizer vocab {loaded.tokenizer.vocab_size} > model vocab {model.config.vocab_size}")
    with torch.no_grad():
        ids = torch.arange(8, dtype=torch.long).unsqueeze(0) % model.config.vocab_size
        logits = model(ids.to(device)).logits
    if not torch.isfinite(logits).all():
        problems.append("forward pass produced non-finite logits")
    info["forward_shape"] = list(logits.shape)
    if (root / STATE_FILE).is_file() or (root / PROGRESS_FILE).is_file():
        try:
            state = torch.load(root / STATE_FILE, map_location="cpu", weights_only=True)
            progress = read_progress(root)
            info.update({"step": progress.step, "run_id": progress.run_id, "has_optimizer_state": "optimizer" in state})
            if state.get("step") != progress.step:
                problems.append(f"training_state step {state.get('step')} != progress step {progress.step}")
        except _READ_ERRORS as exc:
            problems.append(f"training state: {exc}")
    return {"ok": not problems, "problems": problems, "info": info}


def _flat_diff(a: dict[str, Any], b: dict[str, Any], prefix: str = "") -> dict[str, tuple[Any, Any]]:
    out: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key), b.get(key)
        name = f"{prefix}{key}"
        if isinstance(va, dict) and isinstance(vb, dict):
            out.update(_flat_diff(va, vb, name + "."))
        elif va != vb:
            out[name] = (va, vb)
    return out


def compare_checkpoints(path_a: str | Path, path_b: str | Path) -> dict[str, Any]:
    a, b = load_checkpoint(path_a), load_checkpoint(path_b)
    config_diff = _flat_diff(a.model.config.to_dict(), b.model.config.to_dict())
    config_diff.pop("name", None)
    result: dict[str, Any] = {
        "a": str(path_a), "b": str(path_b),
        "weights_status": [a.metadata.status.value, b.metadata.status.value],
        "num_parameters": [a.model.num_parameters(), b.model.num_parameters()],
        "config_differences": {k: list(v) for k, v in config_diff.items()},
        "same_tokenizer": (a.tokenizer.fingerprint() if a.tokenizer else None) == (b.tokenizer.fingerprint() if b.tokenizer else None),
    }
    for label, ckpt in (("a", Path(path_a)), ("b", Path(path_b))):
        if (ckpt / PROGRESS_FILE).is_file():
            progress = read_progress(ckpt)
            result[f"progress_{label}"] = {"step": progress.step, "last_loss": progress.last_loss, "eval_loss": progress.eval_loss}
    sa, sb = a.model.state_dict(), b.model.state_dict()
    if set(sa) != set(sb) or any(sa[k].shape != sb[k].shape for k in sa):
        result["tensor_comparison"] = "not comparable (different tensor names or shapes)"
        return result
    changes = {}
    for key in sa:
        ta, tb = sa[key].float(), sb[key].float()
        changes[key] = float((ta - tb).norm() / (ta.norm() + 1e-12))
    ordered = sorted(changes.items(), key=lambda kv: kv[1], reverse=True)
    result["tensor_comparison"] = {
        "identical": all(v == 0.0 for v in changes.values()),
        "mean_relative_change": sum(changes.values()) / len(changes),
        "max_relative_change": ordered[0][1],
        "most_changed": [{"tensor": k, "relative_change": v} for k, v in ordered[:5]],
    }
    return result


def export_checkpoint(src: str | Path, dst: str | Path, *, dtype: str | None = None) -> dict[str, Any]:
    """Copy a checkpoint for inference into a new directory (refuses to overwrite)."""
    out = Path(dst)
    if out.exists() and any(out.iterdir()):
        raise CheckpointError(f"{out} already exists and is not empty; exports never overwrite")
    loaded = load_checkpoint(src)
    model = loaded.model
    if dtype is not None:
        torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype)
        if torch_dtype is None:
            raise CheckpointError("dtype must be float32, bfloat16 or float16")
        model = model.to(torch_dtype)
    training = dict(loaded.metadata.training or {})
    if training:
        training["exported_from"] = {"path": str(src), "weights_sha256": loaded.metadata.weights_sha256,
                                     "exported_at": utc_now_iso(), "dtype": dtype or "unchanged"}
    meta = save_checkpoint(model, out, tokenizer=loaded.tokenizer, weights_status=loaded.metadata.status,
                           training=training or None,
                           notes=f"inference export of {src} (no optimizer state); {loaded.metadata.notes}".strip("; "))
    return {"path": str(out), "weights_status": meta.weights_status, "weights_sha256": meta.weights_sha256,
            "size_mib": round(_dir_size(out) / 2**20, 2)}


__all__ = ["compare_checkpoints", "export_checkpoint", "list_checkpoints", "validate_checkpoint"]
