"""Local checkpoint saving and loading.

A checkpoint is a directory::

    <dir>/
      config.yaml       model architecture (ModelConfig)
      metadata.json     CheckpointMetadata: weights status, hashes, provenance
      model.pt          state dict (torch.save) — or model.safetensors (this project's own
                        reader/writer, foundation_model.interop.safetensors_format)
      tokenizer/        optional tokenizer artifacts (fm_tokenizer.json, ...)

Loading is deliberately conservative:

* only **local** paths are accepted — URLs and hub identifiers are refused, nothing is
  ever downloaded;
* the weights file's SHA-256 must match the metadata (unless explicitly disabled);
* ``torch.load(weights_only=True)`` — no arbitrary pickled code is executed; safetensors
  files are plain data and are validated before any tensor is mapped;
* the model is built on the meta device and the tensors are *assigned*, so no throwaway
  random initialization is allocated, and ``mmap`` avoids a second in-memory copy;
* the allocation guard refuses models that are larger than the safety threshold or than
  the free memory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from foundation_model.architecture.model.language_model import FoundationLM, check_allocation
from foundation_model.architecture.quantization import QuantSpec, apply_quantization, prepare_quantized
from foundation_model.core.config import ModelConfig, sha256_file
from foundation_model.core.errors import CheckpointError, UnsafeOperationError
from foundation_model.core.metadata import CheckpointMetadata, WeightsStatus
from foundation_model.core.precision import dtype_name, resolve_dtype
from foundation_model.interop.safetensors_format import load_file as load_safetensors
from foundation_model.interop.safetensors_format import save_file as save_safetensors
from foundation_model.tokenizer.interface import BaseTokenizer
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer_directory

CONFIG_FILE = "config.yaml"
METADATA_FILE = "metadata.json"
TOKENIZER_DIR = "tokenizer"
_REMOTE = re.compile(r"^[a-z][a-z0-9+.-]*://|^hf:|^hub:|^s3:|^gs:", re.IGNORECASE)


def ensure_local_path(path: str | Path) -> Path:
    """Reject anything that looks like a remote location (URL, hub id)."""
    text = str(path)
    if _REMOTE.match(text):
        raise UnsafeOperationError(
            f"refusing to load {text!r}: remote checkpoints are never downloaded automatically. "
            "Download it yourself after checking its license, then pass the local directory."
        )
    return Path(text).expanduser()


@dataclass
class LoadedCheckpoint:
    model: FoundationLM
    metadata: CheckpointMetadata
    tokenizer: BaseTokenizer | None
    path: Path

    def describe(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "weights_status": self.metadata.status.value,
            "weights_sha256": self.metadata.weights_sha256,
            "tokenizer_fingerprint": self.tokenizer.fingerprint() if self.tokenizer else None,
            **self.model.describe(),
        }


def save_checkpoint(
    model: FoundationLM,
    directory: str | Path,
    *,
    tokenizer: BaseTokenizer | None = None,
    weights_status: WeightsStatus | None = None,
    training: dict[str, Any] | None = None,
    notes: str = "",
    use_safetensors: bool = False,
    overwrite: bool = False,
) -> CheckpointMetadata:
    """Write ``model`` (and optionally its tokenizer) as a checkpoint directory.

    ``weights_status`` defaults to the model's own status; a random-init model is saved as
    ``random_init`` and stays labelled that way when it is loaded again.
    """
    status = weights_status or model.weights_status
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    return write_checkpoint(model.config, state, directory, num_parameters=model.num_parameters(),
                            tokenizer=tokenizer, weights_status=status, training=training, notes=notes,
                            use_safetensors=use_safetensors, overwrite=overwrite)


def write_checkpoint(
    config: ModelConfig,
    state: dict[str, torch.Tensor],
    directory: str | Path,
    *,
    num_parameters: int,
    weights_status: WeightsStatus,
    tokenizer: BaseTokenizer | None = None,
    training: dict[str, Any] | None = None,
    notes: str = "",
    extras: dict[str, Any] | None = None,
    use_safetensors: bool = False,
    overwrite: bool = False,
) -> CheckpointMetadata:
    """Write a state dict for ``config`` as a checkpoint directory (see :func:`save_checkpoint`)."""
    out = ensure_local_path(directory)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise CheckpointError(f"{out} is not empty; pass overwrite=True to replace its files")
    out.mkdir(parents=True, exist_ok=True)
    if weights_status is WeightsStatus.TRAINED and not training:
        raise CheckpointError("a checkpoint can only be labelled 'trained' together with its training record")
    if use_safetensors:
        weights_file = "model.safetensors"
        save_safetensors(state, out / weights_file, metadata={"format": "pt", "writer": "foundation_model"})
    else:
        weights_file = "model.pt"
        torch.save(state, out / weights_file)
    floating = [t.dtype for t in state.values() if t.is_floating_point()]
    return write_checkpoint_files(
        config, out, weights_file=weights_file, weights_sha256=sha256_file(out / weights_file),
        dtype=dtype_name(floating[0]) if floating else "float32", num_parameters=num_parameters,
        weights_status=weights_status, tokenizer=tokenizer, training=training, notes=notes, extras=extras)


def write_checkpoint_files(
    config: ModelConfig,
    directory: str | Path,
    *,
    weights_file: str,
    weights_sha256: str,
    dtype: str,
    num_parameters: int,
    weights_status: WeightsStatus,
    tokenizer: BaseTokenizer | None = None,
    training: dict[str, Any] | None = None,
    notes: str = "",
    extras: dict[str, Any] | None = None,
) -> CheckpointMetadata:
    """Write everything but the weights (already in ``directory``): config, tokenizer and metadata."""
    out = ensure_local_path(directory)
    if weights_status is WeightsStatus.TRAINED and not training:
        raise CheckpointError("a checkpoint can only be labelled 'trained' together with its training record")
    if not (out / weights_file).is_file():
        raise CheckpointError(f"{out / weights_file} does not exist")
    config.save_yaml(out / CONFIG_FILE)
    fingerprint = None
    if tokenizer is not None:
        tokenizer.save(out / TOKENIZER_DIR)
        fingerprint = tokenizer.fingerprint()
    metadata = CheckpointMetadata(
        weights_status=weights_status.value,
        model_config_name=config.name,
        model_config_sha256=config.sha256(),
        num_parameters=num_parameters,
        weights_file=weights_file,
        weights_sha256=weights_sha256,
        tokenizer_fingerprint=fingerprint,
        training=training,
        notes=notes,
        extras={"dtype": dtype, **(extras or {})},
    )
    metadata.save(out / METADATA_FILE)
    return metadata


def read_checkpoint_metadata(directory: str | Path) -> tuple[ModelConfig, CheckpointMetadata]:
    """Read config and metadata without touching the weights (cheap inspection)."""
    root = ensure_local_path(directory)
    if not root.is_dir():
        raise CheckpointError(f"checkpoint directory {root} does not exist")
    for name in (CONFIG_FILE, METADATA_FILE):
        if not (root / name).is_file():
            raise CheckpointError(f"{root} is not a checkpoint: missing {name}")
    config = ModelConfig.from_yaml(root / CONFIG_FILE)
    metadata = CheckpointMetadata.load(root / METADATA_FILE)
    if metadata.model_config_sha256 and metadata.model_config_sha256 != config.sha256():
        raise CheckpointError("config.yaml does not match the configuration recorded in metadata.json")
    if metadata.status is WeightsStatus.TRAINED and not metadata.training:
        # the same rule as when saving: a 'trained' label needs its training record
        metadata.weights_status = WeightsStatus.UNKNOWN.value
        metadata.notes = (metadata.notes + " " if metadata.notes else "") + (
            "labelled 'trained' without a training record; treated as 'unknown'")
    return config, metadata


def load_checkpoint(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: str | torch.dtype | None = None,
    verify_hash: bool = True,
    mmap: bool = True,
    allow_large_allocation: bool = False,
    load_tokenizer: bool = True,
) -> LoadedCheckpoint:
    """Load a local checkpoint directory (see the module docstring for the safeguards)."""
    root = ensure_local_path(directory)
    config, metadata = read_checkpoint_metadata(root)
    weights_path = root / metadata.weights_file
    if weights_path.parent.resolve() != root.resolve() or not weights_path.is_file():
        raise CheckpointError(f"weights file {metadata.weights_file!r} is missing or outside the checkpoint")
    if verify_hash:
        if not metadata.weights_sha256:
            raise CheckpointError("metadata.json has no weights_sha256; refusing to load unverified weights")
        actual = sha256_file(weights_path)
        if actual != metadata.weights_sha256:
            raise CheckpointError(f"weights hash mismatch: expected {metadata.weights_sha256}, got {actual}")

    target = torch.device(device)
    extras = metadata.extras if isinstance(metadata.extras, dict) else {}
    stored = extras.get("dtype")
    weight_dtype = resolve_dtype(dtype) if dtype is not None else (resolve_dtype(stored) if stored else None)
    quant = QuantSpec.from_dict(extras["quantization"]) if extras.get("quantization") else None
    weight_bytes = None
    if quant is not None:
        if target.type != "cpu":
            raise CheckpointError(f"{quant.label} quantized checkpoints run on the CPU only")
        if dtype is not None and resolve_dtype(dtype) != torch.bfloat16:
            raise CheckpointError(f"a {quant.label} quantized checkpoint runs in bfloat16, not {dtype}")
        dtype = None
        weight_bytes = weights_path.stat().st_size
    check_allocation(config, target, allow_large_allocation, dtype=weight_dtype, weight_bytes=weight_bytes)
    if weights_path.suffix == ".safetensors":
        state = load_safetensors(weights_path, device=target)
    else:
        try:
            state = torch.load(weights_path, map_location=target, weights_only=True, mmap=mmap)
        except Exception as exc:
            raise CheckpointError(f"could not read {weights_path.name}: {exc}") from exc
    if not isinstance(state, dict):
        raise CheckpointError("weights file does not contain a state dict")

    with torch.device("meta"):
        model = FoundationLM(config, init_weights=False)
        if quant is not None:
            apply_quantization(model, quant)
    try:
        model.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as exc:
        raise CheckpointError(f"checkpoint does not match the model architecture: {exc}") from exc
    leftover = [name for name, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if leftover:
        raise CheckpointError(f"checkpoint is missing tensors: {leftover[:5]}")
    # Rotary frequencies are not part of the state dict: they are computed (on the CPU)
    # at construction, even under the meta device, so nothing needs re-materializing.
    if dtype is not None:
        model = model.to(resolve_dtype(dtype))
    if quant is not None:
        # Build the CPU kernel layouts of the int4 layers.  The stored copies they were built from
        # are mapped from the file and nothing has written them, so their memory can be given back.
        prepare_quantized(model, release_stored=True)
    model.weights_status = metadata.status
    model.eval()

    tokenizer = None
    if load_tokenizer and (root / TOKENIZER_DIR).is_dir():
        tokenizer = load_tokenizer_directory(root / TOKENIZER_DIR)
        if metadata.tokenizer_fingerprint and tokenizer.fingerprint() != metadata.tokenizer_fingerprint:
            raise CheckpointError("the tokenizer stored with the checkpoint does not match its recorded fingerprint")
    return LoadedCheckpoint(model=model, metadata=metadata, tokenizer=tokenizer, path=root)
