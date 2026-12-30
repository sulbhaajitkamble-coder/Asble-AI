"""A copy of a checkpoint with a LoRA adapter merged into its weights.

:func:`merge_adapter` adds a trained adapter's low-rank update (``W + scaling * B @ A``) to a copy
of the weights it was trained on and writes the result to a new checkpoint directory.  The base
checkpoint and the adapter are only read: the base's weights are loaded as copy-on-write memory
maps, so the merge never reaches their file, and the output directory must be new.

The copy answers like the base model with the adapter applied, up to rounding the merged weights
to the base's precision, without the adapter's extra matrix products on every token, and it can
be stored as int8 or int4.  Its training record says what it is: the publisher's weights, named as
in the base's record, with this project's adapter added, not a model trained from scratch by this
project.  An adapter made for the base never applies to the copy (its weights differ), so the
update cannot be added twice.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from foundation_model.adapters.lora import apply_adapter, base_identity, base_match, load_adapter
from foundation_model.architecture.quantization import QuantSpec, quantize_weight, quantized_module_names
from foundation_model.core.errors import CheckpointError
from foundation_model.core.metadata import CheckpointMetadata, utc_now_iso
from foundation_model.interop.converters import converter_record
from foundation_model.runtime.model_loader import load_checkpoint, read_checkpoint_metadata, write_checkpoint

MERGED_PROVENANCE = "merged"
NOTICE_FILE = "NOTICE.asble.txt"
_COPIED_FILES = ("LICENSE", "LICENSE.txt", "LICENSE.md")
# what a merged copy keeps from an imported base's record, so that it still names the publisher
_SOURCE_KEYS = ("trained_by", "source_repo", "source_revision", "source_url", "license", "source_sha256")

__all__ = ["MERGED_PROVENANCE", "merge_adapter", "merged_description"]


def _separate(out: Path, other: Path, what: str) -> None:
    a, b = out.resolve(), other.resolve()
    if a == b or a.is_relative_to(b) or b.is_relative_to(a):
        raise CheckpointError(f"the merged copy must go to a new directory, not into or around the {what} ({other})")


def merged_description(training: dict[str, Any]) -> str:
    """One line on what a merged checkpoint is, from its training record."""
    found = training.get("adapter")
    adapter: dict[str, Any] = found if isinstance(found, dict) else {}
    found = adapter.get("training")
    record: dict[str, Any] = found if isinstance(found, dict) else {}
    details = [f"run {record['run_id']}" if record.get("run_id") else "",
               f"{record['step']} step{'' if record.get('step') == 1 else 's'}" if record.get("step") is not None else ""]
    shown = ", ".join(d for d in details if d)
    return f"LoRA adapter {adapter.get('name', '(unnamed)')}" + (f" ({shown})" if shown else "") + " merged into the weights"


def merge_adapter(base: str | Path, adapter: str | Path, out: str | Path, *, quantization: QuantSpec | None = None,
                  allow_large_allocation: bool = False) -> CheckpointMetadata:
    """Write ``base`` with ``adapter`` merged into it to the new directory ``out``.

    The adapter must be trained, and trained on exactly these weights (the same SHA-256): an
    adapter trained on another precision of the same model would be merged into weights it was
    not trained on.  ``quantization`` stores the merged linear layers as int8 or int4.  The copy
    keeps the base's weights status: an adapter does not make random weights a trained model.
    """
    base_dir, adapter_dir, out_dir = Path(base), Path(adapter), Path(out)
    _separate(out_dir, base_dir, "base checkpoint")
    _separate(out_dir, adapter_dir, "adapter")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise CheckpointError(f"{out_dir} is not empty; a merged copy is written to a new directory")
    file = load_adapter(adapter_dir)
    if not file.trained:
        raise CheckpointError(f"the adapter in {adapter_dir} is not trained, so merging it would change nothing")
    config, meta = read_checkpoint_metadata(base_dir)
    extras = dict(meta.extras) if isinstance(meta.extras, dict) else {}
    if extras.get("quantization"):
        raise CheckpointError("the base checkpoint is quantized; merge into the copy the adapter was trained on "
                              "(the merged copy can then be stored as int8 or int4)")
    match = base_match(file.base, meta)
    if match != "exact":
        raise CheckpointError(f"the adapter in {adapter_dir} was trained on base weights "
                              f"{str(file.base.get('weights_sha256'))[:16]}..., not on {base_dir} "
                              f"({str(meta.weights_sha256)[:16]}...); merge it into the weights it was trained on")
    if quantization is not None:
        quantization.validate()

    loaded = load_checkpoint(base_dir, allow_large_allocation=allow_large_allocation)
    tokenizer, num_parameters = loaded.tokenizer, meta.num_parameters or loaded.model.num_parameters()
    adapted = len(apply_adapter(loaded.model, loaded.metadata, file, merge=True).targets)
    names = quantized_module_names(loaded.model, quantization) if quantization is not None else []
    state = {name: tensor.detach().contiguous() for name, tensor in loaded.model.state_dict().items()}
    del loaded  # from here on the state dict holds the only references, so quantizing frees each weight
    dtypes = {str(t.dtype).removeprefix("torch.") for t in state.values() if t.is_floating_point()}
    changes = [f"added the update of the LoRA adapter {file.config.get('name')} (rank {file.lora_config.rank}) "
               f"to {adapted} linear layers, rounded to {', '.join(sorted(dtypes))}"]
    if quantization is not None:
        if dtypes != {"bfloat16"}:
            raise CheckpointError("int8 and int4 copies are made from bfloat16 weights")
        for name in names:
            weight = state.pop(f"{name}.weight")
            for suffix, tensor in quantize_weight(weight, quantization).items():
                state[f"{name}.{suffix}"] = tensor
            del weight
        extras["quantization"] = quantization.to_dict()
        changes.append(f"stored the linear layers as {quantization.label}, which approximates their values")
    extras.pop("dtype", None)  # written again from the weights

    base_training = dict(meta.training) if isinstance(meta.training, dict) else {}
    publisher = base_training.get("trained_by") if base_training.get("source_repo") else None
    note = (f"the weights of {base_training['source_repo']}, trained by {publisher}, with this project's LoRA adapter "
            "added to them (W + scaling * B @ A); not a model trained from scratch by this project" if publisher else
            "the base checkpoint's weights with this project's LoRA adapter added to them (W + scaling * B @ A)")
    training: dict[str, Any] = {
        "provenance": MERGED_PROVENANCE,
        "note": note,
        **{key: base_training[key] for key in _SOURCE_KEYS if key in base_training},
        "base": base_identity(meta, base_dir),
        "adapter": {"name": file.config.get("name"), "path": str(adapter_dir),
                    "weights_sha256": file.config.get("weights_sha256"), "lora": dict(file.config.get("lora") or {}),
                    "training": dict(file.config.get("training") or {})},
        "merged_at": utc_now_iso(),
        "converter": converter_record("adapter-merge"),
        "base_converter": base_training.get("converter"),
        "changes": changes,
    }
    if base_training.get("provenance") == MERGED_PROVENANCE:  # a second adapter: keep the first one's record
        earlier = list(base_training.get("earlier_adapters") or [])
        training["earlier_adapters"] = [*earlier, base_training.get("adapter")]
    created = not out_dir.exists()
    try:
        metadata = write_checkpoint(
            config, state, out_dir, num_parameters=num_parameters,
            weights_status=meta.status, tokenizer=tokenizer, training=training,
            notes=f"{meta.notes} With this project's {merged_description(training)}.".strip(), extras=extras,
            use_safetensors=True)
        for name in _COPIED_FILES:
            if (base_dir / name).is_file():
                shutil.copyfile(base_dir / name, out_dir / name)
        notice = (base_dir / NOTICE_FILE).read_text(encoding="utf-8") if (base_dir / NOTICE_FILE).is_file() else ""
        record = training["adapter"]["training"]
        lines = [f"This copy also contains the LoRA adapter {training['adapter']['name']}, fine-tuned by this project"
                 + (f" (run {record['run_id']})" if record.get("run_id") else "")
                 + ", merged into the weights: each adapted linear layer holds W + scaling * B @ A."]
        if quantization is not None:
            lines.append(f"The linear layers are stored as {quantization.label}, which approximates their values.")
        (out_dir / NOTICE_FILE).write_text(notice + ("\n" if notice else "") + "\n".join(lines) + "\n", encoding="utf-8")
    except BaseException:  # leave nothing half-written behind
        if created and out_dir.exists():
            shutil.rmtree(out_dir)
        elif out_dir.is_dir():  # it was empty before
            for child in out_dir.iterdir():
                shutil.rmtree(child) if child.is_dir() else child.unlink()
        raise
    return metadata
