"""Low-rank adaptation (LoRA; Hu et al., 2021).

Adapters are attached with forward hooks, so the base model is not modified: its
parameters keep their names and values, its state dict is unchanged, and the base
checkpoint on disk is never rewritten.  An adapted linear layer computes::

    y = W x + b + (alpha / rank) * B (A dropout(x))

``A`` (``rank x in``) is initialised like the PEFT library (Kaiming-uniform) and ``B``
(``out x rank``) at zero, so an adapter that has not been trained changes nothing.  Only
``A`` and ``B`` are trained, in float32, whatever the base model's precision.

An adapter directory holds ``adapter.safetensors`` and ``adapter_config.json``.  The
config records the SHA-256 of the base checkpoint's weights and where they were imported
from, and an adapter is refused for any other base with one exception: another copy imported
from the same source (same repository and revision, model config and tokenizer) but stored in
another precision, such as the int8 or int4 copy of a bf16 base, takes it, and the adapter
then runs on that copy's approximated weights (:func:`base_match` says which case applies).
Adapters attach to quantized layers as to ordinary ones.  :meth:`LoRAAdapters.merge` folds an
adapter into the base weights (``W += s * B @ A``); in a bfloat16 model the merged weights are
rounded to bfloat16, so the exact (unmerged) form is the default at inference.  Quantized
layers cannot be merged into.
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from foundation_model.adapters.config import LoRAConfig
from foundation_model.architecture.quantization import QuantizedLinear
from foundation_model.core.config import sha256_file
from foundation_model.core.errors import CheckpointError, ConfigError
from foundation_model.core.metadata import CheckpointMetadata, utc_now_iso
from foundation_model.interop.safetensors_format import load_file, save_file

ADAPTER_WEIGHTS_FILE = "adapter.safetensors"
ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_FORMAT = "foundation_model.lora"
ADAPTER_FORMAT_VERSION = 1

_ADAPTABLE = (nn.Linear, QuantizedLinear)  # layers an adapter can be attached to


def _device_of(layer: nn.Module) -> torch.device:
    """Where a linear layer's weights are (a quantized layer keeps them in buffers)."""
    for tensor in layer.parameters():
        return tensor.device
    for tensor in layer.buffers():
        return tensor.device
    return torch.device("cpu")


class LoRAAdapter(nn.Module):
    """The two low-rank factors for one linear layer."""

    def __init__(self, base: nn.Module, rank: int, scaling: float, dropout: float, generator: torch.Generator) -> None:
        super().__init__()
        device = _device_of(base)
        a = torch.empty(rank, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)  # the PEFT library's default
        self.lora_A = nn.Parameter(a.to(device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))
        self.scaling = scaling
        self.dropout = dropout

    def delta(self, x: torch.Tensor, *, training: bool) -> torch.Tensor:
        if self.dropout > 0:
            x = F.dropout(x, self.dropout, training=training)
        return F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling

    def merged_delta(self) -> torch.Tensor:
        """``scaling * B @ A`` in float32, shaped like the base weight."""
        return (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling


def _module_key(name: str) -> str:
    return name.replace(".", "__")  # submodule names cannot contain dots


class LoRAAdapters(nn.Module):
    """All adapters of one model, attached through forward hooks.

    ``parameters()`` yields only the adapter factors; the model's own parameters are
    frozen by :func:`attach_lora`.  Dropout follows the adapted layer's train/eval mode,
    so ``model.eval()`` also disables adapter dropout.
    """

    def __init__(self, model: nn.Module, config: LoRAConfig, *, seed: int = 0) -> None:
        super().__init__()
        problems = config.problems()
        if problems:
            raise ConfigError("invalid LoRA config: " + "; ".join(problems))
        self.config = config
        self.enabled = True
        self.merged = False
        self.base_match = "exact"  # how the model relates to the base the adapter was trained on (see base_match)
        targets = [(name, module) for name, module in model.named_modules()
                   if isinstance(module, _ADAPTABLE) and name.rsplit(".", 1)[-1] in config.target_modules]
        if not targets:
            raise ConfigError(f"no linear layers named {config.target_modules} in the model")
        found = {name.rsplit(".", 1)[-1] for name, _ in targets}
        missing = sorted(set(config.target_modules) - found)
        if missing:
            raise ConfigError(f"the model has no linear layers named {missing}")
        generator = torch.Generator().manual_seed(seed)
        self.targets: dict[str, nn.Module] = {}
        self._handles: list[Any] = []
        for name, module in targets:
            adapter = LoRAAdapter(module, config.rank, config.scaling, config.dropout, generator)
            self.add_module(_module_key(name), adapter)
            self.targets[name] = module
            self._handles.append(module.register_forward_hook(self._hook(adapter)))

    def _hook(self, adapter: LoRAAdapter):  # type: ignore[no-untyped-def]
        def hook(module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor | None:
            if not self.enabled or self.merged:
                return None
            return output + adapter.delta(args[0], training=module.training)
        return hook

    def adapter(self, name: str) -> LoRAAdapter:
        module = self.get_submodule(_module_key(name))
        assert isinstance(module, LoRAAdapter)
        return module

    def items(self) -> Iterator[tuple[str, LoRAAdapter]]:
        for name in self.targets:
            yield name, self.adapter(name)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @contextmanager
    def disabled(self) -> Iterator[None]:
        """Run the base model alone (for example to compare against it)."""
        previous, self.enabled = self.enabled, False
        try:
            yield
        finally:
            self.enabled = previous

    # ------------------------------------------------------------------ state
    def adapter_state(self) -> dict[str, torch.Tensor]:
        """``{"<layer>.lora_A": ..., "<layer>.lora_B": ...}`` on the CPU, in float32."""
        state: dict[str, torch.Tensor] = {}
        for name, adapter in self.items():
            state[f"{name}.lora_A"] = adapter.lora_A.detach().float().cpu().contiguous()
            state[f"{name}.lora_B"] = adapter.lora_B.detach().float().cpu().contiguous()
        return state

    def load_adapter_state(self, state: Mapping[str, torch.Tensor]) -> None:
        expected = {f"{name}.lora_{part}" for name in self.targets for part in "AB"}
        if set(state) != expected:
            missing, extra = sorted(expected - set(state)), sorted(set(state) - expected)
            raise CheckpointError(f"adapter tensors do not match the model (missing {missing[:3]}, unexpected {extra[:3]})")
        with torch.no_grad():
            for name, adapter in self.items():
                for part, param in (("A", adapter.lora_A), ("B", adapter.lora_B)):
                    tensor = state[f"{name}.lora_{part}"]
                    if tuple(tensor.shape) != tuple(param.shape):
                        raise CheckpointError(f"{name}.lora_{part}: shape {tuple(tensor.shape)}, expected {tuple(param.shape)}")
                    if not torch.isfinite(tensor).all():
                        raise CheckpointError(f"{name}.lora_{part} contains non-finite values")
                    param.copy_(tensor.to(param.device, torch.float32))

    # ------------------------------------------------------------------ merge / detach
    def merge(self) -> None:
        """Add every adapter to its base weight (rounded to the weight's precision)."""
        if self.merged:
            return
        quantized = [name for name, layer in self.targets.items() if isinstance(layer, QuantizedLinear)]
        if quantized:
            raise ConfigError(f"an adapter cannot be merged into quantized layers ({quantized[0]} and "
                              f"{len(quantized) - 1} more); apply it unmerged")
        with torch.no_grad():
            for name, adapter in self.items():
                weight = self.targets[name].weight
                weight.copy_((weight.float() + adapter.merged_delta().to(weight.device)).to(weight.dtype))
        self.merged = True

    def remove(self) -> None:
        """Detach the hooks (the model then runs without the adapters, unless merged)."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def attach_lora(model: nn.Module, config: LoRAConfig, *, seed: int = 0) -> LoRAAdapters:
    """Freeze ``model`` and attach new (zero-effect) adapters to its target layers."""
    for param in model.parameters():
        param.requires_grad_(False)
    return LoRAAdapters(model, config, seed=seed)


def set_activation_checkpointing(model: nn.Module, enabled: bool) -> int:
    """Turn activation checkpointing on or off at run time; returns how many modules changed."""
    count = 0
    for module in model.modules():
        if hasattr(module, "gradient_checkpointing"):
            setattr(module, "gradient_checkpointing", enabled)  # noqa: B010 - a plain attribute, not a submodule
            count += 1
    return count


# ---------------------------------------------------------------------- adapter files
def base_identity(metadata: CheckpointMetadata, path: str | Path | None = None) -> dict[str, Any]:
    """What an adapter records about its base checkpoint."""
    if not metadata.weights_sha256:
        raise CheckpointError("the base checkpoint has no weights_sha256; an adapter needs a verifiable base")
    identity: dict[str, Any] = {
        "weights_sha256": metadata.weights_sha256,
        "model_config_sha256": metadata.model_config_sha256,
        "model_config_name": metadata.model_config_name,
        "tokenizer_fingerprint": metadata.tokenizer_fingerprint,
    }
    if path is not None:
        identity["path"] = str(path)
    training = metadata.training if isinstance(metadata.training, dict) else {}
    for key in ("provenance", "source_repo", "source_revision", "license", "trained_by"):
        if key in training:
            identity[key] = training[key]
    extras = metadata.extras if isinstance(metadata.extras, dict) else {}
    if isinstance(extras.get("quantization"), dict):
        identity["quantization"] = dict(extras["quantization"])
    return identity


def _fields(metadata: CheckpointMetadata | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(metadata, Mapping):
        values = {key: metadata.get(key) for key in ("weights_sha256", "model_config_sha256", "tokenizer_fingerprint",
                                                     "training")}
    else:
        values = {key: getattr(metadata, key, None) for key in ("weights_sha256", "model_config_sha256",
                                                                "tokenizer_fingerprint", "training")}
    if not isinstance(values["training"], Mapping):
        values["training"] = {}
    return values


def base_match(base: Mapping[str, Any], metadata: CheckpointMetadata | Mapping[str, Any]) -> str | None:
    """How a checkpoint relates to the base an adapter was trained on.

    ``base`` is what the adapter records (``adapter_config.json``'s ``base``); ``metadata`` is
    the checkpoint's (a :class:`CheckpointMetadata` or the dict in its ``metadata.json``).

    * ``"exact"``: the very weights the adapter was trained on (the same SHA-256);
    * ``"same source"``: another copy imported, unchanged apart from its precision, from the
      same source (repository and revision) with the same model config and tokenizer, for
      example the int8 copy of a bf16 base: the adapter applies to its approximated weights;
    * ``None``: any other checkpoint, including one fine-tuned from the same source.
    """
    fields = _fields(metadata)
    expected = base.get("weights_sha256")
    if expected and fields["weights_sha256"] == expected:
        return "exact"
    training = fields["training"]
    repo, revision = base.get("source_repo"), base.get("source_revision")
    if not repo or not revision or base.get("provenance", "imported") != "imported":
        return None
    if training.get("provenance") != "imported" or (training.get("source_repo"), training.get("source_revision")) != (
            repo, revision):
        return None
    for key in ("model_config_sha256", "tokenizer_fingerprint"):
        if not base.get(key) or fields[key] != base[key]:
            return None
    return "same source"


@dataclass
class AdapterFile:
    path: Path
    config: dict[str, Any]
    state: dict[str, torch.Tensor]

    @property
    def lora_config(self) -> LoRAConfig:
        lora = self.config["lora"]
        return LoRAConfig(rank=int(lora["rank"]), alpha=float(lora["alpha"]), dropout=float(lora["dropout"]),
                          target_modules=list(lora["target_modules"]),
                          activation_checkpointing=bool(lora.get("activation_checkpointing", True)))

    @property
    def base(self) -> dict[str, Any]:
        return dict(self.config["base"])

    @property
    def trained(self) -> bool:
        return bool(self.config.get("trained"))


def save_adapter(directory: str | Path, adapters: LoRAAdapters, *, base: Mapping[str, Any], name: str,
                 trained: bool, training: Mapping[str, Any] | None = None, overwrite: bool = False,
                 dtype: torch.dtype = torch.float32) -> Path:
    """Write ``adapter.safetensors`` and ``adapter_config.json`` (atomically, via a temporary directory)."""
    out = Path(directory)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise CheckpointError(f"{out} exists and is not empty (pass overwrite=True to replace it)")
    if not base.get("weights_sha256"):
        raise CheckpointError("an adapter must record its base checkpoint's weights_sha256")
    if trained and not training:
        raise CheckpointError("a trained adapter needs a training record")
    tmp = out.parent / f".{out.name}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    state = {k: v.to(dtype) for k, v in adapters.adapter_state().items()}
    save_file(state, tmp / ADAPTER_WEIGHTS_FILE, metadata={"format": "pt", "writer": "foundation_model"})
    lora = adapters.config
    config = {
        "format": ADAPTER_FORMAT, "format_version": ADAPTER_FORMAT_VERSION, "name": name,
        "trained": trained, "created_at": utc_now_iso(),
        "lora": {"rank": lora.rank, "alpha": lora.alpha, "dropout": lora.dropout, "scaling": lora.scaling,
                 "target_modules": list(lora.target_modules), "activation_checkpointing": lora.activation_checkpointing},
        "num_parameters": adapters.num_parameters(), "num_layers_adapted": len(adapters.targets),
        "dtype": str(dtype).removeprefix("torch."),
        "weights_file": ADAPTER_WEIGHTS_FILE, "weights_sha256": sha256_file(tmp / ADAPTER_WEIGHTS_FILE),
        "base": dict(base), "training": dict(training) if training else None,
    }
    (tmp / ADAPTER_CONFIG_FILE).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return out


def is_adapter_directory(directory: str | Path) -> bool:
    return (Path(directory) / ADAPTER_CONFIG_FILE).is_file()


def load_adapter(directory: str | Path) -> AdapterFile:
    root = Path(directory)
    config_path = root / ADAPTER_CONFIG_FILE
    if not config_path.is_file():
        raise CheckpointError(f"{root} is not an adapter directory (no {ADAPTER_CONFIG_FILE})")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise CheckpointError(f"{config_path} is not valid JSON: {exc}") from exc
    if not isinstance(config, dict) or config.get("format") != ADAPTER_FORMAT:
        raise CheckpointError(f"{config_path} is not a {ADAPTER_FORMAT} adapter")
    if int(config.get("format_version", 0)) > ADAPTER_FORMAT_VERSION:
        raise CheckpointError(f"{config_path} uses a newer adapter format ({config.get('format_version')})")
    weights = root / str(config.get("weights_file", ADAPTER_WEIGHTS_FILE))
    if weights.parent != root or not weights.is_file():
        raise CheckpointError(f"adapter weights {weights.name} not found in {root}")
    if sha256_file(weights) != config.get("weights_sha256"):
        raise CheckpointError(f"{weights} does not match the SHA-256 recorded in {ADAPTER_CONFIG_FILE}")
    state = {k: v.float() for k, v in load_file(weights).items()}
    return AdapterFile(root, config, state)


def check_base(adapter: AdapterFile, metadata: CheckpointMetadata) -> str:
    """Refuse an adapter that was trained on a different base; return how this base matches
    (``"exact"`` or ``"same source"``, see :func:`base_match`)."""
    match = base_match(adapter.base, metadata)
    if match is None:
        expected = adapter.base.get("weights_sha256")
        source = adapter.base.get("source_repo")
        raise CheckpointError(f"adapter {adapter.path} was made for base weights {str(expected)[:16]}..."
                              + (f" (imported from {source})" if source else "")
                              + f", not {str(metadata.weights_sha256)[:16]}...")
    return match


def apply_adapter(model: nn.Module, metadata: CheckpointMetadata, adapter: AdapterFile | str | Path, *,
                  merge: bool = False) -> LoRAAdapters:
    """Attach a saved adapter to ``model`` (loaded from the checkpoint ``metadata`` describes)."""
    file = adapter if isinstance(adapter, AdapterFile) else load_adapter(adapter)
    match = check_base(file, metadata)
    adapters = attach_lora(model, file.lora_config)
    adapters.base_match = match
    adapters.load_adapter_state(file.state)
    adapters.eval()
    if merge:
        adapters.merge()
        adapters.remove()
    return adapters


__all__ = [
    "ADAPTER_CONFIG_FILE", "ADAPTER_WEIGHTS_FILE", "AdapterFile", "LoRAAdapter", "LoRAAdapters", "apply_adapter",
    "attach_lora", "base_identity", "base_match", "check_base", "is_adapter_directory", "load_adapter", "save_adapter",
    "set_activation_checkpointing",
]
