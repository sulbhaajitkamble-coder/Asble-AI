"""Import open models published on Hugging Face into this engine, one tensor at a time.

Supported architectures (``config.json`` ``model_type``):

``qwen2``  Qwen2 / Qwen2.5 and models built on them (Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen):
           attention with q/k/v biases; see :mod:`foundation_model.interop.qwen2`.
``qwen3``  Qwen3: no attention biases, an RMSNorm on every query and key head before the
           rotary embedding (QK-norm), and a head size given explicitly (``head_dim``).
``llama``  Llama-family decoders such as SmolLM2: no biases by default.

All three are the decoder this project implements (pre-norm RMSNorm, grouped-query attention
with rotary embeddings, SwiGLU), so the weights run on this project's own code; nothing from
the publisher's code is used or executed.  Source files are read as data: ``config.json``
(JSON), the ``.safetensors`` shards (validated plain tensors, memory-mapped) and
``tokenizer.json``.

Weight mapping (per layer ``i``; values are copied, only regrouped)::

    model.embed_tokens.weight                 -> model.embed_tokens.embedding.weight
    layers.i.input_layernorm.weight           -> layers.i.attention_norm.weight
    layers.i.self_attn.{q,k,v}_proj.weight    -> layers.i.attention.qkv_proj.weight  (concatenated [q|k|v])
    layers.i.self_attn.{q,k,v}_proj.bias      -> layers.i.attention.qkv_proj.bias    (when the model has them)
    layers.i.self_attn.o_proj.{weight,bias}   -> layers.i.attention.o_proj.{weight,bias}
    layers.i.self_attn.{q,k}_norm.weight      -> layers.i.attention.qk_norm.{q,k}_norm.weight  (qwen3)
    layers.i.post_attention_layernorm.weight  -> layers.i.ffn_norm.weight
    layers.i.mlp.{gate,up}_proj.weight        -> layers.i.ffn.gate_up_proj.weight     (concatenated [gate|up])
    layers.i.mlp.down_proj.weight             -> layers.i.ffn.down_proj.weight
    model.norm.weight                         -> model.final_norm.weight
    lm_head.weight (untied models only)       -> lm_head.proj.weight

Qwen2 has q/k/v biases but no output-projection bias; this engine gives the output projection
a bias whenever the attention has biases, so a zero bias is added (it changes nothing).

**Streaming.**  Output tensors are produced and written one at a time, in the order they are
stored, so converting needs memory for about one tensor (plus the memory-mapped source pages,
which the system can drop), not for the whole model.  A 15 GB model converts on an 8 GB
machine.  With ``quantization`` the linear layers are stored as int8 or int4
(:mod:`foundation_model.architecture.quantization`); the provenance record then says the
values were approximated.

For ``qwen2`` the result is byte-for-byte what :func:`foundation_model.interop.qwen2.import_qwen2`
writes, so an existing pinned import still verifies.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from foundation_model.architecture.model.language_model import FoundationLM
from foundation_model.architecture.quantization import (
    QuantSpec,
    apply_quantization,
    quantize_weight,
    quantized_entry_shapes,
    quantized_module_names,
)
from foundation_model.core.config import (
    AttentionConfig,
    FeedForwardConfig,
    ModelConfig,
    NormConfig,
    OutputConfig,
    RoPEConfig,
    sha256_file,
)
from foundation_model.core.errors import CheckpointError, ConfigError
from foundation_model.core.metadata import CheckpointMetadata, WeightsStatus, utc_now_iso
from foundation_model.interop.converters import converter_record
from foundation_model.interop.qwen2 import QWEN2_TOKENIZER_PROFILE, ImportSource, qwen2_model_config
from foundation_model.interop.safetensors_format import (
    _DTYPES,
    _TORCH_TO_NAME,
    SafetensorsHeader,
    _tensor_bytes,
    layout_alignment,
    load_file,
    padded_header,
    read_header,
    tensor_order,
)
from foundation_model.runtime.model_loader import write_checkpoint_files
from foundation_model.tokenizer.pretrained import PRETRAINED_TOKENIZER_FILE, PretrainedBPETokenizer, TokenizerProfile

__all__ = [
    "ARCHITECTURES",
    "TOKENIZER_PROFILES",
    "PlannedTensor",
    "SourceTensors",
    "check_headers",
    "hf_model_config",
    "import_hf_model",
    "plan_tensors",
    "profile_for",
    "write_safetensors_stream",
]

ARCHITECTURES = ("qwen2", "qwen3", "llama")

# How each family's added tokens are used.  Blocked tokens can never be generated: a chat model
# must not open a turn by itself, invent a tool result, or emit vision / code-corpus markers.
QWEN3_TOKENIZER_PROFILE = TokenizerProfile(
    **{**QWEN2_TOKENIZER_PROFILE.to_dict(),
       "blocked_tokens": (*QWEN2_TOKENIZER_PROFILE.blocked_tokens, "<tool_response>", "</tool_response>")})
DEEPSEEK_R1_TOKENIZER_PROFILE = TokenizerProfile(
    eos_token="<｜end▁of▁sentence｜>", pad_token="<｜end▁of▁sentence｜>", bos_token="<｜begin▁of▁sentence｜>",
    chat_format="deepseek-r1", turn_start=None, turn_end=None,
    blocked_tokens=("<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<|EOT|>", "<|quad_start|>",
                    "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>",
                    "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
                    "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"),
)
SMOLLM2_TOKENIZER_PROFILE = TokenizerProfile(
    eos_token="<|im_end|>", pad_token="<|im_end|>", bos_token=None, chat_format="chatml",
    turn_start="<|im_start|>", turn_end="<|im_end|>",
    blocked_tokens=("<|im_start|>", "<repo_name>", "<reponame>", "<file_sep>", "<filename>", "<gh_stars>",
                    "<issue_start>", "<issue_comment>", "<issue_closed>", "<jupyter_start>", "<jupyter_text>",
                    "<jupyter_code>", "<jupyter_output>", "<jupyter_script>", "<empty_output>"),
)
TOKENIZER_PROFILES: dict[str, TokenizerProfile] = {
    "qwen2": QWEN2_TOKENIZER_PROFILE, "qwen3": QWEN3_TOKENIZER_PROFILE,
    "deepseek-r1": DEEPSEEK_R1_TOKENIZER_PROFILE, "smollm2": SMOLLM2_TOKENIZER_PROFILE,
}
_LICENSE_FILES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE")
_FLOAT_SOURCE_DTYPES = ("BF16", "F16", "F32")
_IGNORED_SUFFIXES = ("rotary_emb.inv_freq",)  # a buffer some older exports store; recomputed here
_TORCH_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


# ---------------------------------------------------------------------------------- configuration
def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckpointError(f"{path} is not a JSON object")
    return data


def _int(hf: Mapping[str, Any], key: str) -> int:
    value = hf.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise CheckpointError(f"config.json: {key} must be a positive integer, got {value!r}")
    return value


def _check_common(hf: Mapping[str, Any]) -> None:
    if hf.get("hidden_act", "silu") != "silu":
        raise CheckpointError(f"config.json: hidden_act {hf.get('hidden_act')!r} is not supported (only silu)")
    if hf.get("use_sliding_window"):
        raise CheckpointError("config.json: sliding-window attention is enabled; importing it is not supported")
    scaling = hf.get("rope_scaling")
    if scaling not in (None, {}) and not (isinstance(scaling, dict)
                                          and scaling.get("type", scaling.get("rope_type")) == "default"):
        raise CheckpointError(f"config.json: rope_scaling {scaling!r} is not supported by this importer")
    if hf.get("attention_dropout", 0.0) not in (0, 0.0):
        raise CheckpointError("config.json: attention_dropout must be 0 for inference")
    if hf.get("mlp_bias"):
        raise CheckpointError("config.json: biases in the feed-forward layers are not supported")
    if hf.get("pretraining_tp", 1) not in (None, 1):
        raise CheckpointError("config.json: pretraining_tp other than 1 is not supported")


def hf_model_config(hf: Mapping[str, Any], *, name: str, max_seq_len: int | None = None,
                    dtype: str = "bfloat16", description: str = "") -> ModelConfig:
    """Translate a ``config.json`` of a supported architecture into a :class:`ModelConfig`."""
    model_type = hf.get("model_type")
    if model_type == "qwen2":  # unchanged, so existing imports stay byte-identical
        return qwen2_model_config(hf, name=name, max_seq_len=max_seq_len, dtype=dtype, description=description)
    if model_type not in ("qwen3", "llama"):
        raise CheckpointError(f"config.json: model_type {model_type!r} is not supported (supported: {', '.join(ARCHITECTURES)})")
    _check_common(hf)
    hidden, heads = _int(hf, "hidden_size"), _int(hf, "num_attention_heads")
    kv_heads = _int(hf, "num_key_value_heads") if hf.get("num_key_value_heads") is not None else heads
    head_dim = _int(hf, "head_dim") if hf.get("head_dim") is not None else hidden // heads
    if heads % kv_heads or (hf.get("head_dim") is None and hidden % heads):
        raise CheckpointError("config.json: hidden_size / num_attention_heads / num_key_value_heads are inconsistent")
    positions = _int(hf, "max_position_embeddings")
    config = ModelConfig(
        name=name,
        description=description,
        vocab_size=_int(hf, "vocab_size"),
        hidden_size=hidden,
        num_layers=_int(hf, "num_hidden_layers"),
        max_seq_len=min(max_seq_len, positions) if max_seq_len else positions,
        attention=AttentionConfig(num_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
                                  bias=bool(hf.get("attention_bias", False)), qk_norm=model_type == "qwen3"),
        rope=RoPEConfig(theta=float(hf.get("rope_theta", 10_000.0)), rotary_fraction=1.0, interleaved=False),
        ffn=FeedForwardConfig(type="swiglu", intermediate_size=_int(hf, "intermediate_size"), activation="silu", bias=False),
        norm=NormConfig(type="rmsnorm", eps=float(hf.get("rms_norm_eps", 1e-6)), placement="pre"),
        output=OutputConfig(tie_word_embeddings=bool(hf.get("tie_word_embeddings", False))),
        dtype=dtype,  # type: ignore[arg-type]
    )
    return config.validate()


# ---------------------------------------------------------------------------------- tensor plan
@dataclass(frozen=True)
class PlannedTensor:
    """One output tensor: where its values come from (``op`` is ``copy``, ``cat`` or ``zeros``)."""

    name: str
    shape: tuple[int, ...]
    op: str
    sources: tuple[str, ...] = ()


@dataclass
class SourceTensors:
    """The tensor names, dtypes and shapes of a model's safetensors shards (data read lazily)."""

    headers: list[SafetensorsHeader]
    index: dict[str, tuple[str, tuple[int, ...], int]] = field(default_factory=dict)  # name -> dtype, shape, shard
    _maps: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)

    @classmethod
    def from_headers(cls, headers: Sequence[SafetensorsHeader]) -> SourceTensors:
        out = cls(list(headers))
        for shard, header in enumerate(out.headers):
            for name, info in header.tensors.items():
                if name in out.index:
                    raise CheckpointError(f"tensor {name!r} appears in more than one shard")
                out.index[name] = (info.dtype, tuple(info.shape), shard)
        return out

    @classmethod
    def from_directory(cls, directory: Path) -> SourceTensors:
        return cls.from_headers(_weight_headers(directory))

    def shapes(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        return {name: (dtype, shape) for name, (dtype, shape, _shard) in self.index.items()}

    def get(self, name: str) -> torch.Tensor:
        if name not in self.index:
            raise CheckpointError(f"the source weights have no tensor {name!r}")
        shard = self.index[name][2]
        if shard not in self._maps:
            header = self.headers[shard]
            self._maps[shard] = load_file(header.path, header=header)  # memory-mapped views
        return self._maps[shard][name]


def _weight_headers(directory: Path) -> list[SafetensorsHeader]:
    single = directory / "model.safetensors"
    if single.is_file():
        return [read_header(single)]
    index_path = directory / "model.safetensors.index.json"
    if not index_path.is_file():
        raise CheckpointError(f"{directory} has neither model.safetensors nor model.safetensors.index.json")
    weight_map = _read_json(index_path).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise CheckpointError(f"{index_path} has no weight_map")
    shards = sorted(set(weight_map.values()))
    for shard in shards:
        if not isinstance(shard, str) or "/" in shard or "\\" in shard or shard.startswith(".") or not shard.endswith(".safetensors"):
            raise CheckpointError(f"{index_path} names an invalid shard file {shard!r}")
    headers = [read_header(directory / shard) for shard in shards]
    listed = set(weight_map)
    stored = {name for header in headers for name in header.tensors}
    if listed != stored:
        raise CheckpointError(f"{index_path} does not list the tensors the shards hold "
                              f"(unlisted: {sorted(stored - listed)[:3]}, missing: {sorted(listed - stored)[:3]})")
    return headers


def plan_tensors(config: ModelConfig, model_type: str,
                 available: Mapping[str, tuple[str, tuple[int, ...]]]) -> tuple[list[PlannedTensor], list[tuple[str, str]]]:
    """The output tensors and the pairs of source tensors that must be equal (a stored tied head).

    ``available`` maps source names to ``(dtype, shape)``, as a safetensors header gives them,
    so a model can be checked against this importer without downloading its weights.
    """
    if model_type not in ARCHITECTURES:
        raise CheckpointError(f"model_type {model_type!r} is not supported")
    used: set[str] = set()

    def source(name: str, shape: tuple[int, ...]) -> str:
        if name not in available:
            raise CheckpointError(f"the source weights have no tensor {name!r}")
        dtype, found = available[name]
        if tuple(found) != shape:
            raise CheckpointError(f"{name}: expected shape {shape}, got {tuple(found)}")
        if dtype not in _FLOAT_SOURCE_DTYPES:
            raise CheckpointError(f"{name}: dtype {dtype} is not a floating-point weight")
        used.add(name)
        return name

    d, hd = config.hidden_size, config.head_dim
    q_size, kv_size, ffn = config.num_heads * hd, config.num_kv_heads * hd, config.intermediate_size
    bias = config.attention.bias
    plan = [PlannedTensor("model.embed_tokens.embedding.weight", (config.vocab_size, d), "copy",
                          (source("model.embed_tokens.weight", (config.vocab_size, d)),))]
    for i in range(config.num_layers):
        src, dst = f"model.layers.{i}.", f"model.layers.{i}."
        attn = src + "self_attn."
        plan.append(PlannedTensor(dst + "attention_norm.weight", (d,), "copy", (source(src + "input_layernorm.weight", (d,)),)))
        plan.append(PlannedTensor(dst + "attention.qkv_proj.weight", (q_size + 2 * kv_size, d), "cat", (
            source(attn + "q_proj.weight", (q_size, d)), source(attn + "k_proj.weight", (kv_size, d)),
            source(attn + "v_proj.weight", (kv_size, d)))))
        if bias:
            plan.append(PlannedTensor(dst + "attention.qkv_proj.bias", (q_size + 2 * kv_size,), "cat", (
                source(attn + "q_proj.bias", (q_size,)), source(attn + "k_proj.bias", (kv_size,)),
                source(attn + "v_proj.bias", (kv_size,)))))
        plan.append(PlannedTensor(dst + "attention.o_proj.weight", (d, q_size), "copy", (source(attn + "o_proj.weight", (d, q_size)),)))
        if bias:
            if model_type == "qwen2":  # Qwen2 has no output bias: a zero bias changes nothing
                plan.append(PlannedTensor(dst + "attention.o_proj.bias", (d,), "zeros", (attn + "o_proj.weight",)))
            else:
                plan.append(PlannedTensor(dst + "attention.o_proj.bias", (d,), "copy", (source(attn + "o_proj.bias", (d,)),)))
        if config.attention.qk_norm:
            plan.append(PlannedTensor(dst + "attention.qk_norm.q_norm.weight", (hd,), "copy", (source(attn + "q_norm.weight", (hd,)),)))
            plan.append(PlannedTensor(dst + "attention.qk_norm.k_norm.weight", (hd,), "copy", (source(attn + "k_norm.weight", (hd,)),)))
        plan.append(PlannedTensor(dst + "ffn_norm.weight", (d,), "copy", (source(src + "post_attention_layernorm.weight", (d,)),)))
        plan.append(PlannedTensor(dst + "ffn.gate_up_proj.weight", (2 * ffn, d), "cat", (
            source(src + "mlp.gate_proj.weight", (ffn, d)), source(src + "mlp.up_proj.weight", (ffn, d)))))
        plan.append(PlannedTensor(dst + "ffn.down_proj.weight", (d, ffn), "copy", (source(src + "mlp.down_proj.weight", (d, ffn)),)))
    plan.append(PlannedTensor("model.final_norm.weight", (d,), "copy", (source("model.norm.weight", (d,)),)))
    equal: list[tuple[str, str]] = []
    if config.output.tie_word_embeddings:
        if "lm_head.weight" in available:  # some exports store the tied copy; it must equal the embedding
            source("lm_head.weight", (config.vocab_size, d))
            equal.append(("lm_head.weight", "model.embed_tokens.weight"))
    else:
        plan.append(PlannedTensor("lm_head.proj.weight", (config.vocab_size, d), "copy",
                                  (source("lm_head.weight", (config.vocab_size, d)),)))
    unknown = sorted(n for n in set(available) - used if not n.endswith(_IGNORED_SUFFIXES))
    if unknown:
        raise CheckpointError(f"the source has tensors this architecture does not use: {unknown[:5]}")
    return plan, equal


def _expected_state(config: ModelConfig, quantization: QuantSpec | None) -> tuple[dict[str, tuple[int, ...]], list[str], int]:
    """Names and shapes of the engine's state dict (meta device), the quantized modules, the parameter count."""
    with torch.device("meta"):
        probe = FoundationLM(config, init_weights=False)
        num_parameters = probe.num_parameters()
        names = quantized_module_names(probe, quantization) if quantization is not None else []
        if quantization is not None:
            try:
                apply_quantization(probe, quantization)
            except ConfigError as exc:
                raise CheckpointError(f"this model cannot be stored as {quantization.label}: {exc}; "
                                      "use int8 or full precision") from exc
    return {k: tuple(v.shape) for k, v in probe.state_dict().items()}, names, num_parameters


@dataclass(frozen=True)
class _Entry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    planned: PlannedTensor
    quant_suffix: str | None = None  # set for the stored parts of a quantized weight


def _entries(plan: list[PlannedTensor], quantized: list[str], quantization: QuantSpec | None,
             dtype: str) -> list[_Entry]:
    out_dtype = _TORCH_TO_NAME[_TORCH_DTYPES[dtype]]
    targets = {f"{name}.weight": name for name in quantized}
    entries: list[_Entry] = []
    for item in plan:
        module = targets.get(item.name)
        if module is None:
            entries.append(_Entry(item.name, out_dtype, item.shape, item))
            continue
        assert quantization is not None
        rows, cols = item.shape
        for suffix, (st_dtype, shape) in quantized_entry_shapes(rows, cols, quantization).items():
            entries.append(_Entry(f"{module}.{suffix}", st_dtype, shape, item, suffix))
    return entries


def check_headers(hf: Mapping[str, Any], available: Mapping[str, tuple[str, tuple[int, ...]]], *,
                  quantization: QuantSpec | None = None, max_seq_len: int | None = None) -> dict[str, Any]:
    """Check a model's ``config.json`` and tensor headers against this importer (no weights needed)."""
    config = hf_model_config(hf, name="header-check", max_seq_len=max_seq_len)
    plan, equal = plan_tensors(config, str(hf.get("model_type")), available)
    expected, quantized, num_parameters = _expected_state(config, quantization)
    entries = _entries(plan, quantized, quantization, "bfloat16")
    produced = {e.name: e.shape for e in entries}
    if produced != expected:
        missing, extra = sorted(set(expected) - set(produced)), sorted(set(produced) - set(expected))
        wrong = sorted(n for n in set(expected) & set(produced) if expected[n] != produced[n])
        raise CheckpointError(f"converted weights would not fit the architecture "
                              f"(missing {missing[:3]}, extra {extra[:3]}, wrong shape {wrong[:3]})")
    stored = sum(_DTYPES[e.dtype][0].itemsize * max(1, _numel(e.shape)) for e in entries)
    return {"config": config, "num_parameters": num_parameters, "weights_bytes": stored, "tensors": len(entries),
            "tied_copy_checked": bool(equal)}


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


# ---------------------------------------------------------------------------------- writing
def write_safetensors_stream(path: str | Path, entries: Sequence[tuple[str, str, tuple[int, ...]]],
                             produce: Callable[[str], torch.Tensor], *, metadata: Mapping[str, str] | None = None,
                             progress: Callable[[int, int, str], None] | None = None) -> str:
    """Write a safetensors file whose tensors are produced one at a time; returns its SHA-256.

    ``entries`` declares every tensor's name, safetensors dtype and shape up front (the header
    comes first in the file).  Tensors are then requested with ``produce(name)`` in the order
    and layout :func:`~foundation_model.interop.safetensors_format.save_file` uses, so equal
    inputs give byte-identical files.  The file appears under its name only when complete.
    """
    path = Path(path)
    declared: dict[str, Any] = {}
    if metadata:
        declared["__metadata__"] = dict(metadata)
    names = [name for name, _dtype, _shape in entries]
    if len(names) != len(set(names)):
        raise CheckpointError("duplicate tensor names")
    info = {name: (dtype, tuple(shape)) for name, dtype, shape in entries}
    for name, (dtype, _shape) in info.items():
        if dtype not in _DTYPES:
            raise CheckpointError(f"tensor {name!r}: unknown dtype {dtype}")
    sizes = {name: _numel(shape) * _DTYPES[dtype][0].itemsize for name, (dtype, shape) in info.items()}
    align = layout_alignment(dtype for dtype, _shape in info.values())
    order = tensor_order(sizes, align)
    offset = 0
    for name in order:
        dtype, shape = info[name]
        declared[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + sizes[name]]}
        offset += sizes[name]
    header = padded_header(declared, align)
    digest = hashlib.sha256()
    tmp = path.with_name(path.name + ".partial")
    written = 0
    try:
        with tmp.open("wb") as handle:
            for chunk in (struct.pack("<Q", len(header)), header):
                handle.write(chunk)
                digest.update(chunk)
            for name in order:
                dtype, shape = info[name]
                tensor = produce(name)
                if _TORCH_TO_NAME.get(tensor.dtype) != dtype or tuple(tensor.shape) != shape:
                    raise CheckpointError(f"tensor {name!r} came out as {tensor.dtype} {tuple(tensor.shape)}, "
                                          f"not the declared {dtype} {shape}")
                if tensor.numel():
                    data = _tensor_bytes(tensor).data
                    handle.write(data)
                    digest.update(data)
                    written += len(data)
                if progress is not None:
                    progress(written, offset, name)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


class _Producer:
    """Builds each output tensor from the memory-mapped sources (one quantized weight cached)."""

    def __init__(self, sources: SourceTensors, entries: list[_Entry], dtype: torch.dtype,
                 quantization: QuantSpec | None) -> None:
        self.sources = sources
        self.by_name = {e.name: e for e in entries}
        self.dtype = dtype
        self.quantization = quantization
        self._cached: tuple[str, dict[str, torch.Tensor]] | None = None

    def build(self, item: PlannedTensor) -> torch.Tensor:
        if item.op == "zeros":
            return torch.zeros(item.shape, dtype=self.dtype)
        parts = [self.sources.get(n).to(self.dtype) for n in item.sources]
        tensor = parts[0] if item.op == "copy" else torch.cat(parts, 0)
        if tuple(tensor.shape) != item.shape:  # pragma: no cover - the plan checked the headers
            raise CheckpointError(f"{item.name}: built shape {tuple(tensor.shape)} is not {item.shape}")
        return tensor

    def __call__(self, name: str) -> torch.Tensor:
        entry = self.by_name[name]
        if entry.quant_suffix is None:
            return self.build(entry.planned)
        assert self.quantization is not None
        if self._cached is None or self._cached[0] != entry.planned.name:
            weight = self.build(entry.planned)
            self._cached = (entry.planned.name, quantize_weight(weight, self.quantization))
        return self._cached[1][entry.quant_suffix]


# ---------------------------------------------------------------------------------- import
def profile_for(tokenizer_json: Path, base: TokenizerProfile = QWEN2_TOKENIZER_PROFILE) -> TokenizerProfile:
    """``base``, keeping only the blocked tokens this vocabulary actually has."""
    data = _read_json(tokenizer_json)
    contents = {t.get("content") for t in data.get("added_tokens", []) if isinstance(t, dict)}
    blocked = tuple(t for t in base.blocked_tokens if t in contents)
    return TokenizerProfile(**{**base.to_dict(), "blocked_tokens": blocked})


def _changes(model_type: str, config: ModelConfig, quantization: QuantSpec | None) -> list[str]:
    changes = ["renamed tensors", "concatenated q/k/v projections into qkv_proj",
               "concatenated gate/up projections into gate_up_proj"]
    if model_type == "qwen2":
        changes.append("added a zero attention output bias")
    if quantization is not None:
        changes.append(f"stored the linear-layer weights as {quantization.label} (approximated values)")
    return changes


def import_hf_model(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    name: str,
    source: ImportSource,
    max_seq_len: int | None = None,
    dtype: str = "bfloat16",
    quantization: QuantSpec | None = None,
    tokenizer_profile: TokenizerProfile | str | None = None,
    chat: Mapping[str, Any] | None = None,
    recorded_sha256: Mapping[str, str] | None = None,
    overwrite: bool = False,
    progress: Callable[[int, int, str], None] | None = None,
) -> CheckpointMetadata:
    """Convert a downloaded model directory into a checkpoint of this engine, tensor by tensor.

    Files named in ``source.expected_sha256`` are hashed and must match.  ``recorded_sha256``
    lists hashes the caller already verified (e.g. while downloading); they are recorded in
    the provenance without hashing the files again.
    """
    src = Path(source_dir)
    if not src.is_dir():
        raise CheckpointError(f"{src} is not a directory")
    out = Path(out_dir)
    if out.resolve().is_relative_to(src.resolve()):
        raise CheckpointError("the output directory must not be inside the source model directory")
    if dtype not in _TORCH_DTYPES:
        raise CheckpointError(f"dtype must be one of {sorted(_TORCH_DTYPES)}")
    if quantization is not None:
        quantization.validate()
        if dtype != "bfloat16":
            raise CheckpointError("quantized models are stored with bfloat16 scales and run in bfloat16")
    verified: dict[str, str] = dict(recorded_sha256 or {})
    for file_name, pinned in source.expected_sha256.items():
        if "/" in file_name or file_name.startswith("."):
            raise CheckpointError(f"invalid file name {file_name!r} in expected_sha256")
        actual = sha256_file(src / file_name)
        if actual != pinned:
            raise CheckpointError(f"{file_name}: SHA-256 {actual} does not match the pinned {pinned}")
        verified[file_name] = actual

    hf = _read_json(src / "config.json")
    model_type = str(hf.get("model_type"))
    config = hf_model_config(hf, name=name, max_seq_len=max_seq_len, dtype=dtype,
                             description=f"{source.repo_id} (revision {source.revision}) imported for the Asble engine")
    sources = SourceTensors.from_directory(src)
    plan, equal = plan_tensors(config, model_type, sources.shapes())
    expected, quantized, num_parameters = _expected_state(config, quantization)
    entries = _entries(plan, quantized, quantization, dtype)
    produced = {e.name: e.shape for e in entries}
    if produced != expected:
        missing, extra = sorted(set(expected) - set(produced)), sorted(set(produced) - set(expected))
        raise CheckpointError(f"converted weights do not fit the architecture (missing {missing[:3]}, extra {extra[:3]})")
    tied_notes = []
    for left, right in equal:
        # config.json ties the output layer to the embedding, so (as in Hugging Face Transformers,
        # which re-ties them after loading) the embedding is used for both and the stored copy is unused
        if torch.equal(sources.get(left), sources.get(right)):
            tied_notes.append(f"dropped {left}, an identical copy of the tied {right}")
        else:
            tied_notes.append(f"ignored {left}, which differs from {right}: config.json ties them, so the embedding "
                              "is used for both, as Hugging Face Transformers does")

    if isinstance(tokenizer_profile, str):
        if tokenizer_profile not in TOKENIZER_PROFILES:
            raise CheckpointError(f"unknown tokenizer profile {tokenizer_profile!r} (known: {sorted(TOKENIZER_PROFILES)})")
        profile = profile_for(src / PRETRAINED_TOKENIZER_FILE, TOKENIZER_PROFILES[tokenizer_profile])
    else:
        profile = tokenizer_profile or profile_for(src / PRETRAINED_TOKENIZER_FILE)
    tokenizer = PretrainedBPETokenizer.from_file(
        src / PRETRAINED_TOKENIZER_FILE, profile, name=f"{name}-tokenizer", padded_vocab_size=config.vocab_size,
        source={"repo_id": source.repo_id, "revision": source.revision, "license": source.license})

    if out.exists() and any(out.iterdir()) and not overwrite:
        raise CheckpointError(f"{out} is not empty; pass overwrite=True to replace its files")
    out.mkdir(parents=True, exist_ok=True)
    producer = _Producer(sources, entries, _TORCH_DTYPES[dtype], quantization)
    weights_sha256 = write_safetensors_stream(
        out / "model.safetensors", [(e.name, e.dtype, e.shape) for e in entries], producer,
        metadata={"format": "pt", "writer": "foundation_model"}, progress=progress)
    del producer, sources

    provenance = {
        "provenance": "imported",
        "note": ("weights trained by the publisher named below, not by this project; values copied unchanged"
                 if quantization is None else
                 "weights trained by the publisher named below, not by this project; linear-layer values "
                 f"approximated as {quantization.label}"),
        "trained_by": source.trained_by,
        "source_repo": source.repo_id,
        "source_revision": source.revision,
        "source_url": source.url,
        "license": source.license,
        "source_sha256": verified,
        "source_config": {k: hf[k] for k in sorted(hf) if isinstance(hf[k], (str, int, float, bool))},
        "imported_at": utc_now_iso(),
        "converter": converter_record("hf-import"),
        "changes": _changes(model_type, config, quantization) + tied_notes,
    }
    extras: dict[str, Any] = {"base_model": source.repo_id, "license": source.license}
    if quantization is not None:
        extras["quantization"] = quantization.to_dict()
    if chat:
        extras["chat"] = dict(chat)
    metadata = write_checkpoint_files(
        config, out, weights_file="model.safetensors", weights_sha256=weights_sha256, dtype=dtype,
        num_parameters=num_parameters, weights_status=WeightsStatus.TRAINED, tokenizer=tokenizer,
        training=provenance, notes=f"Imported from {source.repo_id}@{source.revision}; trained by {source.trained_by}.",
        extras=extras)
    for license_name in _LICENSE_FILES:
        if (src / license_name).is_file():
            shutil.copyfile(src / license_name, out / license_name)
    changed = ("No weight value was changed." if quantization is None else
               f"The linear-layer weights were stored as {quantization.label}, which approximates their values.")
    extra_change = "a zero attention output bias was added, " if model_type == "qwen2" else ""
    (out / "NOTICE.asble.txt").write_text(
        f"This checkpoint contains the weights of {source.repo_id} (revision {source.revision}),\n"
        f"trained and published by {source.trained_by} under the {source.license} licence (see LICENSE).\n"
        "Modifications made for the Asble engine: tensors were renamed, the q/k/v and gate/up\n"
        f"projections were concatenated, {extra_change}and the files were converted.\n{changed}\n",
        encoding="utf-8")
    return metadata
