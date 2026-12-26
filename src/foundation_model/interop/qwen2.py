"""Import Qwen2 / Qwen2.5 weights published on Hugging Face into this project's engine.

The Qwen2 architecture is the same decoder this project implements (pre-norm RMSNorm,
grouped-query attention with rotary embeddings, SwiGLU), so its weights run on this
project's own code; nothing from the publisher's code is used or executed.  The source
directory is read as data: ``config.json`` (JSON), ``model.safetensors`` (validated plain
tensors, read by :mod:`foundation_model.interop.safetensors_format`) and
``tokenizer.json`` (parsed by HF ``tokenizers``).

Weight mapping (per layer ``i``; values are copied unchanged, only regrouped)::

    model.embed_tokens.weight                  -> model.embed_tokens.embedding.weight
    layers.i.input_layernorm.weight            -> layers.i.attention_norm.weight
    layers.i.self_attn.{q,k,v}_proj.weight     -> layers.i.attention.qkv_proj.weight   (concatenated [q|k|v])
    layers.i.self_attn.{q,k,v}_proj.bias       -> layers.i.attention.qkv_proj.bias     (concatenated [q|k|v])
    layers.i.self_attn.o_proj.weight           -> layers.i.attention.o_proj.weight
    (no bias in Qwen2)                         -> layers.i.attention.o_proj.bias = 0
    layers.i.post_attention_layernorm.weight   -> layers.i.ffn_norm.weight
    layers.i.mlp.{gate,up}_proj.weight         -> layers.i.ffn.gate_up_proj.weight     (concatenated [gate|up])
    layers.i.mlp.down_proj.weight              -> layers.i.ffn.down_proj.weight
    model.norm.weight                          -> model.final_norm.weight
    lm_head.weight (untied models only)        -> lm_head.proj.weight

The output-projection bias is the one addition: this engine gives the attention output a
bias whenever the QKV projection has one, and a zero bias leaves every output unchanged.

The written checkpoint is labelled ``trained`` with a provenance record naming who
trained the weights, the exact source revision, the source file hashes and the licence,
and carries the upstream licence text, so an imported model is never mistaken for one
trained by this project.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from foundation_model.architecture.model.language_model import FoundationLM
from foundation_model.core.config import (
    AttentionConfig,
    FeedForwardConfig,
    ModelConfig,
    NormConfig,
    OutputConfig,
    RoPEConfig,
    sha256_file,
)
from foundation_model.core.errors import CheckpointError
from foundation_model.core.metadata import CheckpointMetadata, WeightsStatus, utc_now_iso
from foundation_model.interop.converters import converter_record
from foundation_model.interop.safetensors_format import SafetensorsHeader, load_file, read_header
from foundation_model.runtime.model_loader import write_checkpoint
from foundation_model.tokenizer.pretrained import PRETRAINED_TOKENIZER_FILE, PretrainedBPETokenizer, TokenizerProfile

__all__ = ["QWEN2_TOKENIZER_PROFILE", "ImportSource", "convert_qwen2_state_dict", "import_qwen2", "qwen2_model_config"]

QWEN2_TOKENIZER_PROFILE = TokenizerProfile(
    eos_token="<|endoftext|>",
    pad_token="<|endoftext|>",
    bos_token=None,
    chat_format="chatml",
    turn_start="<|im_start|>",
    turn_end="<|im_end|>",
    # A text model must not open a new turn by itself or emit vision / grounding tokens.
    blocked_tokens=("<|im_start|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
                    "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
                    "<|image_pad|>", "<|video_pad|>"),
)
_LICENSE_FILES = ("LICENSE", "LICENSE.txt", "NOTICE")


@dataclass
class ImportSource:
    """Where imported weights came from (recorded verbatim in the checkpoint)."""

    repo_id: str
    revision: str
    license: str
    trained_by: str
    url: str | None = None
    expected_sha256: dict[str, str] = field(default_factory=dict)  # file name -> sha256 to verify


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


def qwen2_model_config(hf: Mapping[str, Any], *, name: str, max_seq_len: int | None = None,
                       dtype: str = "bfloat16", description: str = "") -> ModelConfig:
    """Translate a Qwen2 ``config.json`` into a :class:`ModelConfig`, refusing anything unsupported."""
    if hf.get("model_type") != "qwen2":
        raise CheckpointError(f"config.json: model_type {hf.get('model_type')!r} is not 'qwen2'")
    if hf.get("hidden_act", "silu") != "silu":
        raise CheckpointError(f"config.json: hidden_act {hf.get('hidden_act')!r} is not supported (only silu)")
    if hf.get("use_sliding_window"):
        raise CheckpointError("config.json: sliding-window attention is enabled; importing it is not supported")
    scaling = hf.get("rope_scaling")
    if scaling not in (None, {}) and not (isinstance(scaling, dict) and scaling.get("type", scaling.get("rope_type")) == "default"):
        raise CheckpointError(f"config.json: rope_scaling {scaling!r} is not supported by this importer")
    if hf.get("attention_dropout", 0.0) not in (0, 0.0):
        raise CheckpointError("config.json: attention_dropout must be 0 for inference")
    hidden, heads = _int(hf, "hidden_size"), _int(hf, "num_attention_heads")
    kv_heads = _int(hf, "num_key_value_heads") if "num_key_value_heads" in hf else heads
    if hidden % heads or heads % kv_heads:
        raise CheckpointError("config.json: hidden_size / num_attention_heads / num_key_value_heads are inconsistent")
    positions = _int(hf, "max_position_embeddings")
    config = ModelConfig(
        name=name,
        description=description,
        vocab_size=_int(hf, "vocab_size"),
        hidden_size=hidden,
        num_layers=_int(hf, "num_hidden_layers"),
        max_seq_len=min(max_seq_len, positions) if max_seq_len else positions,
        attention=AttentionConfig(num_heads=heads, num_kv_heads=kv_heads, head_dim=hidden // heads, bias=True,
                                  qk_norm=False),
        rope=RoPEConfig(theta=float(hf.get("rope_theta", 10_000.0)), rotary_fraction=1.0, interleaved=False),
        ffn=FeedForwardConfig(type="swiglu", intermediate_size=_int(hf, "intermediate_size"), activation="silu", bias=False),
        norm=NormConfig(type="rmsnorm", eps=float(hf.get("rms_norm_eps", 1e-6)), placement="pre"),
        output=OutputConfig(tie_word_embeddings=bool(hf.get("tie_word_embeddings", False))),
        dtype=dtype,  # type: ignore[arg-type]
    )
    return config.validate()


def convert_qwen2_state_dict(source: Mapping[str, torch.Tensor], config: ModelConfig,
                             *, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
    """Regroup Qwen2 tensors under this engine's names (see the module docstring)."""
    used: set[str] = set()

    def take(name: str) -> torch.Tensor:
        if name not in source:
            raise CheckpointError(f"the source weights have no tensor {name!r}")
        used.add(name)
        tensor = source[name]
        return tensor if dtype is None else tensor.to(dtype)

    def check(name: str, tensor: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        if tuple(tensor.shape) != shape:
            raise CheckpointError(f"{name}: expected shape {shape}, got {tuple(tensor.shape)}")
        return tensor

    d, q_size, kv_size, ffn = config.hidden_size, config.num_heads * config.head_dim, \
        config.num_kv_heads * config.head_dim, config.intermediate_size
    out: dict[str, torch.Tensor] = {
        "model.embed_tokens.embedding.weight": check("embed_tokens", take("model.embed_tokens.weight"), (config.vocab_size, d)),
    }
    for i in range(config.num_layers):
        src, dst = f"model.layers.{i}.", f"model.layers.{i}."
        attn = src + "self_attn."
        q_w, k_w, v_w = take(attn + "q_proj.weight"), take(attn + "k_proj.weight"), take(attn + "v_proj.weight")
        q_b, k_b, v_b = take(attn + "q_proj.bias"), take(attn + "k_proj.bias"), take(attn + "v_proj.bias")
        out[dst + "attention_norm.weight"] = check(f"layer {i} input_layernorm", take(src + "input_layernorm.weight"), (d,))
        out[dst + "attention.qkv_proj.weight"] = check(f"layer {i} qkv", torch.cat([q_w, k_w, v_w], 0), (q_size + 2 * kv_size, d))
        out[dst + "attention.qkv_proj.bias"] = check(f"layer {i} qkv bias", torch.cat([q_b, k_b, v_b], 0), (q_size + 2 * kv_size,))
        o_w = check(f"layer {i} o_proj", take(attn + "o_proj.weight"), (d, q_size))
        out[dst + "attention.o_proj.weight"] = o_w
        out[dst + "attention.o_proj.bias"] = torch.zeros(d, dtype=o_w.dtype)
        out[dst + "ffn_norm.weight"] = check(f"layer {i} post_attention_layernorm",
                                             take(src + "post_attention_layernorm.weight"), (d,))
        gate, up = take(src + "mlp.gate_proj.weight"), take(src + "mlp.up_proj.weight")
        out[dst + "ffn.gate_up_proj.weight"] = check(f"layer {i} gate_up", torch.cat([gate, up], 0), (2 * ffn, d))
        out[dst + "ffn.down_proj.weight"] = check(f"layer {i} down_proj", take(src + "mlp.down_proj.weight"), (d, ffn))
    out["model.final_norm.weight"] = check("final norm", take("model.norm.weight"), (d,))
    if config.output.tie_word_embeddings:
        if "lm_head.weight" in source:  # some exports store the tied copy; it must equal the embedding
            used.add("lm_head.weight")
            if not torch.equal(source["lm_head.weight"], source["model.embed_tokens.weight"]):
                raise CheckpointError("config ties the embeddings but lm_head.weight differs from embed_tokens")
    else:
        out["lm_head.proj.weight"] = check("lm_head", take("lm_head.weight"), (config.vocab_size, d))
    unknown = sorted(set(source) - used)
    if unknown:
        raise CheckpointError(f"the source has tensors this architecture does not use: {unknown[:5]}")
    return out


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
    return [read_header(directory / shard) for shard in shards]


def import_qwen2(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    name: str,
    source: ImportSource,
    max_seq_len: int | None = None,
    dtype: str = "bfloat16",
    overwrite: bool = False,
) -> CheckpointMetadata:
    """Convert a downloaded Qwen2 model directory into a checkpoint of this engine."""
    src = Path(source_dir)
    if not src.is_dir():
        raise CheckpointError(f"{src} is not a directory")
    out = Path(out_dir)
    if out.resolve().is_relative_to(src.resolve()):
        raise CheckpointError("the output directory must not be inside the source model directory")
    verified: dict[str, str] = {}
    for file_name, expected in source.expected_sha256.items():
        if "/" in file_name or file_name.startswith("."):
            raise CheckpointError(f"invalid file name {file_name!r} in expected_sha256")
        actual = sha256_file(src / file_name)
        if actual != expected:
            raise CheckpointError(f"{file_name}: SHA-256 {actual} does not match the pinned {expected}")
        verified[file_name] = actual

    hf = _read_json(src / "config.json")
    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    config = qwen2_model_config(hf, name=name, max_seq_len=max_seq_len, dtype=dtype,
                                description=f"{source.repo_id} (revision {source.revision}) imported for the Asble engine")
    tensors: dict[str, torch.Tensor] = {}
    for header in _weight_headers(src):
        overlap = set(tensors) & set(header.tensors)
        if overlap:
            raise CheckpointError(f"tensors appear in more than one shard: {sorted(overlap)[:3]}")
        tensors.update(load_file(header.path, header=header))
    state = convert_qwen2_state_dict(tensors, config, dtype=torch_dtype)

    with torch.device("meta"):  # check names and shapes against the real architecture, allocating nothing
        probe = FoundationLM(config, init_weights=False)
    expected_shapes = {k: tuple(v.shape) for k, v in probe.state_dict().items()}
    if set(expected_shapes) != set(state) or any(expected_shapes[k] != tuple(state[k].shape) for k in state):
        missing, extra = sorted(set(expected_shapes) - set(state)), sorted(set(state) - set(expected_shapes))
        raise CheckpointError(f"converted weights do not fit the architecture (missing {missing[:3]}, extra {extra[:3]})")
    num_parameters = probe.num_parameters()

    tokenizer = PretrainedBPETokenizer.from_file(
        src / PRETRAINED_TOKENIZER_FILE, _profile_for(src / PRETRAINED_TOKENIZER_FILE), name=f"{name}-tokenizer",
        padded_vocab_size=config.vocab_size, source={"repo_id": source.repo_id, "revision": source.revision,
                                                     "license": source.license})
    provenance = {
        "provenance": "imported",
        "note": "weights trained by the publisher named below, not by this project; values copied unchanged",
        "trained_by": source.trained_by,
        "source_repo": source.repo_id,
        "source_revision": source.revision,
        "source_url": source.url,
        "license": source.license,
        "source_sha256": verified,
        "source_config": {k: hf[k] for k in sorted(hf) if isinstance(hf[k], (str, int, float, bool))},
        "imported_at": utc_now_iso(),
        "converter": converter_record("qwen2-import"),
        "changes": ["renamed tensors", "concatenated q/k/v projections into qkv_proj",
                    "concatenated gate/up projections into gate_up_proj", "added a zero attention output bias"],
    }
    metadata = write_checkpoint(config, state, out, num_parameters=num_parameters, tokenizer=tokenizer,
                                weights_status=WeightsStatus.TRAINED, training=provenance, use_safetensors=True,
                                notes=f"Imported from {source.repo_id}@{source.revision}; trained by {source.trained_by}.",
                                extras={"base_model": source.repo_id, "license": source.license}, overwrite=overwrite)
    for license_name in _LICENSE_FILES:
        if (src / license_name).is_file():
            shutil.copyfile(src / license_name, out / license_name)
    (out / "NOTICE.asble.txt").write_text(
        f"This checkpoint contains the weights of {source.repo_id} (revision {source.revision}),\n"
        f"trained and published by {source.trained_by} under the {source.license} licence (see LICENSE).\n"
        "Modifications made for the Asble engine: tensors were renamed, the q/k/v and gate/up\n"
        "projections were concatenated, and a zero attention output bias was added.  No weight\n"
        "value was changed.\n", encoding="utf-8")
    return metadata


def _profile_for(tokenizer_json: Path) -> TokenizerProfile:
    """The Qwen2 profile, keeping only blocked tokens this vocabulary actually has."""
    data = _read_json(tokenizer_json)
    contents = {t.get("content") for t in data.get("added_tokens", []) if isinstance(t, dict)}
    blocked = tuple(t for t in QWEN2_TOKENIZER_PROFILE.blocked_tokens if t in contents)
    return TokenizerProfile(**{**QWEN2_TOKENIZER_PROFILE.to_dict(), "blocked_tokens": blocked})
