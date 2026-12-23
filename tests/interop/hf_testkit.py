"""Tiny random models in the Hugging Face layouts of Qwen2, Qwen3 and Llama, and an independent
float64 reference forward pass written directly against the published tensor names.

Used to test the streaming importer end to end without any real (multi-GB) weights.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from foundation_model.interop.safetensors_format import save_file

D, HEADS, KV_HEADS, LAYERS, FFN = 32, 4, 2, 2, 64
HEAD_DIM = {"qwen2": D // HEADS, "qwen3": 16, "llama": D // HEADS}  # qwen3: head size != hidden / heads
THETA = {"qwen2": 10_000.0, "qwen3": 1_000_000.0, "llama": 100_000.0}
EPS = {"qwen2": 1e-6, "qwen3": 1e-6, "llama": 1e-5}


def hf_config(model_type: str, vocab_size: int, *, tied: bool = True, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "model_type": model_type, "hidden_act": "silu", "hidden_size": D, "intermediate_size": FFN,
        "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "num_hidden_layers": LAYERS,
        "vocab_size": vocab_size, "max_position_embeddings": 4096, "rms_norm_eps": EPS[model_type],
        "rope_theta": THETA[model_type], "tie_word_embeddings": tied, "attention_dropout": 0.0, "torch_dtype": "bfloat16",
    }
    if model_type == "qwen2":
        config["use_sliding_window"] = False
    if model_type == "qwen3":
        config.update({"head_dim": HEAD_DIM["qwen3"], "attention_bias": False, "use_sliding_window": False})
    if model_type == "llama":
        config.update({"attention_bias": False, "mlp_bias": False, "pretraining_tp": 1})
    config.update(overrides)
    return config


def has_bias(model_type: str, config: dict[str, Any] | None = None) -> tuple[bool, bool]:
    """(q/k/v biases, output-projection bias) of the published layout."""
    if model_type == "qwen2":
        return True, False
    bias = bool((config or {}).get("attention_bias", False))
    return bias, bias


def hf_tensors(model_type: str, vocab_size: int, *, tied: bool = True, seed: int = 0,
               config: dict[str, Any] | None = None, ffn: int = FFN) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    hd = HEAD_DIM[model_type]
    q, kv = HEADS * hd, KV_HEADS * hd
    qkv_bias, o_bias = has_bias(model_type, config)

    def r(*shape: int, scale: float = 0.2) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * scale

    out = {"model.embed_tokens.weight": r(vocab_size, D), "model.norm.weight": 1 + r(D, scale=0.1)}
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        out.update({
            p + "input_layernorm.weight": 1 + r(D, scale=0.1), p + "post_attention_layernorm.weight": 1 + r(D, scale=0.1),
            p + "self_attn.q_proj.weight": r(q, D), p + "self_attn.k_proj.weight": r(kv, D),
            p + "self_attn.v_proj.weight": r(kv, D), p + "self_attn.o_proj.weight": r(D, q),
            p + "mlp.gate_proj.weight": r(ffn, D), p + "mlp.up_proj.weight": r(ffn, D), p + "mlp.down_proj.weight": r(D, ffn),
        })
        if qkv_bias:
            out.update({p + "self_attn.q_proj.bias": r(q), p + "self_attn.k_proj.bias": r(kv), p + "self_attn.v_proj.bias": r(kv)})
        if o_bias:
            out[p + "self_attn.o_proj.bias"] = r(D)
        if model_type == "qwen3":
            out.update({p + "self_attn.q_norm.weight": 1 + r(hd, scale=0.1), p + "self_attn.k_norm.weight": 1 + r(hd, scale=0.1)})
    if not tied:
        out["lm_head.weight"] = r(vocab_size, D)
    return out


def write_hf_dir(root: Path, model_type: str, tokenizer_json: bytes, vocab_size: int, *, tied: bool = True,
                 tensors: dict[str, torch.Tensor] | None = None, shards: int = 1,
                 config_overrides: dict[str, Any] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = hf_config(model_type, vocab_size, tied=tied, **(config_overrides or {}))
    (root / "config.json").write_text(json.dumps(config))
    tensors = tensors if tensors is not None else hf_tensors(model_type, vocab_size, tied=tied, config=config)
    if shards == 1:
        save_file(tensors, root / "model.safetensors", metadata={"format": "pt"})
    else:
        names = sorted(tensors)
        weight_map = {}
        for s in range(shards):
            part = names[s::shards]
            shard = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
            save_file({n: tensors[n] for n in part}, root / shard, metadata={"format": "pt"})
            weight_map.update({n: shard for n in part})
        (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (root / "tokenizer.json").write_bytes(tokenizer_json)
    (root / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n(test copy)\n")
    return root


def reference_logits(model_type: str, tensors: dict[str, torch.Tensor], ids: list[int], *, tied: bool = True) -> torch.Tensor:
    """Independent float64 forward pass (pre-norm decoder, GQA, RoPE, SwiGLU; QK-norm for qwen3)."""
    w = {k: v.double() for k, v in tensors.items()}
    hd, seq, eps = HEAD_DIM[model_type], len(ids), EPS[model_type]

    def norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))

    inv = 1.0 / (THETA[model_type] ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    freqs = torch.outer(torch.arange(seq, dtype=torch.float64), inv)
    cos, sin = torch.cat([freqs, freqs], -1).cos(), torch.cat([freqs, freqs], -1).sin()

    def rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
        return x * cos + torch.cat([-x2, x1], -1) * sin

    def proj(h: torch.Tensor, name: str) -> torch.Tensor:
        out = h @ w[name + ".weight"].T
        return out + w[name + ".bias"] if name + ".bias" in w else out

    x = w["model.embed_tokens.weight"][torch.tensor(ids)]
    mask = torch.full((seq, seq), float("-inf"), dtype=torch.float64).triu(1)
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        h = norm(x, w[p + "input_layernorm.weight"])
        q = proj(h, p + "self_attn.q_proj").view(seq, HEADS, hd)
        k = proj(h, p + "self_attn.k_proj").view(seq, KV_HEADS, hd)
        v = proj(h, p + "self_attn.v_proj").view(seq, KV_HEADS, hd)
        if model_type == "qwen3":  # per-head RMSNorm of queries and keys, before the rotary embedding
            q, k = norm(q, w[p + "self_attn.q_norm.weight"]), norm(k, w[p + "self_attn.k_norm.weight"])
        q, k, v = rope(q.transpose(0, 1)), rope(k.transpose(0, 1)), v.transpose(0, 1)
        k, v = k.repeat_interleave(HEADS // KV_HEADS, 0), v.repeat_interleave(HEADS // KV_HEADS, 0)
        attn = ((q @ k.transpose(-1, -2)) / math.sqrt(hd) + mask).softmax(-1) @ v
        x = x + proj(attn.transpose(0, 1).reshape(seq, HEADS * hd), p + "self_attn.o_proj")
        h = norm(x, w[p + "post_attention_layernorm.weight"])
        x = x + (F.silu(h @ w[p + "mlp.gate_proj.weight"].T) * (h @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
    x = norm(x, w["model.norm.weight"])
    head = w["model.embed_tokens.weight"] if tied else w["lm_head.weight"]
    return x @ head.T
