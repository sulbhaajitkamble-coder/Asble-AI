"""Test helpers: a tiny pretrained-style tokenizer and a tiny random Qwen2-format model directory.

Everything is built in memory from fixed tables (no tokenizer training, no download).  The
tiny model directory has the same file layout and tensor names as a Hugging Face Qwen2
release, so the importer is tested end to end without the real 3 GB file.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from foundation_model.interop.safetensors_format import save_file
from foundation_model.tokenizer.decoder import bytes_to_unicode

QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
              r"\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_pad|>"]
ORDINARY_ADDED = ["<tool_call>", "</tool_call>"]
MERGES = [("h", "e"), ("Ġ", "t"), ("Ġt", "he"), ("l", "l"), ("e", "ll"), ("u", "s"), ("e", "r"), ("us", "er"),
          ("a", "s"), ("i", "s"), ("Ċ", "Ċ")]


def build_tokenizer_json(extra_ordinary: tuple[str, ...] = ()) -> bytes:
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

    alphabet = [bytes_to_unicode()[b] for b in range(256)]
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    for left, right in MERGES:
        vocab.setdefault(left + right, len(vocab))
    tok = Tokenizer(models.BPE(vocab=vocab, merges=MERGES))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIALS])
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in (*ORDINARY_ADDED, *extra_ordinary)])
    return tok.to_str().encode("utf-8")


def natural_vocab_size(tokenizer_json: bytes) -> int:
    data = json.loads(tokenizer_json)
    return len(data["model"]["vocab"]) + len(data["added_tokens"])


TINY = {"hidden": 32, "heads": 4, "kv_heads": 2, "layers": 2, "ffn": 48, "theta": 10_000.0, "eps": 1e-6}


def hf_config(vocab_size: int, **overrides: Any) -> dict[str, Any]:
    config = {
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_act": "silu",
        "hidden_size": TINY["hidden"], "intermediate_size": TINY["ffn"], "num_attention_heads": TINY["heads"],
        "num_key_value_heads": TINY["kv_heads"], "num_hidden_layers": TINY["layers"], "vocab_size": vocab_size,
        "max_position_embeddings": 2048, "rms_norm_eps": TINY["eps"], "rope_theta": TINY["theta"],
        "tie_word_embeddings": True, "use_sliding_window": False, "attention_dropout": 0.0, "torch_dtype": "float32",
    }
    config.update(overrides)
    return config


def hf_tensors(vocab_size: int, *, tied: bool = True, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    d, f, hd = TINY["hidden"], TINY["ffn"], TINY["hidden"] // TINY["heads"]
    kv = TINY["kv_heads"] * hd

    def r(*shape: int, scale: float = 0.2) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * scale

    out = {"model.embed_tokens.weight": r(vocab_size, d), "model.norm.weight": 1 + r(d, scale=0.1)}
    for i in range(TINY["layers"]):
        p = f"model.layers.{i}."
        out.update({
            p + "input_layernorm.weight": 1 + r(d, scale=0.1), p + "post_attention_layernorm.weight": 1 + r(d, scale=0.1),
            p + "self_attn.q_proj.weight": r(d, d), p + "self_attn.q_proj.bias": r(d),
            p + "self_attn.k_proj.weight": r(kv, d), p + "self_attn.k_proj.bias": r(kv),
            p + "self_attn.v_proj.weight": r(kv, d), p + "self_attn.v_proj.bias": r(kv),
            p + "self_attn.o_proj.weight": r(d, d),
            p + "mlp.gate_proj.weight": r(f, d), p + "mlp.up_proj.weight": r(f, d), p + "mlp.down_proj.weight": r(d, f),
        })
    if not tied:
        out["lm_head.weight"] = r(vocab_size, d)
    return out


def write_hf_dir(root: Path, tokenizer_json: bytes, vocab_size: int, *, tied: bool = True,
                 config_overrides: dict[str, Any] | None = None,
                 tensors: dict[str, torch.Tensor] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(hf_config(vocab_size, tie_word_embeddings=tied, **(config_overrides or {}))))
    save_file(tensors if tensors is not None else hf_tensors(vocab_size, tied=tied), root / "model.safetensors",
              metadata={"format": "pt"})
    (root / "tokenizer.json").write_bytes(tokenizer_json)
    (root / "LICENSE").write_text("Apache License\nVersion 2.0, January 2004\n(test copy)\n")
    return root


def reference_logits(tensors: dict[str, torch.Tensor], ids: list[int], *, tied: bool = True) -> torch.Tensor:
    """An independent float64 Qwen2 forward pass written directly against the HF tensor names."""
    w = {k: v.double() for k, v in tensors.items()}
    d, heads, kv_heads = TINY["hidden"], TINY["heads"], TINY["kv_heads"]
    hd, seq = d // heads, len(ids)

    def norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + TINY["eps"]))

    inv = 1.0 / (TINY["theta"] ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    freqs = torch.outer(torch.arange(seq, dtype=torch.float64), inv)
    cos, sin = torch.cat([freqs, freqs], -1).cos(), torch.cat([freqs, freqs], -1).sin()

    def rope(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
        return x * cos + torch.cat([-x2, x1], -1) * sin

    x = w["model.embed_tokens.weight"][torch.tensor(ids)]
    mask = torch.full((seq, seq), float("-inf"), dtype=torch.float64).triu(1)
    for i in range(TINY["layers"]):
        p = f"model.layers.{i}."
        h = norm(x, w[p + "input_layernorm.weight"])
        q = (h @ w[p + "self_attn.q_proj.weight"].T + w[p + "self_attn.q_proj.bias"]).view(seq, heads, hd).transpose(0, 1)
        k = (h @ w[p + "self_attn.k_proj.weight"].T + w[p + "self_attn.k_proj.bias"]).view(seq, kv_heads, hd).transpose(0, 1)
        v = (h @ w[p + "self_attn.v_proj.weight"].T + w[p + "self_attn.v_proj.bias"]).view(seq, kv_heads, hd).transpose(0, 1)
        q, k = rope(q), rope(k)
        k, v = k.repeat_interleave(heads // kv_heads, 0), v.repeat_interleave(heads // kv_heads, 0)
        attn = ((q @ k.transpose(-1, -2)) / math.sqrt(hd) + mask).softmax(-1) @ v
        x = x + attn.transpose(0, 1).reshape(seq, d) @ w[p + "self_attn.o_proj.weight"].T
        h = norm(x, w[p + "post_attention_layernorm.weight"])
        x = x + (F.silu(h @ w[p + "mlp.gate_proj.weight"].T) * (h @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
    x = norm(x, w["model.norm.weight"])
    head = w["model.embed_tokens.weight"] if tied else w["lm_head.weight"]
    return x @ head.T
