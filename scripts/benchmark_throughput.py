#!/usr/bin/env python3
"""Measure forward+backward throughput of one model shape on this machine.

This is a **throughput benchmark, not training**: the model has random weights, no optimizer
is created, no parameter is ever updated and nothing is saved.  It exists so that training
time estimates can be based on measured speed instead of guesses.

Shapes are either a model profile from ``configs/model/`` (``--profile debug``) or one of the
built-in *shape-alike* configurations below (``--shape smollm2-360m``).  A shape-alike has the
layer count, widths and vocabulary size of a published open-weight model, so its speed and
memory match what fine-tuning that model would cost; it contains none of that model's weights.

``--mode full`` computes gradients for every parameter (full fine-tuning or pre-training).
``--mode frozen`` freezes the weights so that backward only propagates activation gradients,
which approximates LoRA-style training.

Examples::

    python scripts/benchmark_throughput.py --profile debug --seq-len 256 --batch 8
    python scripts/benchmark_throughput.py --shape smollm2-360m --precision bf16 --mode frozen
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

#: Published layer shapes (from each model's config.json); no weights are involved.
SHAPES: dict[str, dict] = {
    "smollm2-135m": dict(vocab_size=49152, hidden_size=576, num_layers=30, max_seq_len=8192,
                         attention=dict(num_heads=9, num_kv_heads=3, head_dim=64),
                         ffn=dict(type="swiglu", intermediate_size=1536),
                         rope=dict(theta=100000.0), norm=dict(eps=1e-5), output=dict(tie_word_embeddings=True)),
    "smollm2-360m": dict(vocab_size=49152, hidden_size=960, num_layers=32, max_seq_len=8192,
                         attention=dict(num_heads=15, num_kv_heads=5, head_dim=64),
                         ffn=dict(type="swiglu", intermediate_size=2560),
                         rope=dict(theta=100000.0), norm=dict(eps=1e-5), output=dict(tie_word_embeddings=True)),
    "qwen2.5-0.5b": dict(vocab_size=151936, hidden_size=896, num_layers=24, max_seq_len=32768,
                         attention=dict(num_heads=14, num_kv_heads=2, head_dim=64, bias=True),
                         ffn=dict(type="swiglu", intermediate_size=4864),
                         rope=dict(theta=1000000.0), norm=dict(eps=1e-6), output=dict(tie_word_embeddings=True)),
}


def build_config(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from foundation_model.core.config import ModelConfig, from_dict, load_model_config

    if args.profile:
        overrides = [f"gradient_checkpointing={'true' if args.grad_ckpt else 'false'}"]
        return load_model_config(args.profile, overrides)
    data = {"name": f"shape-alike:{args.shape}", **SHAPES[args.shape], "gradient_checkpointing": args.grad_ckpt}
    return from_dict(ModelConfig, data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--profile", help="model profile under configs/model/")
    group.add_argument("--shape", choices=sorted(SHAPES), help="shape-alike of a published model")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3, help="timed steps (after one warm-up step)")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--mode", choices=["full", "frozen"], default="full")
    parser.add_argument("--grad-ckpt", action="store_true", help="enable gradient checkpointing")
    parser.add_argument("--threads", type=int, default=0, help="torch threads (0: default)")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.steps > 50 or args.batch < 1 or args.seq_len < 2:
        parser.error("use 1..50 steps, batch >= 1 and seq-len >= 2 (this is a short benchmark)")

    import torch

    from foundation_model.architecture.model.language_model import FoundationLM
    from foundation_model.training.loss import causal_lm_loss

    if args.threads:
        torch.set_num_threads(args.threads)
    config = build_config(args)
    model = FoundationLM(config, seed=0, allow_large_allocation=True)
    model.train()
    if args.mode == "frozen":
        for p in model.parameters():
            p.requires_grad_(False)
    params = sum(p.numel() for p in model.parameters())
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(64, config.vocab_size, (args.batch, args.seq_len + 1), generator=generator)
    inputs, labels = ids[:, :-1], ids[:, 1:]

    def step() -> float:
        dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
        with torch.autocast("cpu", dtype=dtype, enabled=args.precision == "bf16"):
            if args.mode == "frozen":
                embeds = model.get_input_embeddings()(inputs).detach().requires_grad_(True)
                out = model(inputs_embeds=embeds)
            else:
                out = model(inputs)
            loss = causal_lm_loss(out.logits.float(), labels, shift=False).loss
        loss.backward()
        model.zero_grad(set_to_none=True)
        return float(loss.detach())

    step()  # warm-up (allocator, kernels)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        step()
    seconds = (time.perf_counter() - t0) / args.steps
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux reports KiB
    tokens = args.batch * args.seq_len
    result = {
        "shape": config.name,
        "parameters": params,
        "seq_len": args.seq_len,
        "batch": args.batch,
        "precision": args.precision,
        "mode": args.mode,
        "gradient_checkpointing": args.grad_ckpt,
        "threads": torch.get_num_threads(),
        "seconds_per_step": round(seconds, 3),
        "tokens_per_second": round(tokens / seconds, 1),
        "peak_rss_gib": round(peak_rss / 2**30, 2),
        "note": "throughput benchmark on random weights; no optimizer, no parameter updated, nothing saved",
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("FM_TRAINING_HARD_LOCK", "1")  # belt and braces: no training path is used here
    raise SystemExit(main())
