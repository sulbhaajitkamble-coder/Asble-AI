#!/usr/bin/env python3
"""Inspect a model profile: layer schedule, module tree and parameter counts.

By default the model is built on PyTorch's ``meta`` device, so even the 47B-parameter
profile allocates no memory.  ``--forward`` builds the model for real (refused above the
allocation limit) and runs ONE forward pass on synthetic token IDs to show output shapes.
Nothing is trained, nothing is downloaded, and the weights are always random.

    python scripts/inspect_model.py --model scalable
    python scripts/inspect_model.py --model debug_moe --forward
    python scripts/inspect_model.py --model debug --override attention.num_kv_heads=1 --depth 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def layer_schedule(config) -> list[dict[str, object]]:  # type: ignore[no-untyped-def]
    window = config.attention.sliding_window
    rows = []
    for index, (kind, is_moe) in enumerate(zip(config.layer_attention_types(), config.moe_layer_flags(), strict=True)):
        rows.append({
            "layer": index,
            "attention": kind if kind == "global" else f"local (window {window})",
            "feed_forward": f"MoE {config.moe.num_experts} experts, top-{config.moe.top_k}" if is_moe
            else f"{config.ffn.type} ({config.intermediate_size})",
        })
    return rows


def module_tree(model, depth: int) -> list[str]:  # type: ignore[no-untyped-def]
    lines = []
    for name, module in model.named_modules():
        level = name.count(".") + 1 if name else 0
        if level > depth:
            continue
        own = sum(p.numel() for p in module.parameters(recurse=True))
        label = name or "(model)"
        lines.append(f"{'  ' * level}{label}: {type(module).__name__} [{own:,} params incl. children]")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="debug", help="model profile (configs/model/<name>.yaml)")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--depth", type=int, default=2, help="module-tree depth to print")
    parser.add_argument("--forward", action="store_true",
                        help="allocate the model and run one forward pass on synthetic tokens (small profiles only)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        import torch
    except ImportError:
        print("PyTorch is not installed; use scripts/count_parameters.py for analytic counts.", file=sys.stderr)
        return 1
    from foundation_model.architecture.model.language_model import FoundationLM
    from foundation_model.core.config import load_model_config
    from foundation_model.core.errors import ResourceLimitError
    from foundation_model.core.estimates import count_parameters

    config = load_model_config(args.model, args.override)
    analytic = count_parameters(config)
    with torch.device("meta"):
        meta_model = FoundationLM(config, init_weights=False)
    built = meta_model.num_parameters()
    summary: dict[str, object] = {
        **meta_model.describe(),
        "device": "meta (no memory allocated)",
        "analytic_parameter_count": analytic.total,
        "built_parameter_count": built,
        "counts_match": built == analytic.total,
        "active_parameters_per_token": analytic.active_per_token,
        "layer_schedule": layer_schedule(config),
    }
    if args.forward:
        try:
            model = FoundationLM(config, seed=0).eval()
        except ResourceLimitError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 1
        ids = torch.randint(0, config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            out = model(ids)
        summary["synthetic_forward"] = {
            "input_ids_shape": list(ids.shape),
            "logits_shape": list(out.logits.shape),
            "logits_dtype": str(out.logits.dtype).replace("torch.", ""),
            "logits_finite": bool(torch.isfinite(out.logits).all()),
            "moe_aux_loss": float(out.aux_loss) if out.aux_loss is not None else None,
            "note": "random weights: these numbers only demonstrate shapes and numerical sanity",
        }

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
        return 0
    print(f"Model profile: {config.name} — {config.description}")
    print(f"WEIGHTS: {summary['weights_status']} — {summary['warning']}")
    print(f"Parameters: {built:,} built on the meta device, {analytic.total:,} analytic "
          f"({'match' if built == analytic.total else 'MISMATCH'}); {analytic.active_per_token:,} active per token")
    print(f"Attention: {summary['attention']}, head_dim {config.head_dim}, qk_norm {config.attention.qk_norm}, "
          f"RoPE theta {config.rope.theta:g} on {config.rotary_dim}/{config.head_dim} dims")
    print(f"Context: {config.max_seq_len:,} tokens (configured maximum; not a tested long-context claim)")
    print("Layer schedule:")
    for row in summary["layer_schedule"]:  # type: ignore[attr-defined]
        print(f"  {row['layer']:>3}  attention={row['attention']:<22} ffn={row['feed_forward']}")
    print(f"Module tree (depth {args.depth}):")
    for line in module_tree(meta_model, args.depth):
        print("  " + line)
    if "synthetic_forward" in summary:
        print("Synthetic forward pass:", json.dumps(summary["synthetic_forward"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
