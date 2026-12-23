#!/usr/bin/env python3
"""Exact parameter counts and memory estimates for each model profile.

Everything here is computed analytically from the YAML configurations: no model is built,
nothing is allocated and nothing is trained.  ``tests/architecture/test_model.py`` checks
that these numbers equal the parameter count of the model built on PyTorch's meta device.

    python scripts/count_parameters.py                 # all profiles, markdown table
    python scripts/count_parameters.py --model debug --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def profile_rows(names: list[str]) -> list[dict[str, Any]]:
    from foundation_model.core.config import load_model_config
    from foundation_model.core.estimates import count_parameters, kv_cache_bytes, weights_bytes

    rows = []
    for name in names:
        cfg = load_model_config(name)
        n = count_parameters(cfg)
        rows.append({
            "profile": name,
            "total": n.total,
            "active_per_token": n.active_per_token,
            "non_embedding": n.non_embedding,
            "embedding": n.embedding,
            "attention": n.attention,
            "dense_feedforward": n.dense_feedforward,
            "moe_experts": n.moe_experts,
            "moe_router": n.moe_router,
            "norms": n.norms,
            "lm_head": n.lm_head,
            "layers": cfg.num_layers,
            "hidden": cfg.hidden_size,
            "heads_q_kv": f"{cfg.num_heads}/{cfg.num_kv_heads}",
            "experts": f"{cfg.moe.num_experts} (top-{cfg.moe.top_k})" if cfg.uses_moe else "-",
            "vocab": cfg.vocab_size,
            "max_seq_len": cfg.max_seq_len,
            "weights_bf16_bytes": weights_bytes(cfg, "bfloat16"),
            "kv_cache_bf16_bytes_per_seq_at_max_len": kv_cache_bytes(cfg, 1, cfg.max_seq_len, "bfloat16"),
        })
    return rows


def markdown(rows: list[dict[str, Any]]) -> str:
    from foundation_model.core.estimates import format_bytes, format_count

    header = ("| profile | total params | active / token | non-embedding | layers | hidden | heads q/kv | experts "
              "| vocab | context | bf16 weights | bf16 KV cache / seq at max context |")
    lines = [header, "|" + "---|" * 12]
    for r in rows:
        lines.append(
            f"| {r['profile']} | {r['total']:,} ({format_count(r['total'])}) | {format_count(r['active_per_token'])} "
            f"| {format_count(r['non_embedding'])} | {r['layers']} | {r['hidden']} | {r['heads_q_kv']} | {r['experts']} "
            f"| {r['vocab']:,} | {r['max_seq_len']:,} | {format_bytes(r['weights_bf16_bytes'])} "
            f"| {format_bytes(r['kv_cache_bf16_bytes_per_seq_at_max_len'])} |"
        )
    lines.append("")
    lines.append("Analytic counts (tied tensors counted once). No model was built and nothing was trained.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from foundation_model.core.config import find_config_dir

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", help="profile name (repeatable; default: all profiles)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a markdown table")
    args = parser.parse_args(argv)
    names = args.model or sorted(p.stem for p in (find_config_dir() / "model").glob("*.yaml"))
    rows = profile_rows(names)
    print(json.dumps(rows, indent=2) if args.json else markdown(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
