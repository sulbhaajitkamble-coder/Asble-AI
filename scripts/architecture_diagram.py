#!/usr/bin/env python3
"""Draw the decoder architecture of a model profile as a Mermaid diagram (or plain text).

The diagram is generated from the configuration, so it always matches the code's settings.
It describes structure only; it says nothing about how well a model performs.

    python scripts/architecture_diagram.py --model debug
    python scripts/architecture_diagram.py --model research_moe --format text
    python scripts/architecture_diagram.py --model debug --out docs/diagrams/debug.md
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

if TYPE_CHECKING:
    from foundation_model.core.config import ModelConfig


def _parts(config: ModelConfig) -> dict[str, str]:
    att = config.attention
    norm = {"rmsnorm": "RMSNorm", "layernorm": "LayerNorm"}.get(config.norm.type, config.norm.type)
    kinds = Counter(config.layer_attention_types())
    pattern = ", ".join(f"{n}x {k}" for k, n in sorted(kinds.items()))
    window = f", window {att.sliding_window}" if kinds.get("local") else ""
    moe_layers = sum(config.moe_layer_flags())
    dense_layers = config.num_layers - moe_layers
    ffn = f"{config.ffn.type.upper()} FFN, inner {config.intermediate_size}"
    if moe_layers:
        moe = config.moe
        shared = f" + {moe.num_shared_experts} shared" if moe.num_shared_experts else ""
        route = f"router top-{moe.top_k} of {moe.num_experts} experts{shared}, inner {config.expert_intermediate_size}"
        ffn = (f"{dense_layers} dense layer(s): {ffn}; {moe_layers} MoE layer(s): {route}" if dense_layers
               else f"all {moe_layers} layers MoE: {route}")
    head = "tied to embedding" if config.output.tie_word_embeddings else "separate weight"
    softcap = f", softcap {config.output.final_logit_softcap}" if config.output.final_logit_softcap else ""
    return {
        "embed": f"Token embedding {config.vocab_size:,} x {config.hidden_size}",
        "norm": norm,
        "attn": (f"{config.attention_variant.upper()} attention: {config.num_heads} query / {config.num_kv_heads} kv heads, "
                 f"head_dim {config.head_dim}{', QK-norm' if att.qk_norm else ''}; {pattern}{window}"),
        "rope": f"RoPE theta {config.rope.theta:g} on {config.rotary_dim} of {config.head_dim} dims",
        "ffn": ffn,
        "head": f"LM head -> {config.vocab_size:,} logits ({head}{softcap})",
        "placement": config.norm.placement,
    }


def _sublayer_out(node: str, add: str, p: dict[str, str], sandwich: bool) -> list[str]:
    if not sandwich:
        return [f'        {node} --> {add}(("+"))']
    return [f'        {node} --> {node}_post["{p["norm"]} (post)"]', f'        {node}_post --> {add}(("+"))']


def mermaid(config: ModelConfig) -> str:
    p = _parts(config)
    sandwich = p["placement"] == "sandwich"
    lines = [
        "```mermaid",
        "flowchart TD",
        f'    ids["Token IDs (batch, seq <= {config.max_seq_len:,})"] --> emb["{p["embed"]}"]',
        '    emb --> block_in(("x"))',
        f'    subgraph block["Decoder block x {config.num_layers} ({p["placement"]}-norm)"]',
        f'        block_in --> n1["{p["norm"]}"]',
        f'        n1 --> attn["{p["attn"]}"]',
        f'        rope["{p["rope"]}"] -.-> attn',
        *(_sublayer_out("attn", "add1", p, sandwich)),
        "        block_in --> add1",
        f'        add1 --> n2["{p["norm"]}"]',
        f'        n2 --> ffn["{p["ffn"]}"]',
        *(_sublayer_out("ffn", "add2", p, sandwich)),
        "        add1 --> add2",
        "    end",
        f'    add2 --> fnorm["Final {p["norm"]}"]',
        f'    fnorm --> head["{p["head"]}"]',
        '    kv[("KV cache (dynamic or static):<br/>keeps full history; local windows<br/>are enforced by the attention mask")] -.-> attn',
        "```",
    ]
    return "\n".join(lines)


def text(config: ModelConfig) -> str:
    p = _parts(config)
    return "\n".join([
        f"{config.name}: decoder-only Transformer ({config.num_layers} blocks, {p['placement']}-norm)",
        f"  input ids (<= {config.max_seq_len:,} tokens)",
        f"  -> {p['embed']}",
        (f"  -> {config.num_layers} x [ x + {p['norm']}(Attn({p['norm']}(x))) ; x + {p['norm']}(FFN({p['norm']}(x))) ]"
         if p["placement"] == "sandwich" else
         f"  -> {config.num_layers} x [ x + Attn({p['norm']}(x)) ; x + FFN({p['norm']}(x)) ]"),
        f"       Attn: {p['attn']}",
        f"             {p['rope']}",
        f"       FFN:  {p['ffn']}",
        f"  -> final {p['norm']}",
        f"  -> {p['head']}",
    ])


def main(argv: list[str] | None = None) -> int:
    from foundation_model.core.config import load_model_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="debug")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--format", choices=["mermaid", "text"], default="mermaid")
    parser.add_argument("--out", help="write to this file instead of stdout")
    args = parser.parse_args(argv)
    config = load_model_config(args.model, args.override)
    rendered = mermaid(config) if args.format == "mermaid" else text(config)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# Architecture: `{config.name}`\n\n{rendered}\n", encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
