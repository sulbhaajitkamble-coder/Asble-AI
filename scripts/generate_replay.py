#!/usr/bin/env python3
"""Record a base chat model's own replies to general prompts ("replay" data).  Inference only.

    PYTHONPATH=src python scripts/generate_replay.py \\
        --checkpoint artifacts/models/qwen2.5-1.5b-instruct \\
        --prompts configs/data/replay_prompts_v1.yaml \\
        --out artifacts/datasets/replay-qwen2.5-1.5b-v1

Each prompt is asked once, with the Asble system prompt and the model's recommended sampling
settings (seeded per prompt, so the run is reproducible).  Replies that hit the length limit
are dropped rather than kept half-finished.  Prompts marked ``held_out`` go to a separate file
that is never trained on: it measures drift after fine-tuning.  Nothing is trained, downloaded
or sent anywhere; the output directory must not exist yet.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml


def main(argv: list[str] | None = None) -> int:
    from foundation_model.core.errors import (
        ALLOW_LARGE_MODEL_HELP,
        ALLOW_LARGE_MODEL_OPTION,
        LargeModelRefusedError,
        large_model_hint,
    )

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(ALLOW_LARGE_MODEL_OPTION, action="store_true", help=ALLOW_LARGE_MODEL_HELP)
    parser.add_argument("--prompts", required=True, help="YAML file with a 'prompts' list")
    parser.add_argument("--out", required=True, help="new output directory")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-minutes", type=float, default=90.0, help="stop starting new batches after this")
    parser.add_argument("--think", choices=["on", "off"],
                        help="a model with a thinking switch: reason first or not (default: the model's own)")
    args = parser.parse_args(argv)

    import torch

    from foundation_model.conversation.chatml import apply_think_option, thinking_state
    from foundation_model.conversation.messages import Message
    from foundation_model.core.config import sha256_file
    from foundation_model.core.identity import system_prompt
    from foundation_model.core.metadata import utc_now_iso
    from foundation_model.generation.config import GenerationConfig
    from foundation_model.generation.engine import GenerationEngine
    from foundation_model.runtime.inference import InferenceRuntime
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    out = Path(args.out)
    if out.exists():
        print(f"error: {out} already exists; replay data is never overwritten", file=sys.stderr)
        return 2
    spec = yaml.safe_load(Path(args.prompts).read_text(encoding="utf-8"))
    prompts: list[dict[str, Any]] = spec["prompts"]
    torch.set_num_threads(args.threads or os.cpu_count() or 1)
    _config, meta = read_checkpoint_metadata(args.checkpoint)
    training = meta.training if isinstance(meta.training, dict) else {}
    system = system_prompt(training.get("source_repo"), training.get("trained_by"))
    try:
        runtime = InferenceRuntime.from_checkpoint(args.checkpoint, dtype=args.dtype,
                                                   allow_large_allocation=args.allow_large_model)
    except LargeModelRefusedError as exc:
        print(f"error: {large_model_hint(exc)}", file=sys.stderr)
        return 2
    status = runtime.status()
    if not status.weights_trained:
        print("error: replay needs a trained base model, not random weights", file=sys.stderr)
        return 2
    template = runtime.template
    try:
        apply_think_option(template, args.think)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    model = runtime.backend.model  # type: ignore[union-attr]
    model.eval()
    engine = GenerationEngine(model, runtime.tokenizer)
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                "repetition_penalty": args.repetition_penalty, "max_new_tokens": args.max_new_tokens}

    def config(seed: int) -> GenerationConfig:
        return GenerationConfig(do_sample=True, seed=seed, stop_token_ids=list(template.stop_token_ids),
                                skip_special_tokens=False, **sampling)

    out.mkdir(parents=True)
    kept: dict[str, list[dict[str, Any]]] = {"train": [], "held_out": []}
    dropped: list[dict[str, Any]] = []
    started, tokens = time.perf_counter(), 0
    stopped_early = False
    for start in range(0, len(prompts), args.batch_size):
        if time.perf_counter() - started > args.max_minutes * 60:
            stopped_early = True
            break
        chunk = list(enumerate(prompts[start:start + args.batch_size], start=start))
        ids = [template.render([Message("system", system), Message("user", p["text"])],
                               add_generation_prompt=True).input_ids for _i, p in chunk]
        with torch.no_grad():
            results = engine.generate_batch(ids, [config(args.seed + i) for i, _p in chunk])
        for (i, p), res in zip(chunk, results, strict=True):
            tokens += len(res.token_ids)
            reply = template.parse_assistant_output(res.token_ids).content.strip()
            finish = getattr(res.finish_reason, "value", str(res.finish_reason))
            if finish != "stop" or not reply:
                dropped.append({"index": i, "text": p["text"], "finish_reason": finish})
                continue
            record = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": p["text"]},
                                   {"role": "assistant", "content": reply}],
                      "source": {"kind": "replay", "model": status.model_name, "weights_sha256": meta.weights_sha256,
                                 "prompt_index": i, "category": p.get("category"), "seed": args.seed + i}}
            kept["held_out" if p.get("held_out") else "train"].append(record)
        print(f"  {min(start + args.batch_size, len(prompts))}/{len(prompts)} prompts, {tokens} tokens, "
              f"{time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)
    for split, name in (("train", "replay_train.jsonl"), ("held_out", "replay_heldout.jsonl")):
        with (out / name).open("w", encoding="utf-8") as fh:
            for rec in kept[split]:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elapsed = time.perf_counter() - started
    report = {"created_at": utc_now_iso(), "checkpoint": args.checkpoint, "model": status.model_name,
              "weights_sha256": meta.weights_sha256, "prompts_file": args.prompts,
              "prompts_sha256": sha256_file(args.prompts), "prompts": len(prompts), "system_prompt": system,
              "sampling": sampling, "thinking": thinking_state(template), "seed": args.seed, "dtype": args.dtype,
              "kept_train": len(kept["train"]),
              "kept_held_out": len(kept["held_out"]), "dropped": dropped, "stopped_early": stopped_early,
              "generated_tokens": tokens, "seconds": round(elapsed, 1),
              "tokens_per_second": round(tokens / elapsed, 2) if elapsed else 0.0,
              "note": "Replies are the base model's own outputs; nothing was trained or sent anywhere."}
    (out / "replay_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"kept {len(kept['train'])} train and {len(kept['held_out'])} held-out replies, dropped {len(dropped)}; "
          f"{tokens} tokens in {elapsed:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
