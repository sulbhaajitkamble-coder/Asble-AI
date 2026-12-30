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

Each finished batch is appended to ``progress.jsonl`` in the output directory.  If the run is cut
off (a restart of the machine, say), ``--resume`` with the same arguments continues after the
last complete batch: the settings recorded in the file's first line must match, and every
prompt keeps its own seed, so the result is the same as one uninterrupted run.  A run that
stopped at ``--max-minutes`` writes its files and its report (``stopped_early``), and
``--resume`` continues it too; the files are then written again, with the earlier replies
unchanged.  On a CPU without native bf16 math, long products are computed in float32 blocks
(``foundation_model.architecture.cpu_math``); each batch records which math it used.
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

PROGRESS = "progress.jsonl"


def _stopped_early(report: Path) -> bool:
    """Whether the finished run in ``report`` stopped at its time limit, so it can be resumed."""
    try:
        return json.loads(report.read_text(encoding="utf-8")).get("stopped_early") is True
    except (OSError, ValueError, AttributeError):
        return False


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
    parser.add_argument("--resume", action="store_true",
                        help=f"continue an interrupted run in --out from its {PROGRESS} (same arguments)")
    args = parser.parse_args(argv)

    import torch

    from foundation_model.architecture.cpu_math import native_bf16_math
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
    if out.exists() and not args.resume:
        print(f"error: {out} already exists; replay data is never overwritten", file=sys.stderr)
        return 2
    if out.exists() and (out / "replay_report.json").exists() and not _stopped_early(out / "replay_report.json"):
        print(f"error: {out} holds a finished run; there is nothing to resume", file=sys.stderr)
        return 2
    if out.exists() and not (out / PROGRESS).exists() and any(out.iterdir()):
        print(f"error: {out} has files but no {PROGRESS}; it was not made by this script", file=sys.stderr)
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

    settings = {"checkpoint": args.checkpoint, "weights_sha256": meta.weights_sha256,
                "prompts_sha256": sha256_file(args.prompts), "system_prompt": system, "sampling": sampling,
                "thinking": thinking_state(template), "seed": args.seed, "dtype": args.dtype,
                "batch_size": args.batch_size}
    kept: dict[str, list[dict[str, Any]]] = {"train": [], "held_out": []}
    dropped: list[dict[str, Any]] = []
    done: set[int] = set()
    maths: set[str] = set()  # how bf16 products were computed, over every batch of the run
    math = "native" if native_bf16_math() else "fp32"
    tokens, earlier_seconds = 0, 0.0
    progress = out / PROGRESS
    if progress.exists():
        lines = progress.read_text(encoding="utf-8").splitlines()
        try:
            recorded = json.loads(lines[0])
        except (IndexError, ValueError):
            recorded = None
        if recorded != {"settings": settings}:
            print(f"error: {progress} was written with other settings; resume with the same arguments",
                  file=sys.stderr)
            return 2
        for line in lines[1:]:
            try:
                saved = json.loads(line)
            except ValueError:  # the last line of a run that was cut off mid-write
                break
            done.add(int(saved["start"]))
            for item in saved["kept"]:
                kept[item["split"]].append(item["record"])
            dropped.extend(saved["dropped"])
            maths.add(str(saved.get("math", "not recorded")))
            tokens += int(saved["tokens"])
            earlier_seconds += float(saved["seconds"])
        print(f"  resuming after {len(done)} finished batches", file=sys.stderr, flush=True)
    else:
        out.mkdir(parents=True, exist_ok=True)
        progress.write_text(json.dumps({"settings": settings}, ensure_ascii=False) + "\n", encoding="utf-8")
    started = time.perf_counter()
    stopped_early = False
    for start in range(0, len(prompts), args.batch_size):
        if start in done:
            continue
        if time.perf_counter() - started > args.max_minutes * 60:
            stopped_early = True
            break
        chunk = list(enumerate(prompts[start:start + args.batch_size], start=start))
        ids = [template.render([Message("system", system), Message("user", p["text"])],
                               add_generation_prompt=True).input_ids for _i, p in chunk]
        batch_started = time.perf_counter()
        with torch.no_grad():
            results = engine.generate_batch(ids, [config(args.seed + i) for i, _p in chunk])
        batch: dict[str, Any] = {"start": start, "kept": [], "dropped": [], "tokens": 0, "math": math}
        maths.add(math)
        for (i, p), res in zip(chunk, results, strict=True):
            tokens += len(res.token_ids)
            batch["tokens"] += len(res.token_ids)
            reply = template.parse_assistant_output(res.token_ids).content.strip()
            finish = getattr(res.finish_reason, "value", str(res.finish_reason))
            if finish != "stop" or not reply:
                dropped.append({"index": i, "text": p["text"], "finish_reason": finish})
                batch["dropped"].append(dropped[-1])
                continue
            record = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": p["text"]},
                                   {"role": "assistant", "content": reply}],
                      "source": {"kind": "replay", "model": status.model_name, "weights_sha256": meta.weights_sha256,
                                 "prompt_index": i, "category": p.get("category"), "seed": args.seed + i}}
            split = "held_out" if p.get("held_out") else "train"
            kept[split].append(record)
            batch["kept"].append({"split": split, "record": record})
        batch["seconds"] = round(time.perf_counter() - batch_started, 3)
        with progress.open("a", encoding="utf-8") as fh:  # one line per batch, on disk before the next starts
            fh.write(json.dumps(batch, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        print(f"  {min(start + args.batch_size, len(prompts))}/{len(prompts)} prompts, {tokens} tokens, "
              f"{earlier_seconds + time.perf_counter() - started:.0f} s", file=sys.stderr, flush=True)
    for split in kept:  # prompt order, however the batches were split between runs
        kept[split].sort(key=lambda rec: rec["source"]["prompt_index"])
    dropped.sort(key=lambda item: item["index"])
    for split, name in (("train", "replay_train.jsonl"), ("held_out", "replay_heldout.jsonl")):
        with (out / name).open("w", encoding="utf-8") as fh:
            for rec in kept[split]:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elapsed = earlier_seconds + time.perf_counter() - started
    report = {"created_at": utc_now_iso(), "checkpoint": args.checkpoint, "model": status.model_name,
              "weights_sha256": meta.weights_sha256, "prompts_file": args.prompts,
              "prompts_sha256": sha256_file(args.prompts), "prompts": len(prompts), "system_prompt": system,
              "sampling": sampling, "thinking": thinking_state(template), "seed": args.seed, "dtype": args.dtype,
              "kept_train": len(kept["train"]),
              "kept_held_out": len(kept["held_out"]), "dropped": dropped, "stopped_early": stopped_early,
              "bf16_math": sorted(maths),
              "generated_tokens": tokens, "seconds": round(elapsed, 1), "resumed_batches": len(done),
              "tokens_per_second": round(tokens / elapsed, 2) if elapsed else 0.0,
              "note": "Replies are the base model's own outputs; nothing was trained or sent anywhere."}
    (out / "replay_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"kept {len(kept['train'])} train and {len(kept['held_out'])} held-out replies, dropped {len(dropped)}; "
          f"{tokens} tokens in {elapsed:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
