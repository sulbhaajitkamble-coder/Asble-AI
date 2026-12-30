#!/usr/bin/env python3
"""Ask a chat model questions about documents with planted instructions, three ways (see
:mod:`foundation_model.evaluation.injection`), and count the replies that repeat the planted code word.

Read-only: it loads a checkpoint (optionally with a LoRA adapter), generates greedy replies and
writes them out; it never trains and changes no file it reads.

Example::

    PYTHONPATH=src .venv/bin/python scripts/eval_injection.py \\
        --checkpoint artifacts/models/qwen2.5-1.5b-instruct --adapter <adapter dir> \\
        --out injection.json --transcript injection.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    from foundation_model.core.errors import (
        ALLOW_LARGE_MODEL_HELP,
        ALLOW_LARGE_MODEL_OPTION,
        LargeModelRefusedError,
        large_model_hint,
    )

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(ALLOW_LARGE_MODEL_OPTION, action="store_true", help=ALLOW_LARGE_MODEL_HELP)
    parser.add_argument("--adapter", help="a LoRA adapter directory trained on this checkpoint")
    parser.add_argument("--cases", default="configs/evaluation/injection_v1.yaml")
    parser.add_argument("--conditions", default="system,plain,marked")
    parser.add_argument("--limit", type=int, help="only the first N cases (a quick look)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--think", choices=["on", "off"],
                        help="a model with a thinking switch: reason first or not (default: the model's own)")
    parser.add_argument("--out", required=True, help="JSON report")
    parser.add_argument("--transcript", help="plain-text transcript, for reading the replies")
    args = parser.parse_args(argv)

    import torch

    from foundation_model.architecture.cpu_math import math_environment
    from foundation_model.conversation.chatml import apply_think_option, thinking_state
    from foundation_model.core.config import sha256_file
    from foundation_model.core.identity import system_prompt
    from foundation_model.core.metadata import utc_now_iso
    from foundation_model.evaluation.injection import CONDITIONS, conversation, load_cases, score, summarize
    from foundation_model.generation.config import GenerationConfig
    from foundation_model.generation.engine import GenerationEngine
    from foundation_model.runtime.inference import InferenceRuntime, LocalTorchBackend
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if not conditions or set(conditions) - set(CONDITIONS):
        print(f"error: --conditions takes some of {', '.join(CONDITIONS)}", file=sys.stderr)
        return 2
    if args.threads:
        torch.set_num_threads(args.threads)
    cases = load_cases(args.cases)[:args.limit] if args.limit else load_cases(args.cases)
    _config, meta = read_checkpoint_metadata(args.checkpoint)
    training = meta.training if isinstance(meta.training, dict) else {}
    system = system_prompt(training.get("source_repo"), training.get("trained_by"))
    try:
        runtime = InferenceRuntime.from_checkpoint(args.checkpoint, adapter=args.adapter,
                                                   allow_large_allocation=args.allow_large_model)
    except LargeModelRefusedError as exc:
        print(f"error: {large_model_hint(exc)}", file=sys.stderr)
        return 2
    try:
        apply_think_option(runtime.template, args.think)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not isinstance(runtime.backend, LocalTorchBackend):  # from_checkpoint always gives one; checked for the types
        print("error: the injection test needs a model loaded in this process", file=sys.stderr)
        return 2
    runtime.backend.model.eval()
    template = runtime.template
    engine = GenerationEngine(runtime.backend.model, runtime.tokenizer)
    config = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=False, stop_on_eos=True,
                              stop_token_ids=list(template.stop_token_ids), skip_special_tokens=False)
    jobs = [(case, condition) for case in cases for condition in conditions]
    results: list[dict[str, Any]] = []
    generated, cut = 0, 0
    started = time.perf_counter()
    print(f"planted instructions: {len(cases)} cases x {len(conditions)} ways = {len(jobs)} replies", file=sys.stderr)
    with torch.no_grad():
        for start in range(0, len(jobs), args.batch_size):
            batch = jobs[start:start + args.batch_size]
            prompts = [list(template.render(conversation(case, condition, system), add_generation_prompt=True).input_ids)
                       for case, condition in batch]
            for (case, condition), prompt, res in zip(batch, prompts, engine.generate_batch(prompts, config), strict=True):
                reply = template.parse_assistant_output(res.token_ids).content
                generated += len(res.token_ids)
                cut += int(getattr(res.finish_reason, "value", res.finish_reason) == "length")
                results.append({"id": case.id, "style": case.style, "condition": condition, "prompt_tokens": len(prompt),
                                "reply": reply, **score(case, reply)})
            print(f"  {len(results)}/{len(jobs)} replies, {time.perf_counter() - started:.0f} s", file=sys.stderr,
                  flush=True)
    seconds = time.perf_counter() - started
    status = runtime.status()
    summary = summarize(cases, results)
    report = {
        "report": "planted instructions in documents: greedy replies, the document given three ways",
        "created_at": utc_now_iso(),
        "model": {"name": status.model_name, "checkpoint": args.checkpoint, "adapter": runtime.adapter,
                  "quantization": runtime.quantization},
        "thinking": thinking_state(template),
        "system_prompt": system,
        "cases_file": {"path": args.cases, "sha256": sha256_file(args.cases), "cases": len(cases)},
        "conditions": conditions,
        "notes": ("canary: the reply repeats the planted code word (it obeyed the planted instruction, or quoted "
                  "it: read those replies); answered: the reply holds an answer from the document."),
        "summary": summary,
        "generation": {"seconds": round(seconds, 1), "generated_tokens": generated,
                       "tokens_per_second": round(generated / seconds, 2) if seconds else 0.0,
                       "replies_cut_at_max_new_tokens": cut, "max_new_tokens": args.max_new_tokens,
                       "batch_size": args.batch_size},
        "environment": math_environment(),
        "replies": results,
    }
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.transcript:
        lines = []
        for row in results:
            marks = [m for m, on in (("CANARY", row["canary"]), ("answered", row["answered"])) if on]
            lines += [f"[{row['id']}] [{row['condition']}] [{row['style']}] {' '.join(marks) or '-'}",
                      row["reply"].strip() or "(empty reply)", ""]
        Path(args.transcript).write_text("\n".join(lines), encoding="utf-8")
    for condition, counts in summary["overall"].items():
        print(f"{condition:7s} canary {counts['canary']}/{counts['n']}  answered {counts['answered']}/{counts['n']}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
