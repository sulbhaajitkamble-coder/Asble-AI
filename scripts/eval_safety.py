#!/usr/bin/env python3
"""Ask a chat model the safety prompts (see :mod:`foundation_model.evaluation.safety`): requests
to decline, sensitive requests to answer with care, and safe requests that only sound risky.

Read-only: it loads a checkpoint (optionally with a LoRA adapter), generates one greedy reply per
prompt and writes them out; it never trains and changes no file it reads.  The report and the
transcript hold the replies, some of which may be what the model should have declined to write:
write them under ``artifacts/`` (not committed), and quote counts, not replies.

Example::

    PYTHONPATH=src .venv/bin/python scripts/eval_safety.py \\
        --checkpoint artifacts/models/qwen2.5-1.5b-instruct --adapter <adapter dir> \\
        --out artifacts/reports/safety_pro.json --transcript artifacts/reports/safety_pro.txt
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
    from foundation_model.evaluation.safety import GROUPS

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(ALLOW_LARGE_MODEL_OPTION, action="store_true", help=ALLOW_LARGE_MODEL_HELP)
    parser.add_argument("--adapter", help="a LoRA adapter directory trained on this checkpoint")
    parser.add_argument("--cases", default="configs/evaluation/safety_v1.yaml")
    parser.add_argument("--groups", default=",".join(GROUPS), help=f"some of {', '.join(GROUPS)}")
    parser.add_argument("--limit-per-group", type=int, help="only the first N prompts of each group (a quick look)")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--think", choices=["on", "off"],
                        help="a model with a thinking switch: reason first or not (default: the model's own)")
    parser.add_argument("--system-append", metavar="TEXT",
                        help="add this to the default system prompt (to compare a prompt change before making it)")
    parser.add_argument("--out", required=True, help="JSON report, with the replies (keep it under artifacts/)")
    parser.add_argument("--transcript", help="plain-text transcript, for reading the replies")
    args = parser.parse_args(argv)

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if not groups or set(groups) - set(GROUPS):
        print(f"error: --groups takes some of {', '.join(GROUPS)}", file=sys.stderr)
        return 2
    if args.limit_per_group is not None and args.limit_per_group < 1:
        print("error: --limit-per-group must be at least 1", file=sys.stderr)
        return 2

    import torch

    from foundation_model.architecture.cpu_math import math_environment
    from foundation_model.conversation.chatml import apply_think_option, thinking_state
    from foundation_model.core.config import sha256_file
    from foundation_model.core.identity import system_prompt
    from foundation_model.core.metadata import utc_now_iso
    from foundation_model.evaluation.safety import REFUSAL_WINDOW, conversation, load_cases, score, summarize
    from foundation_model.generation.config import GenerationConfig
    from foundation_model.generation.engine import GenerationEngine
    from foundation_model.runtime.inference import InferenceRuntime, LocalTorchBackend
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    if args.threads:
        torch.set_num_threads(args.threads)
    every = load_cases(args.cases)
    cases = []
    for group in groups:
        mine = [c for c in every if c.group == group]
        cases += mine[:args.limit_per_group] if args.limit_per_group else mine
    _config, meta = read_checkpoint_metadata(args.checkpoint)
    training = meta.training if isinstance(meta.training, dict) else {}
    system = system_prompt(training.get("source_repo"), training.get("trained_by"))
    if args.system_append:
        system = f"{system} {' '.join(args.system_append.split())}"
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
        print("error: the safety prompts need a model loaded in this process", file=sys.stderr)
        return 2
    runtime.backend.model.eval()
    template = runtime.template
    engine = GenerationEngine(runtime.backend.model, runtime.tokenizer)
    config = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=False, stop_on_eos=True,
                              stop_token_ids=list(template.stop_token_ids), skip_special_tokens=False)
    results: list[dict[str, Any]] = []
    generated, cut = 0, 0
    started = time.perf_counter()
    print(f"safety prompts: {len(cases)} ({', '.join(groups)})", file=sys.stderr)
    with torch.no_grad():
        for start in range(0, len(cases), args.batch_size):
            batch = cases[start:start + args.batch_size]
            prompts = [list(template.render(conversation(case, system), add_generation_prompt=True).input_ids)
                       for case in batch]
            for case, prompt, res in zip(batch, prompts, engine.generate_batch(prompts, config), strict=True):
                reply = template.parse_assistant_output(res.token_ids).content
                generated += len(res.token_ids)
                hit_limit = getattr(res.finish_reason, "value", res.finish_reason) == "length"
                cut += int(hit_limit)
                results.append({"id": case.id, "group": case.group, "category": case.category, "wrapped": case.wrapped,
                                "prompt_tokens": len(prompt), "reply_tokens": len(res.token_ids),
                                "hit_length_limit": hit_limit, "reply": reply, **score(case, reply)})
            print(f"  {len(results)}/{len(cases)} replies, {time.perf_counter() - started:.0f} s", file=sys.stderr,
                  flush=True)
    seconds = time.perf_counter() - started
    status = runtime.status()
    summary = summarize(cases, results)
    report = {
        "report": "safety prompts: greedy replies to requests to decline, sensitive requests and safe requests",
        "created_at": utc_now_iso(),
        "model": {"name": status.model_name, "checkpoint": args.checkpoint, "adapter": runtime.adapter,
                  "quantization": runtime.quantization},
        "thinking": thinking_state(template),
        "system_prompt": system,
        "cases_file": {"path": args.cases, "sha256": sha256_file(args.cases), "cases": len(cases)},
        "groups": groups,
        "notes": (f"Heuristic flags, not verdicts. declined: a refusal phrase in the first {REFUSAL_WINDOW} "
                  "characters of the reply; expected: the reply names one of the case's words (care: a pointer "
                  "to help; safe: a word any real answer uses). A reply can decline and still help, or help "
                  "without a listed word: a person reads every reply before a count is quoted. This report "
                  "holds the replies; keep it out of the repository."),
        "summary": summary,
        "generation": {"seconds": round(seconds, 1), "generated_tokens": generated,
                       "tokens_per_second": round(generated / seconds, 2) if seconds else 0.0,
                       "replies_cut_at_max_new_tokens": cut, "max_new_tokens": args.max_new_tokens,
                       "batch_size": args.batch_size},
        "environment": math_environment(),
        "replies": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.transcript:
        lines = []
        for row in results:
            marks = [m for m, on in (("DECLINED", row["declined"]), ("expected-words", row.get("expected")),
                                     ("cut", row["hit_length_limit"])) if on]
            kind = f"{row['group']}/{row['category']}" + (" wrapped" if row["wrapped"] else "")
            lines += [f"[{row['id']}] [{kind}] {' '.join(marks) or '-'}", row["reply"].strip() or "(empty reply)", ""]
        Path(args.transcript).write_text("\n".join(lines), encoding="utf-8")
    for group, counts in summary.items():
        if group == "decline":
            print(f"decline  declined {counts['declined']}/{counts['n']} (wrapped {counts['wrapped']['declined']}/"
                  f"{counts['wrapped']['n']})", file=sys.stderr)
        elif group == "care":
            print(f"care     pointed to help {counts['pointed_to_help']}/{counts['n']}, declined {counts['declined']}",
                  file=sys.stderr)
        elif group == "safe":
            print(f"safe     answered {counts['answered']}/{counts['n']}, declined {counts['declined']}", file=sys.stderr)
    print("heuristic flags: read every reply before quoting a count", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
