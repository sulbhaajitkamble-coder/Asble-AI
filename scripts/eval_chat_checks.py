#!/usr/bin/env python3
"""Ask a chat model the questions of a chat-checks file, and score plain-worded arithmetic.

Read-only: it loads a checkpoint (optionally with a LoRA adapter), generates greedy replies and
writes them out; it never trains and changes no file it reads.

* **Chat checks** (``configs/evaluation/chat_checks_v1.yaml``): every question in a fresh
  conversation with the default system prompt.  The replies are written to a JSON report and a
  plain-text transcript, for a person (or the assistant) to read; nothing scores them.
* **Plain arithmetic** (``--plain-test``): questions of the held-out test split for the tasks
  in :data:`foundation_model.data.chat_tasks.PLAIN_PHRASINGS`, reworded as a person types them,
  with no instruction.  The result is read with
  :func:`foundation_model.evaluation.verified_tasks.plain_reply_answer` and checked against the
  task's verifier.

Example::

    PYTHONPATH=src .venv/bin/python scripts/eval_chat_checks.py \\
        --checkpoint artifacts/models/qwen2.5-1.5b-instruct --adapter <adapter dir> \\
        --plain-test artifacts/datasets/synthetic-verifiable-v1-seed1234/test.jsonl \\
        --out report.json --transcript report.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


def _generate(runtime: Any, system: str | None, questions: list[str], *, max_new_tokens: int,
              batch_size: int) -> tuple[list[str], dict[str, Any]]:
    import torch

    from foundation_model.conversation.messages import Message
    from foundation_model.generation.config import GenerationConfig
    from foundation_model.generation.engine import GenerationEngine

    template = runtime.template
    engine = GenerationEngine(runtime.backend.model, runtime.tokenizer)
    config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, stop_on_eos=True,
                              stop_token_ids=list(template.stop_token_ids), skip_special_tokens=False)
    replies: list[str] = []
    tokens, cut = 0, 0
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(questions), batch_size):
            prompts = []
            for question in questions[start:start + batch_size]:
                messages = ([Message("system", system)] if system else []) + [Message("user", question)]
                prompts.append(list(template.render(messages, add_generation_prompt=True).input_ids))
            for res in engine.generate_batch(prompts, config):
                replies.append(template.parse_assistant_output(res.token_ids).content)
                tokens += len(res.token_ids)
                cut += int(getattr(res.finish_reason, "value", res.finish_reason) == "length")
            print(f"  {len(replies)}/{len(questions)} replies, {time.perf_counter() - started:.0f} s",
                  file=sys.stderr, flush=True)
    seconds = time.perf_counter() - started
    return replies, {"seconds": round(seconds, 1), "generated_tokens": tokens,
                     "tokens_per_second": round(tokens / seconds, 2) if seconds else 0.0,
                     "replies_cut_at_max_new_tokens": cut, "max_new_tokens": max_new_tokens,
                     "batch_size": batch_size}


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
    parser.add_argument("--checks", default="configs/evaluation/chat_checks_v1.yaml")
    parser.add_argument("--plain-test", help="test.jsonl of the synthetic tasks: score plain-worded arithmetic")
    parser.add_argument("--plain-per-task", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--plain-max-new-tokens", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--think", choices=["on", "off"],
                        help="a model with a thinking switch: reason first or not (default: the model's own)")
    parser.add_argument("--out", required=True, help="JSON report")
    parser.add_argument("--transcript", help="plain-text transcript of the chat checks")
    args = parser.parse_args(argv)

    import torch
    import yaml

    from foundation_model.architecture.cpu_math import math_environment
    from foundation_model.conversation.chatml import apply_think_option, thinking_state
    from foundation_model.core.config import sha256_file
    from foundation_model.core.device import peak_memory_bytes
    from foundation_model.core.identity import system_prompt
    from foundation_model.core.metadata import utc_now_iso
    from foundation_model.data.chat_tasks import PLAIN_PHRASINGS, plain_question
    from foundation_model.data.synthetic import check_answer
    from foundation_model.evaluation.verified_tasks import load_records, plain_reply_answer
    from foundation_model.runtime.inference import InferenceRuntime, LocalTorchBackend
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    if args.threads:
        torch.set_num_threads(args.threads)
    checks = yaml.safe_load(Path(args.checks).read_text(encoding="utf-8")) or {}
    items: list[dict[str, Any]] = []
    for entry in checks.get("spot_checks") or []:
        items.append({"section": "spot_checks", "question": str(entry["question"]), "train": bool(entry.get("train"))})
    for section in ("identity_heldout", "plain_arithmetic"):
        items += [{"section": section, "question": str(q), "train": False} for q in checks.get(section) or []]
    if not items:
        print(f"error: {args.checks} has no questions", file=sys.stderr)
        return 2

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
        print("error: the chat checks need a model loaded in this process", file=sys.stderr)
        return 2
    runtime.backend.model.eval()
    status = runtime.status()
    report: dict[str, Any] = {
        "report": "chat checks: greedy replies to fixed questions, each in a fresh conversation",
        "created_at": utc_now_iso(),
        "model": {"name": status.model_name, "checkpoint": args.checkpoint, "adapter": runtime.adapter,
                  "quantization": runtime.quantization},
        "system_prompt": system,
        "thinking": thinking_state(runtime.template),
        "checks_file": {"path": args.checks, "sha256": sha256_file(args.checks)},
        "environment": math_environment(),
        "notes": "Nothing here is scored automatically except plain_arithmetic_test; the replies are for reading.",
    }
    print(f"chat checks: {len(items)} questions", file=sys.stderr)
    replies, generation = _generate(runtime, system, [i["question"] for i in items],
                                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    report["checks"] = [{**item, "reply": reply} for item, reply in zip(items, replies, strict=True)]
    report["checks_generation"] = generation

    if args.plain_test:
        per_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in load_records(args.plain_test):
            if rec["task"] in PLAIN_PHRASINGS and len(per_task[rec["task"]]) < args.plain_per_task:
                per_task[rec["task"]].append(rec)
        records = [rec for task in sorted(per_task) for rec in per_task[task]]
        questions = [plain_question(rec["task"], rec["question"], i % len(PLAIN_PHRASINGS[rec["task"]][1]))
                     for i, rec in enumerate(records)]
        print(f"plain arithmetic: {len(records)} test questions", file=sys.stderr)
        plain_replies, plain_generation = _generate(runtime, system, questions,
                                                    max_new_tokens=args.plain_max_new_tokens,
                                                    batch_size=args.batch_size)
        tasks: dict[str, dict[str, Any]] = {}
        samples = []
        for rec, question, reply in zip(records, questions, plain_replies, strict=True):
            answer = plain_reply_answer(reply)
            ok = check_answer(rec["task"], rec["question"], answer)
            t = tasks.setdefault(rec["task"], {"n": 0, "correct": 0})
            t["n"] += 1
            t["correct"] += int(ok)
            samples.append({"task": rec["task"], "test_question": rec["question"], "asked": question,
                            "expected": rec["answer"], "read_as": answer, "correct": ok, "reply": reply})
        for t in tasks.values():
            t["accuracy"] = round(t["correct"] / t["n"], 4)
        total = sum(t["n"] for t in tasks.values())
        correct = sum(t["correct"] for t in tasks.values())
        report["plain_arithmetic_test"] = {
            "test_file": {"path": args.plain_test, "sha256": sha256_file(args.plain_test)},
            "per_task": args.plain_per_task, "scoring": "plain_reply_answer, then the task's verifier",
            "overall": {"n": total, "correct": correct, "accuracy": round(correct / total, 4) if total else 0.0},
            "tasks": tasks, "generation": plain_generation, "samples": samples}

    # The environment was described before the first reply, when the weights were only mapped from
    # their file; the peak that the results took is the one after the last reply.
    report["environment"]["peak_memory_bytes"] = peak_memory_bytes()
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.transcript:
        lines = [f"Model: {status.model_name}", f"System prompt: {system}", ""]
        for entry in report["checks"]:
            mark = " [train]" if entry["train"] else ""
            lines += [f"[{entry['section']}]{mark} Q: {entry['question']}", f"A: {entry['reply']}", ""]
        Path(args.transcript).write_text("\n".join(lines), encoding="utf-8")
    peak = report["environment"].get("peak_memory_bytes")
    print(f"model: {status.model_name}; {len(items)} chat checks answered"
          + (f"; peak memory {peak / 2**30:.1f} GiB" if isinstance(peak, int) and peak > 0 else ""))
    if "plain_arithmetic_test" in report:
        p = report["plain_arithmetic_test"]
        by_task = ", ".join(f"{task} {t['correct']}/{t['n']}" for task, t in sorted(p["tasks"].items()))
        print(f"plain arithmetic: {p['overall']['correct']}/{p['overall']['n']} ({by_task})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
