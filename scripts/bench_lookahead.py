#!/usr/bin/env python3
"""Time lookahead by copying (:mod:`foundation_model.generation.lookahead`) on a chat model: the
same prompts written with lookahead off and on.  Greedy by default, so every setting must write
the same reply token for token; the report says whether it did.

Read-only: it loads a checkpoint (optionally with a LoRA adapter), writes one reply per prompt and
setting, and saves the timings; it never trains and changes no file it reads.  Timings depend on
the computer and on what else runs on it: compare settings within one report, not across reports.

Example::

    PYTHONPATH=src .venv/bin/python scripts/bench_lookahead.py \\
        --checkpoint artifacts/models/qwen2.5-1.5b-instruct --adapter <adapter dir> \\
        --lookahead 0,8 --out artifacts/reports/lookahead/pro.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

CODE = '''import csv
from pathlib import Path


def load_rows(path):
    """Read a CSV file into a list of dictionaries."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def total_by_city(rows):
    totals = {}
    for row in rows:
        city = row["city"].strip()
        totals[city] = totals.get(city, 0) + float(row["amount"])
    return totals


def main(path):
    rows = load_rows(path)
    if not rows:
        print("no rows")
        return
    for city, amount in sorted(total_by_city(rows).items()):
        print(f"{city}: {amount:.2f}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
'''

TYPOS = ("Our libary will be closed on Monday becuase of the public holliday. Books that are due on that "
         "day can be returned on Tuesday without a late fee. The reading room will open again at nine "
         "oclock on Tuesday morning, and the childrens corner will have its usual story hour at eleven. "
         "If you have reserved a book, you will recieve an email when it is ready to collect. Thank you "
         "for your patience, and we look foward to seeing you soon.")

ITEMS = ["tomatoes", "bread", "olive oil", "apples", "rice", "yoghurt", "carrots", "coffee", "lentils",
         "bananas", "cheese", "onions", "pasta", "eggs", "spinach", "butter", "garlic", "milk", "honey",
         "potatoes"]

# (id, does a good reply copy text from the prompt?, the user's message)
PROMPTS: list[tuple[str, bool, str]] = [
    ("edit-code", True, "Rename the function `load_rows` to `read_rows` everywhere in this file. Reply with the "
                        f"whole changed file in one code block and nothing else.\n\n```python\n{CODE}```"),
    ("fix-typos", True, f"Correct the spelling mistakes in this notice. Reply with the corrected notice only.\n\n{TYPOS}"),
    ("sort-list", True, "Sort this shopping list alphabetically. Reply with the sorted list only, one item per "
                        "line.\n\n" + "\n".join(ITEMS)),
    ("explain", False, "Explain in about 150 words how a refrigerator keeps food cold."),
    ("story", False, "Write a short story of about 150 words about a lighthouse keeper who finds a message in a "
                     "bottle."),
    ("advice", False, "Give me five tips for sleeping better, one sentence each."),
]


def _settings(text: str) -> list[int]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    if not values or 0 not in values:
        raise ValueError("--lookahead needs 0 (off) among its values, to compare with")
    if len(set(values)) != len(values) or any(v < 0 for v in values):
        raise ValueError("--lookahead takes different values, each 0 or more")
    return values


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
    parser.add_argument("--lookahead", default="0,8", help="settings to compare, with 0 (off) among them")
    parser.add_argument("--prompts", help="only these prompt ids, comma-separated")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--sample", action="store_true",
                        help="sample with the model's recorded chat settings (seed 0) instead of greedy")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", required=True, help="JSON report (keep it under artifacts/)")
    args = parser.parse_args(argv)

    try:
        settings = _settings(args.lookahead)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    prompts = PROMPTS
    if args.prompts:
        wanted = [p.strip() for p in args.prompts.split(",") if p.strip()]
        known = {p[0] for p in PROMPTS}
        if not wanted or set(wanted) - known:
            print(f"error: --prompts takes some of {', '.join(sorted(known))}", file=sys.stderr)
            return 2
        prompts = [p for p in PROMPTS if p[0] in wanted]
    if args.max_new_tokens < 1:
        print("error: --max-new-tokens must be at least 1", file=sys.stderr)
        return 2

    import torch

    from foundation_model.architecture.cpu_math import math_environment
    from foundation_model.conversation.messages import Message
    from foundation_model.core.identity import system_prompt
    from foundation_model.core.metadata import utc_now_iso
    from foundation_model.generation.config import GenerationConfig
    from foundation_model.generation.engine import MAX_LOOKAHEAD, GenerationEngine
    from foundation_model.runtime.inference import InferenceRuntime, LocalTorchBackend
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    if max(settings) > MAX_LOOKAHEAD:
        print(f"error: lookahead goes up to {MAX_LOOKAHEAD}", file=sys.stderr)
        return 2
    if args.threads:
        torch.set_num_threads(args.threads)
    _config, meta = read_checkpoint_metadata(args.checkpoint)
    training = meta.training if isinstance(meta.training, dict) else {}
    system = system_prompt(training.get("source_repo"), training.get("trained_by"))
    try:
        runtime = InferenceRuntime.from_checkpoint(args.checkpoint, adapter=args.adapter,
                                                   allow_large_allocation=args.allow_large_model)
    except LargeModelRefusedError as exc:
        print(f"error: {large_model_hint(exc)}", file=sys.stderr)
        return 2
    if not isinstance(runtime.backend, LocalTorchBackend):  # from_checkpoint always gives one; checked for the types
        print("error: the timings need a model loaded in this process", file=sys.stderr)
        return 2
    model = runtime.backend.model.eval()
    template = runtime.template
    engine = GenerationEngine(model, runtime.tokenizer)
    sampling: dict[str, Any] = {}
    if args.sample:
        recorded = dict((runtime.chat_settings or {}).get("sampling") or {})
        sampling = {k: recorded[k] for k in ("temperature", "top_k", "top_p", "min_p", "repetition_penalty")
                    if k in recorded}
    config = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=args.sample, seed=0 if args.sample else None,
                              stop_on_eos=True, stop_token_ids=list(template.stop_token_ids),
                              skip_special_tokens=False, **sampling)
    calls = [0]
    hook = model.register_forward_pre_hook(lambda _module, _inputs: calls.__setitem__(0, calls[0] + 1))
    rows: list[dict[str, Any]] = []
    print(f"lookahead {settings} on {len(prompts)} prompts, {'sampling' if args.sample else 'greedy'}",
          file=sys.stderr)
    try:
        with torch.no_grad():
            for index, (prompt_id, copies, text) in enumerate(prompts):
                messages = [Message("system", system), Message("user", text)] if system else [Message("user", text)]
                ids = list(template.render(messages, add_generation_prompt=True).input_ids)
                order = settings if index % 2 == 0 else list(reversed(settings))  # neither setting always goes first
                runs: dict[int, dict[str, Any]] = {}
                for lookahead in order:
                    calls[0] = 0
                    started = time.perf_counter()
                    session = engine.start([ids], config, lookahead=lookahead)
                    read = time.perf_counter()
                    try:
                        result = session.run()[0]
                    finally:
                        session.close()
                    done = time.perf_counter()
                    runs[lookahead] = {
                        "lookahead": lookahead, "reading_seconds": round(read - started, 3),
                        "writing_seconds": round(done - read, 3), "written_tokens": result.completion_tokens,
                        "writing_tokens_per_second": round(result.completion_tokens / (done - read), 3)
                        if done > read else 0.0,
                        "model_calls": calls[0], "finish_reason": result.finish_reason.value,
                        "proposals": result.lookahead, "token_ids": result.token_ids,
                    }
                    print(f"  {prompt_id:<10} lookahead {lookahead:>2}: {result.completion_tokens} tokens, "
                          f"{runs[lookahead]['writing_tokens_per_second']:.2f} tokens/s", file=sys.stderr, flush=True)
                base = runs[0]
                reply = template.parse_assistant_output(base["token_ids"]).content
                for lookahead in settings:
                    run = runs[lookahead]
                    run["same_tokens_as_off"] = run["token_ids"] == base["token_ids"]
                    run["speed_up"] = (round(run["writing_tokens_per_second"] / base["writing_tokens_per_second"], 3)
                                       if base["writing_tokens_per_second"] else None)
                rows.append({"id": prompt_id, "copies_from_prompt": copies, "prompt_tokens": len(ids),
                             "reply": reply, "runs": [{k: v for k, v in runs[n].items() if k != "token_ids"}
                                                      for n in settings]})
    finally:
        hook.remove()

    summary: dict[str, Any] = {}
    for lookahead in settings:
        entry: dict[str, Any] = {}
        for group, copying in (("copies", True), ("does_not_copy", False), ("all", None)):
            chosen = [next(r for r in row["runs"] if r["lookahead"] == lookahead) for row in rows
                      if copying is None or row["copies_from_prompt"] is copying]
            if not chosen:
                continue
            tokens = sum(r["written_tokens"] for r in chosen)
            seconds = sum(r["writing_seconds"] for r in chosen)
            proposed = sum((r["proposals"] or {}).get("proposed", 0) for r in chosen)
            accepted = sum((r["proposals"] or {}).get("accepted", 0) for r in chosen)
            entry[group] = {"prompts": len(chosen), "written_tokens": tokens, "writing_seconds": round(seconds, 2),
                            "writing_tokens_per_second": round(tokens / seconds, 3) if seconds else 0.0,
                            "model_calls": sum(r["model_calls"] for r in chosen),
                            "proposed": proposed, "accepted": accepted,
                            "same_tokens_as_off": sum(bool(r["same_tokens_as_off"]) for r in chosen)}
        summary[str(lookahead)] = entry
    for lookahead in settings:
        for group, entry in summary[str(lookahead)].items():
            off = summary["0"][group]["writing_tokens_per_second"]
            entry["speed_up"] = round(entry["writing_tokens_per_second"] / off, 3) if off else None

    status = runtime.status()
    report = {
        "report": "lookahead by copying: the same prompts written with lookahead off and on",
        "created_at": utc_now_iso(),
        "model": {"name": status.model_name, "checkpoint": args.checkpoint, "adapter": runtime.adapter,
                  "quantization": runtime.quantization},
        "decoding": "sampling" if args.sample else "greedy",
        "sampling": sampling or None,
        "max_new_tokens": args.max_new_tokens,
        "threads": torch.get_num_threads(),
        "lookahead": settings,
        "notes": ("writing_tokens_per_second counts every token written (the first comes from reading the prompt) "
                  "over the time after the prompt was read. Greedy replies must be the same with lookahead on: "
                  "same_tokens_as_off says whether they were. Other programs running at the same time change "
                  "the timings; the settings of one prompt ran one after the other, in alternating order."),
        "summary": summary,
        "environment": math_environment(),
        "prompts": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{'lookahead':>9}  {'copies':>14}  {'does not copy':>14}  {'same tokens':>11}", file=sys.stderr)
    for lookahead in settings:
        entry = summary[str(lookahead)]
        cells = []
        for group in ("copies", "does_not_copy"):
            part = entry.get(group)
            cells.append(f"{part['writing_tokens_per_second']:6.2f} t/s {part['speed_up']:.2f}x" if part else "-")
        print(f"{lookahead:>9}  {cells[0]:>14}  {cells[1]:>14}  {entry['all']['same_tokens_as_off']:>5}/"
              f"{entry['all']['prompts']}", file=sys.stderr)
    print(f"Wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
