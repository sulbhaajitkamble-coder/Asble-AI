#!/usr/bin/env python3
"""Build the chat fine-tuning dataset for a base chat checkpoint (no training, no downloads).

    PYTHONPATH=src python scripts/build_chat_dataset.py \\
        --checkpoint artifacts/models/qwen2.5-1.5b-instruct \\
        --out artifacts/datasets/asble-chat-tasks-v1 --seed 2026 \\
        --reasoning-per-task 400 --direct-per-task 100 --validation-per-task 10 \\
        --replay artifacts/datasets/replay-qwen2.5-1.5b-v1/replay_train.jsonl \\
        --replay-validation artifacts/datasets/replay-qwen2.5-1.5b-v1/replay_heldout.jsonl \\
        --replay-exclude configs/data/replay_exclusions.yaml \\
        --weight reverse=2 --weight program_trace=2

The identity facts (base model, maker, licence, size) are read from the checkpoint's own
metadata, and the system prompt is the one the terminal chat uses.  The manifests are written
*not reviewed / not authorized*; see foundation_model.data.chat_tasks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="the base chat checkpoint the data is for")
    parser.add_argument("--out", required=True, help="new, empty output directory")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reasoning-per-task", type=int, required=True)
    parser.add_argument("--direct-per-task", type=int, required=True)
    parser.add_argument("--validation-per-task", type=int, required=True)
    parser.add_argument("--identity-repeats", type=int, default=4)
    parser.add_argument("--identity-version", type=int, default=1, choices=(1, 2),
                        help="identity conversations: 1, or 2 (version 1 plus ones that teach it "
                             "to say what it does not know)")
    parser.add_argument("--plain-per-task", type=int, default=0,
                        help="arithmetic questions worded as a person types them, answered with worked solutions")
    parser.add_argument("--base-release-year", type=int, default=2024, help="the base model's public release year")
    parser.add_argument("--replay", action="append", default=[],
                        help="replay_train.jsonl from scripts/generate_replay.py (repeatable)")
    parser.add_argument("--replay-validation", action="append", default=[],
                        help="replay_heldout.jsonl from scripts/generate_replay.py (repeatable)")
    parser.add_argument("--replay-repeats", type=int, default=1, help="times each training replay record appears")
    parser.add_argument("--replay-exclude", help="YAML file listing training replay prompts to leave out, with reasons")
    parser.add_argument("--vary-instructions", action="store_true",
                        help="word half of the training instructions differently (validation keeps the standard one)")
    parser.add_argument("--weight", action="append", default=[], metavar="TASK=FACTOR",
                        help="scale the number of examples of one task (repeatable)")
    parser.add_argument("--tasks", help="comma-separated task names (default: all)")
    parser.add_argument("--exclude-overlap", action="append", default=[], metavar="FILE",
                        help="evaluation set (read as fm data overlap reads it) whose examples no training record "
                             "may contain; task questions that would are redrawn (repeatable)")
    args = parser.parse_args(argv)

    from foundation_model.core.config import sha256_file
    from foundation_model.core.identity import MODEL_FAMILY, system_prompt
    from foundation_model.data.chat_tasks import IdentityFacts, build_chat_task_dataset
    from foundation_model.data.synthetic import TASKS
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    weights: dict[str, float] = {}
    for item in args.weight:
        name, _, factor = item.partition("=")
        if name not in TASKS or not factor:
            print(f"error: bad --weight {item!r} (expected TASK=FACTOR with a known task)", file=sys.stderr)
            return 2
        weights[name] = float(factor)
    exclude: dict[str, str] = {}
    if args.replay_exclude:
        import yaml

        doc = yaml.safe_load(Path(args.replay_exclude).read_text(encoding="utf-8")) or {}
        for item in doc.get("excluded") or []:
            if not isinstance(item, dict) or not item.get("prompt") or not item.get("reason"):
                print(f"error: {args.replay_exclude}: every entry needs a prompt and a reason", file=sys.stderr)
                return 2
            exclude[str(item["prompt"])] = str(item["reason"])
    _config, meta = read_checkpoint_metadata(args.checkpoint)
    training = meta.training if isinstance(meta.training, dict) else {}
    if not meta.num_parameters:
        print("error: the checkpoint metadata records no parameter count", file=sys.stderr)
        return 2
    facts = IdentityFacts.from_checkpoint_metadata(training, name=MODEL_FAMILY, parameters=int(meta.num_parameters),
                                                   base_release_year=args.base_release_year)
    from foundation_model.core.errors import DatasetError
    from foundation_model.data.overlap import load_eval_set

    examples: list[str] = []
    sources: list[dict[str, object]] = []
    try:
        for path in args.exclude_overlap:
            eval_set = load_eval_set(path)
            examples.extend(eval_set.texts)
            sources.append({"path": eval_set.path, "sha256": eval_set.sha256, "examples": len(eval_set.texts),
                            "skipped_as_training_data": eval_set.skipped})
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = build_chat_task_dataset(
        args.out, seed=args.seed, system_prompt=system_prompt(training.get("source_repo"), training.get("trained_by")),
        facts=facts, reasoning_per_task=args.reasoning_per_task, direct_per_task=args.direct_per_task,
        validation_per_task=args.validation_per_task, identity_repeats=args.identity_repeats,
        tasks=args.tasks.split(",") if args.tasks else None, task_weights=weights, replay_file=args.replay,
        replay_validation_file=args.replay_validation, replay_repeats=args.replay_repeats, replay_exclude=exclude,
        vary_instructions=args.vary_instructions, identity_version=args.identity_version,
        plain_per_task=args.plain_per_task, exclude_examples=examples, exclude_sources=sources)
    if args.replay_exclude and report["replay"] is not None:
        report["replay"]["exclusions_file"] = {"path": args.replay_exclude, "sha256": sha256_file(args.replay_exclude)}
        report_path = Path(args.out) / "generation_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"kinds": report["kinds"], "facts": report["facts"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
