"""``fm train ...`` and ``fm tokenizer train`` — every training command refuses by default.

Exit codes: 0 success, 1 validation failure / error, 3 TRAINING LOCKED (also when another
run is active: one training run at a time, see :mod:`foundation_model.training.run_lock`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from foundation_model.core.errors import TrainingLockedError
from foundation_model.core.flags import FLAG_NAMES, SafetyFlags
from foundation_model.training.approval import (
    HARD_LOCK_ENV,
    LOCKED_MESSAGE,
    ApprovalRecord,
    GateEnvironment,
    Stage,
    TrainingRequest,
    evaluate_gate,
    required_statement,
    training_runs_started,
)

EXIT_LOCKED = 3


def _print_locked(reason: str) -> int:
    print(LOCKED_MESSAGE)
    print(reason)
    return EXIT_LOCKED


def _load_config(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from foundation_model.training.config import load_training_config

    return load_training_config(args.config, args.override)


def _gate_manifest(config) -> Path | None:  # type: ignore[no-untyped-def]
    """The manifest the gate checks: the first missing one of a mixture, so a gap is never hidden."""
    paths = [config.resolve_path(m) for m, _w in config.train_manifests()]
    missing = [p for p in paths if p is None or not Path(p).is_file()]
    return (missing or paths or [None])[0]


def build_request(config, args: argparse.Namespace) -> TrainingRequest:  # type: ignore[no-untyped-def]
    return TrainingRequest(
        stage=Stage(config.stage),
        run_id=config.run_id,
        config_sha256=config.sha256(),
        readiness_problems=config.readiness_problems(),
        dataset_manifest=_gate_manifest(config),
        world_size=config.distributed.world_size,
        num_nodes=config.hardware_budget.max_nodes,
        cli_approval_flag=bool(getattr(args, "i_approve_training", False)),
        cli_confirmed_run_id=getattr(args, "confirm_run_id", None),
        approval_path=Path(args.approval) if getattr(args, "approval", None) else None,
        validation_report_path=Path(args.validation_report) if getattr(args, "validation_report", None) else None,
    )


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


def cmd_status(_args: argparse.Namespace) -> int:
    env = GateEnvironment.capture()
    flags = SafetyFlags.from_env()
    print("Training lock status")
    for name in FLAG_NAMES:
        print(f"  {name:<32} {'true' if flags.is_enabled(name) else 'false'}")
    print(f"  {HARD_LOCK_ENV:<32} {'set' if env.hard_lock else 'not set'}")
    print(f"  {'test harness detected':<32} {env.under_test_harness}")
    print(f"  {'training runs started':<32} {training_runs_started()}")
    from foundation_model.training.run_lock import active_runs, find_run_dirs

    active = active_runs(find_run_dirs())
    print(f"  {'active runs':<32} {', '.join(a['run_id'] for a in active) or 'none'}")
    for activity in active:
        print(f"    {activity['run_id']}: {activity['because']}")
    print("Every training command refuses unless all approval conditions hold (docs/TRAINING_GUIDE.md), "
          "and while another run is active.")
    print("No training has been started.")
    return 0


def cmd_stages(_args: argparse.Namespace) -> int:
    from foundation_model.training.stages import STAGES

    for spec in STAGES.values():
        print(f"{spec.stage.value:<12} {spec.title}\n    status:  {spec.status}\n    objective: {spec.objective}\n"
              f"    flags:   {', '.join(spec.required_flags)}\n    data:    {', '.join(spec.data_formats)}\n    notes:   {spec.notes}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from foundation_model.training.validation import validate_training_config

    config = _load_config(args)
    report = validate_training_config(config, verify_hashes=args.verify_hashes)
    if args.out:
        out = Path(args.out)
    else:
        base = config.resolve_path(config.output_dir) if config.output_dir else None
        out = (base.parent if base else Path("artifacts/reports")) / f"validation_{config.run_id or 'template'}.json"
    report.save(out)
    print(report.summary())
    print(f"Report written to {out}")
    return 0 if report.passed else 1


def cmd_approval_template(args: argparse.Namespace) -> int:
    config = _load_config(args)
    out = Path(args.out)
    if out.exists():
        print(f"{out} already exists; refusing to overwrite an approval record.", file=sys.stderr)
        return 1
    sha = config.sha256()
    statement = required_statement(config.run_id or "<run_id>", config.stage, sha)
    header = (
        "# Training approval record — NOT APPROVED.\n"
        "# Only the owner may edit this file.  To approve, the owner sets approved: true, fills in\n"
        "# approved_by / approved_at / expires_at (ISO-8601 with timezone, at most 30 days apart),\n"
        "# sets both acknowledgements to true after checking the hardware budget and the dataset\n"
        "# license, and copies this exact statement into `statement`:\n"
        f"#   {statement}\n"
        "# Editing this file alone does not start anything; see docs/TRAINING_GUIDE.md.\n"
    )
    body = yaml.safe_dump(ApprovalRecord.template(config.run_id, config.stage, sha), sort_keys=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + body, encoding="utf-8")
    print(f"Wrote non-approving template {out} (approved: false). No training has been started.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if not args.config:
        return _print_locked("A separate training configuration is required: --config <run config yaml>.")
    try:
        config = _load_config(args)
    except Exception as exc:  # noqa: BLE001 - any loading failure keeps training locked
        return _print_locked(f"The training configuration could not be loaded: {exc}")
    if config.stage == "tokenizer":
        return _print_locked("Tokenizer training uses `fm tokenizer train`.")
    request = build_request(config, args)
    decision = evaluate_gate(request)
    if not decision.granted:
        print(decision.report())
        return EXIT_LOCKED
    from foundation_model.training.trainer import Trainer  # imported only after approval

    try:
        summary = Trainer(config, request).run()
    except TrainingLockedError as exc:
        print(str(exc))
        return EXIT_LOCKED
    print(json.dumps(summary.__dict__, indent=2))
    return 0


def cmd_tokenizer_train(args: argparse.Namespace) -> int:
    if not args.config:
        return _print_locked("A separate tokenizer-training configuration is required: --config <run config yaml>.")
    try:
        config = _load_config(args)
    except Exception as exc:  # noqa: BLE001 - any loading failure keeps training locked
        return _print_locked(f"The training configuration could not be loaded: {exc}")
    if config.stage != "tokenizer":
        return _print_locked(f"--config describes stage {config.stage!r}, not 'tokenizer'.")
    request = build_request(config, args)
    decision = evaluate_gate(request)
    if not decision.granted:
        print(decision.report())
        return EXIT_LOCKED
    from foundation_model.data.manifests import DatasetManifest  # only after approval
    from foundation_model.data.readers import iter_manifest
    from foundation_model.tokenizer.config import load_tokenizer_config
    from foundation_model.tokenizer.tokenizer_trainer import train_bpe_tokenizer

    tok_config = load_tokenizer_config(config.tokenizer_profile)  # type: ignore[arg-type]
    manifest = DatasetManifest.load(request.dataset_manifest)  # type: ignore[arg-type]
    problems = manifest.training_problems()
    if not problems:
        from foundation_model.data.personal_data import personal_data_problem

        personal = personal_data_problem(manifest, manifest_path=str(request.dataset_manifest))
        problems = [personal] if personal else []
    if problems:
        return _print_locked("Dataset not authorized for training: " + "; ".join(problems))
    texts = (r.text for r in iter_manifest(manifest, max_records=config.data.max_documents))
    output = config.resolve_path(config.output_dir) or tok_config.resolved_artifact_dir()
    try:
        tokenizer = train_bpe_tokenizer(
            texts, tok_config, request, output_dir=output,  # type: ignore[arg-type]
            provenance={"manifest": manifest.name, "manifest_version": manifest.version, "run_id": config.run_id},
        )
    except TrainingLockedError as exc:
        print(str(exc))
        return EXIT_LOCKED
    print(f"Trained tokenizer {tokenizer.name} with {tokenizer.vocab_size} IDs at {output}")
    return 0


# --------------------------------------------------------------------------------------
# Parser wiring
# --------------------------------------------------------------------------------------


def cmd_preflight(args: argparse.Namespace) -> int:
    """Measure, on the real model and data, what an approved run would cost; never updates weights."""
    from foundation_model.training.trainer import preflight

    config = _load_config(args)
    from foundation_model.training.run_lock import active_runs, find_run_dirs

    out_dir = config.resolve_path(config.output_dir) if config.output_dir else None
    busy = active_runs(find_run_dirs([out_dir.parent] if out_dir else []))
    for activity in busy:
        print(f"Note: training run {activity['run_id']} is active ({activity['because']}): this preflight shares the "
              "CPU and memory with it, so its times are slower than the run would see on its own.", file=sys.stderr)
    result = preflight(config, micro_batches=args.micro_batches, device=args.device, longest=args.longest)
    if busy:
        result["active_runs_during_preflight"] = [a["run_id"] for a in busy]
    out = Path(args.out) if args.out else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if out is not None:
        print(f"Preflight report written to {out}")
    print("Preflight ran forward/backward passes without an optimizer: no weights changed, nothing was saved, "
          "no training has been started.")
    return 0 if result.get("weights_unchanged") else 1


def cmd_stop(args: argparse.Namespace) -> int:
    from foundation_model.training.control import request_stop

    path = request_stop(args.output_dir, args.reason)
    print(f"Stop requested: wrote {path}. A running trainer saves a checkpoint and exits at its next step; "
          "resume later with the same command (it continues from the run's latest checkpoint).")
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    from foundation_model.training.monitor import summarize_metrics

    summary = summarize_metrics(args.output_dir)
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
        return 0
    print(f"Run directory: {args.output_dir}")
    for key in ("last_step", "tokens_seen", "last_loss", "perplexity", "lr", "grad_norm", "tokens_per_second",
                "elapsed_s", "rss_gib", "peak_rss_gib", "cuda_allocated_gib", "gpu_utilization_percent",
                "last_eval_loss", "best_eval_loss", "best_eval_step"):
        if summary.get(key) is not None:
            print(f"  {key:<24} {summary[key]}")
    finished = summary.get("finished")
    if finished:
        print(f"  {'finished':<24} stopped_because={finished.get('stopped_because')} "
              f"steps={finished.get('steps_completed')} final={finished.get('final_checkpoint')}")
    elif summary.get("train_records"):
        print(f"  {'finished':<24} no (running, stopped without a summary, or crashed)")
    if summary.get("warnings"):
        print(f"  {'warnings':<24} {summary['warnings']}")
    curve = summary.get("loss_curve") or []
    if curve:
        print("  loss curve (step: loss): " + ", ".join(f"{s}: {v:.4f}" for s, v in curve[-12:]))
    return 0


def _add_run_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="dedicated training-run YAML (not a template)")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--i-approve-training", action="store_true", help="explicit command-line approval flag")
    p.add_argument("--confirm-run-id", help="must equal the config's run_id")
    p.add_argument("--approval", help="owner-signed approval YAML (see `fm train approval-template`)")
    p.add_argument("--validation-report", help="passing report from `fm train validate` (< 7 days old)")


def add_train_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    train = subparsers.add_parser("train", help="training commands (LOCKED by default)")
    sub = train.add_subparsers(dest="train_command", required=True)
    sub.add_parser("status", help="show lock flags; never trains").set_defaults(func=cmd_status)
    sub.add_parser("stages", help="list training stages and implementation status").set_defaults(func=cmd_stages)
    v = sub.add_parser("validate", help="static pre-training validation report (never trains)")
    v.add_argument("--config", required=True)
    v.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    v.add_argument("--out")
    v.add_argument("--verify-hashes", action="store_true",
                   help="hash every data file (reads all bytes); an approved run always does, and refuses a changed file")
    v.set_defaults(func=cmd_validate)
    a = sub.add_parser("approval-template", help="write a NON-approving approval record template")
    a.add_argument("--config", required=True)
    a.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    a.add_argument("--out", required=True)
    a.set_defaults(func=cmd_approval_template)
    r = sub.add_parser("run", help="start a training run (refuses unless every approval condition holds)")
    _add_run_arguments(r)
    r.set_defaults(func=cmd_run)
    f = sub.add_parser("preflight", help="measure speed/memory/estimates on real data; never updates weights")
    f.add_argument("--config", required=True)
    f.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    f.add_argument("--micro-batches", type=int, default=3, help="forward/backward passes to time (1-20)")
    f.add_argument("--longest", type=int, default=2,
                   help="also pass the training set's N largest micro-batches, for memory (0-5, default 2; "
                        "finding them takes one pass over the training data)")
    f.add_argument("--device")
    f.add_argument("--out", help="write the JSON report here")
    f.set_defaults(func=cmd_preflight)
    s = sub.add_parser("stop", help="ask a running trainer to checkpoint and exit (writes <output_dir>/STOP)")
    s.add_argument("--output-dir", required=True)
    s.add_argument("--reason", default="owner requested stop")
    s.set_defaults(func=cmd_stop)
    m = sub.add_parser("monitor", help="summarize metrics.jsonl / warnings.jsonl of a run directory")
    m.add_argument("--output-dir", required=True)
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_monitor)


def add_tokenizer_train_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    t = subparsers.add_parser("train", help="train a BPE tokenizer (LOCKED by default)")
    _add_run_arguments(t)
    t.set_defaults(func=cmd_tokenizer_train)
