"""``fm`` — command-line interface.

    fm info                         environment, flags and lock status
    fm params [--model NAME ...]    analytic parameter / memory estimates (no allocation)
    fm tokenize TEXT                encode with a tokenizer
    fm detokenize ID [ID ...]       decode token IDs
    fm generate PROMPT ...          generate from a local checkpoint or an explicit random-weights model
    fm serve ...                    start the local API (127.0.0.1 by default)
    fm train ...                    training commands (LOCKED by default)
    fm tokenizer ...                tokenizer inspection; `train` is LOCKED by default
    fm data ...                     dataset manifests, validation, preparation
    fm eval ...                     tokenizer metrics and perplexity (local data only)
    fm checkpoint inspect DIR       print checkpoint metadata without loading weights
    fm model fetch-base ...         pinned base-model download (only with --i-approve-download) + import
    fm model verify-base DIR        check that DIR holds exactly the pinned base model

No command trains, downloads, or calls an external API unless explicitly asked and, for
training, explicitly approved by the owner.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from foundation_model import __version__
from foundation_model.core.metadata import RANDOM_WEIGHTS_WARNING

BANNER = "=" * 78


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


# --------------------------------------------------------------------------------------
# info / params
# --------------------------------------------------------------------------------------


def cmd_info(_args: argparse.Namespace) -> int:
    from foundation_model.core.device import describe_hardware
    from foundation_model.core.flags import FLAG_NAMES, SafetyFlags
    from foundation_model.core.identity import MODEL_FAMILY, served_model_id
    from foundation_model.core.metadata import framework_info
    from foundation_model.training.approval import training_runs_started

    flags = SafetyFlags.from_env()
    _print_json({
        "model": {"name": MODEL_FAMILY, "served_id_example": served_model_id("small"),
                  "note": "the name implies no capability; each model's weights_status says whether it is trained"},
        "software": framework_info(),
        "hardware": describe_hardware(),
        "safety_flags": {name: flags.is_enabled(name) for name in FLAG_NAMES},
        "training_runs_started": training_runs_started(),
        "note": "No trained weights ship with this project. No training has been started.",
    })
    return 0


def cmd_params(args: argparse.Namespace) -> int:
    from foundation_model.core.config import find_config_dir, load_model_config
    from foundation_model.core.estimates import (
        count_parameters,
        format_bytes,
        format_count,
        kv_cache_bytes,
        training_memory_estimate,
        weights_bytes,
    )

    names = args.model or sorted(p.stem for p in (find_config_dir() / "model").glob("*.yaml"))
    rows = []
    for name in names:
        cfg = load_model_config(name)
        n = count_parameters(cfg)
        rows.append({
            "profile": name,
            "parameters": n.total,
            "parameters_human": format_count(n.total),
            "non_embedding": format_count(n.non_embedding),
            "layers": cfg.num_layers,
            "hidden": cfg.hidden_size,
            "heads_q_kv": f"{cfg.num_heads}/{cfg.num_kv_heads}",
            "vocab": cfg.vocab_size,
            "max_seq_len": cfg.max_seq_len,
            "weights_bf16": format_bytes(weights_bytes(cfg, "bfloat16")),
            "kv_cache_bf16_per_seq_at_max_len": format_bytes(kv_cache_bytes(cfg, 1, cfg.max_seq_len, "bfloat16")),
            "train_mem_estimate_mb1_seq2048": format_bytes(training_memory_estimate(cfg, 1, min(2048, cfg.max_seq_len)).total),
        })
    _print_json({"profiles": rows, "note": "Analytic counts and estimates; nothing was allocated."})
    return 0


# --------------------------------------------------------------------------------------
# tokenizer
# --------------------------------------------------------------------------------------


def _tokenizer(name: str):  # type: ignore[no-untyped-def]
    from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

    return load_tokenizer(name)


def cmd_tokenize(args: argparse.Namespace) -> int:
    tok = _tokenizer(args.tokenizer)
    ids = tok.encode(args.text, add_bos=False if args.no_special else None, add_eos=False if args.no_special else None)
    _print_json({"tokenizer": tok.name, "count": len(ids), "ids": ids})
    return 0


def cmd_detokenize(args: argparse.Namespace) -> int:
    tok = _tokenizer(args.tokenizer)
    print(tok.decode(args.ids, skip_special=args.skip_special))
    return 0


def cmd_tokenizer_info(args: argparse.Namespace) -> int:
    _print_json(_tokenizer(args.tokenizer).describe())
    return 0


# --------------------------------------------------------------------------------------
# generate / serve
# --------------------------------------------------------------------------------------


def _runtime(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from foundation_model.runtime.inference import InferenceRuntime

    if args.checkpoint:
        return InferenceRuntime.from_checkpoint(args.checkpoint, device=args.device,
                                                allow_large_allocation=args.allow_large_model)
    if args.random_init:
        return InferenceRuntime.random_init(args.model_config, args.tokenizer, seed=args.init_seed, device=args.device)
    return None


def _warn_if_untrained(runtime: Any) -> None:
    status = runtime.status()
    if status.model_loaded:
        print(f"model: {status.model_name} (weights_status: {status.weights_status})", file=sys.stderr)
    if status.model_loaded and not status.weights_trained:
        print(BANNER, file=sys.stderr)
        print(status.warning or RANDOM_WEIGHTS_WARNING, file=sys.stderr)
        print(BANNER, file=sys.stderr)


def cmd_generate(args: argparse.Namespace) -> int:
    from foundation_model.conversation.messages import Message
    from foundation_model.generation.config import GenerationConfig

    if not (args.checkpoint or args.random_init):
        print("Give --checkpoint DIR (a local checkpoint) or --random-init (explicit random-weights development model).",
              file=sys.stderr)
        return 2
    runtime = _runtime(args)
    _warn_if_untrained(runtime)
    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=not args.greedy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stop_sequences=args.stop,
        seed=args.seed,
    ).validate()
    if args.chat:
        messages = [Message("user", args.prompt)]
        if args.stream:
            for chunk in runtime.stream_chat(messages, config):
                print(chunk.text, end="", flush=True)
            print()
        else:
            print(runtime.chat(messages, config).message.content)
        return 0
    if args.stream:
        for chunk in runtime.stream_completion(args.prompt, config):
            print(chunk.text, end="", flush=True)
        print()
        return 0
    result = runtime.complete([args.prompt], config)[0]
    if args.json:
        _print_json(result.to_dict())
    else:
        print(result.text)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from foundation_model.chat_cli import main as chat_main

    return chat_main([])


def cmd_serve(args: argparse.Namespace) -> int:
    from foundation_model.runtime.inference import InferenceRuntime
    from foundation_model.serving.server import serve
    from foundation_model.serving.settings import ServerSettings, load_server_settings

    settings = load_server_settings(args.config) if args.config else ServerSettings()
    for name in ("host", "port", "api_key_env", "max_concurrent_requests"):
        if getattr(args, name) is not None:
            setattr(settings, name, getattr(args, name))
    settings.validate()  # refuse insecure settings before loading any model
    runtime = _runtime(args) or InferenceRuntime.without_model(_tokenizer(args.tokenizer))
    _warn_if_untrained(runtime)
    serve(runtime, settings)
    return 0


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------


def cmd_data_create(args: argparse.Namespace) -> int:
    from foundation_model.data.manifests import create_manifest

    out = Path(args.out)
    if out.exists():
        print(f"{out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    manifest = create_manifest(args.name, args.files, file_format=args.format, root=out.parent)
    manifest.save(out)
    print(f"Wrote {out}. License review and training authorization are NOT set; only the owner may set them.")
    return 0


def cmd_data_validate(args: argparse.Namespace) -> int:
    from foundation_model.data.manifests import DatasetManifest

    manifest = DatasetManifest.load(args.manifest)
    problems = manifest.problems(check_files=True, verify_hashes=args.verify_hashes)
    training = manifest.training_problems()
    _print_json({"manifest": manifest.name, "problems": problems, "training_authorization_problems": training,
                 "usable_for_training": not problems and not training})
    return 0 if not problems else 1


def cmd_data_card(args: argparse.Namespace) -> int:
    from foundation_model.data.data_card import data_card

    card = data_card(args.manifest, max_records=args.max_records)
    if not args.out:
        print(card, end="")
        return 0
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} exists; refusing to overwrite (add --force to replace it)", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(card, encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def cmd_data_prepare(args: argparse.Namespace) -> int:
    from foundation_model.data.manifests import DatasetManifest
    from foundation_model.data.pipeline import PipelineConfig, prepare_dataset

    manifest = DatasetManifest.load(args.manifest)
    config = PipelineConfig(max_records=args.max_records, drop_contaminated=not args.keep_contaminated)
    if args.eval_set:
        from foundation_model.data.overlap import load_eval_set

        for path in args.eval_set:
            eval_set = load_eval_set(path)
            config.contamination_texts.extend(eval_set.texts)
            config.contamination_sources.append({"path": eval_set.path, "sha256": eval_set.sha256,
                                                 "examples": len(eval_set.texts),
                                                 "skipped_as_training_data": eval_set.skipped})
    report = prepare_dataset(manifest, _tokenizer(args.tokenizer), args.out, config, confirm=args.confirm)
    _print_json(report.to_dict())
    return 0


def cmd_data_overlap(args: argparse.Namespace) -> int:
    from foundation_model.core.errors import DatasetError
    from foundation_model.data.overlap import load_eval_set, overlap_report

    if args.ngram < 1 or args.min_words < 1 or args.examples < 0 or not 0 < args.fail_share <= 1:
        raise DatasetError("--ngram and --min-words must be at least 1, --examples at least 0, and --fail-share "
                           "above 0 and at most 1")
    if args.out and Path(args.out).exists():
        raise DatasetError(f"{args.out} already exists; choose a new report file")
    report = overlap_report(args.train, [load_eval_set(p) for p in args.eval_set], n=args.ngram,
                            min_words=args.min_words, fail_share=args.fail_share, examples=args.examples)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _print_json(report)
    found = sum(e["found_in_training"] for e in report["evaluation"])
    whole = sum(e["found_whole"] for e in report["evaluation"])
    partial = sum(e["partial_overlap"] for e in report["evaluation"])
    note = (f"; {partial} more share some {args.ngram}-word runs with training text, below --fail-share "
            f"{args.fail_share} (listed under partial)" if partial else "")
    if found:
        print(f"overlap: {found} evaluation example(s) appear in the training data, {whole} of them word for word "
              f"({report['training_records_with_overlap']} training record(s)){note}", file=sys.stderr)
        return 1
    print(f"no evaluation example appears in the training data{note}", file=sys.stderr)
    return 0


def cmd_data_personal(args: argparse.Namespace) -> int:
    from foundation_model.core.errors import DatasetError
    from foundation_model.data.manifests import DatasetManifest
    from foundation_model.data.personal_data import KINDS, scan_manifest

    if args.examples < 0:
        raise DatasetError("--examples must be 0 or more")
    manifest = DatasetManifest.load(args.manifest)
    problems = manifest.problems(check_files=True)
    if problems:
        raise DatasetError("manifest problems: " + "; ".join(problems))
    scan = scan_manifest(manifest, max_records=args.max_records, examples=args.examples)
    _print_json({"manifest": manifest.name, **scan.to_dict(),
                 "contains_personal_data": manifest.provenance.contains_personal_data,
                 "reviewed": manifest.personal_data_reviewed(), "looked_for": list(KINDS),
                 "note": "a heuristic: it cannot find names or street addresses, and what it finds may be "
                         "harmless; the owner reviews the records and decides"})
    if scan.flagged:
        kinds = ", ".join(f"{kind} {count}" for kind, count in sorted(scan.kinds.items()))
        print(f"personal data: {scan.flagged} of {scan.records} records look like they contain some ({kinds}); "
              "review the records listed under flagged_record_ids", file=sys.stderr)
        return 1
    print(f"no record of {scan.records} looks like it contains an email address, phone number, public IP "
          "address, card number or IBAN", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------------------
# eval / checkpoint
# --------------------------------------------------------------------------------------


def _read_texts(path: str, limit: int) -> list[str]:
    p = Path(path)
    texts = []
    if p.suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                texts.append(json.loads(line)["text"])
            if len(texts) >= limit:
                break
    else:
        texts = [t for t in p.read_text(encoding="utf-8").split("\n\n") if t.strip()][:limit]
    return texts


def cmd_eval_tokenizer(args: argparse.Namespace) -> int:
    from foundation_model.evaluation.tokenizer_eval import SMOKE_SAMPLES, evaluate_tokenizer

    tok = _tokenizer(args.tokenizer)
    samples = _read_texts(args.file, args.max_docs) if args.file else SMOKE_SAMPLES
    result = evaluate_tokenizer(tok, samples)
    data = result.to_dict()
    data["source"] = args.file or "built-in smoke samples (software check, not a benchmark)"
    _print_json(data)
    return 0 if result.roundtrip_failures == 0 else 1


def cmd_eval_perplexity(args: argparse.Namespace) -> int:
    from foundation_model.core.config import sha256_file
    from foundation_model.core.identity import served_model_id
    from foundation_model.evaluation.perplexity import evaluate_perplexity
    from foundation_model.evaluation.report import COMPLETED, EvaluationReport, MetricResult
    from foundation_model.runtime.model_loader import load_checkpoint

    loaded = load_checkpoint(args.checkpoint, device=args.device)
    tok = loaded.tokenizer or _tokenizer("byte_level")
    texts = _read_texts(args.data, args.max_docs)
    seqs = [tok.encode(t)[: args.max_tokens_per_doc] for t in texts]
    result = evaluate_perplexity(loaded.model, seqs, window=args.window)
    report = EvaluationReport(
        model_name=served_model_id(loaded.model.config.name), model_config_sha256=loaded.model.config.sha256(),
        weights_status=loaded.metadata.weights_status, checkpoint=str(loaded.path),
        tokenizer_fingerprint=tok.fingerprint(),
        dataset={"path": args.data, "sha256": sha256_file(args.data), "documents": len(seqs)},
        warning=loaded.model.weights_status.warning,
    )
    report.add(MetricResult("perplexity", "perplexity", COMPLETED, result.perplexity, result.ci_low, result.ci_high,
                            result.num_tokens, {"window": args.window, "max_docs": args.max_docs}))
    if args.out:
        report.save_json(args.out)
    print(report.to_markdown())
    return 0


def cmd_checkpoint_inspect(args: argparse.Namespace) -> int:
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    config, meta = read_checkpoint_metadata(args.directory)
    _print_json({"model_config": config.name, "metadata": meta.__dict__})
    return 0


def cmd_checkpoint_list(args: argparse.Namespace) -> int:
    from foundation_model.training.checkpoint_manager import list_checkpoints

    _print_json(list_checkpoints(args.run_dir))
    return 0


def cmd_checkpoint_validate(args: argparse.Namespace) -> int:
    from foundation_model.training.checkpoint_manager import validate_checkpoint

    result = validate_checkpoint(args.path)
    _print_json(result)
    return 0 if result["ok"] else 1


def cmd_checkpoint_compare(args: argparse.Namespace) -> int:
    from foundation_model.training.checkpoint_manager import compare_checkpoints

    _print_json(compare_checkpoints(args.a, args.b))
    return 0


def cmd_checkpoint_export(args: argparse.Namespace) -> int:
    from foundation_model.training.checkpoint_manager import export_checkpoint

    _print_json(export_checkpoint(args.src, args.dst, dtype=args.dtype))
    return 0


def cmd_checkpoint_merge_adapter(args: argparse.Namespace) -> int:
    from foundation_model.adapters.merge import merge_adapter
    from foundation_model.app.pull import quant_spec
    from foundation_model.core.config import sha256_file

    meta = merge_adapter(args.base, args.adapter, args.dst, quantization=quant_spec(args.precision),
                         allow_large_allocation=args.allow_large_model)
    out = Path(args.dst)
    _print_json({"path": str(out), "precision": args.precision, "weights_status": meta.weights_status,
                 "weights_sha256": meta.weights_sha256, "base": args.base, "adapter": args.adapter,
                 "base_weights_unchanged_note": "the base checkpoint and the adapter were only read",
                 "size_mib": round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20, 2),
                 "weights_file_sha256_checked": sha256_file(out / meta.weights_file) == meta.weights_sha256})
    return 0


def cmd_model_fetch_base(args: argparse.Namespace) -> int:
    from foundation_model.interop.base_model import download_plan, fetch_and_import

    if not args.i_approve_download:
        _print_json({"downloaded": False, "plan": download_plan(args.download_dir, args.out),
                     "note": "nothing was downloaded; add --i-approve-download to fetch these files"})
        return 2
    report = fetch_and_import(args.download_dir, args.out, approve=True, remove_download=args.remove_download,
                              progress=lambda message: print(message, file=sys.stderr, flush=True))
    _print_json(report)
    return 0


def cmd_model_verify_base(args: argparse.Namespace) -> int:
    from foundation_model.interop.base_model import EXPECTED_IMPORT, REPO_ID, REVISION, verify_base_model

    problems = verify_base_model(args.directory, hash_weights=not args.no_hash)
    _print_json({"directory": args.directory, "identical_to_pinned_import": not problems, "problems": problems,
                 "expected": {"source": f"{REPO_ID}@{REVISION}", **EXPECTED_IMPORT},
                 "weights_rehashed": not args.no_hash})
    return 0 if not problems else 1


def cmd_data_synth(args: argparse.Namespace) -> int:
    from foundation_model.data.synthetic import build_dataset

    report = build_dataset(args.out, seed=args.seed, train_per_task=args.train_per_task,
                           validation_per_task=args.validation_per_task, test_per_task=args.test_per_task,
                           tasks=args.tasks or None)
    _print_json({"out": args.out, "files": report["files"], "split_overlap": report["split_overlap"],
                 "note": "manifests are written NOT authorized for training; the owner reviews and authorizes them"})
    return 0


def _eval_tasks_chat(args: argparse.Namespace) -> int:
    from foundation_model.conversation.chatml import apply_think_option, thinking_state
    from foundation_model.core.identity import system_prompt
    from foundation_model.evaluation.verified_tasks import chat_evaluation_report
    from foundation_model.runtime.inference import InferenceRuntime
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    if not args.checkpoint:
        print("error: --chat needs --checkpoint (a chat model)", file=sys.stderr)
        return 2
    _config, meta = read_checkpoint_metadata(args.checkpoint)
    runtime = InferenceRuntime.from_checkpoint(args.checkpoint, dtype=args.dtype, adapter=args.adapter,
                                               allow_large_allocation=args.allow_large_model)
    if getattr(runtime.template, "format_name", None) != "chatml":
        print("error: this checkpoint has no chat template; evaluate it without --chat", file=sys.stderr)
        return 2
    try:
        apply_think_option(runtime.template, args.think)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    status = runtime.status()
    model = runtime.backend.model  # type: ignore[union-attr]
    model.eval()
    training = meta.training if isinstance(meta.training, dict) else {}
    system = None if args.no_system else (args.system if args.system is not None else
                                          system_prompt(training.get("source_repo"), training.get("trained_by")))
    label = {"name": status.model_name, "checkpoint": args.checkpoint, "weights_status": status.weights_status,
             "weights_sha256": meta.weights_sha256, "parameters": model.num_parameters(),
             "dtype": str(next(model.parameters()).dtype).replace("torch.", ""), "adapter": runtime.adapter,
             "quantization": runtime.quantization}  # None for a model at its own precision

    def progress(done: int, total: int, seconds: float) -> None:
        print(f"  {done}/{total} questions, {seconds:.0f} s", file=sys.stderr, flush=True)

    report = chat_evaluation_report(model, runtime.tokenizer, runtime.template, args.test, model_label=label,
                                    mode=args.chat, system=system, limit_per_task=args.limit_per_task,
                                    batch_size=args.batch_size, progress=progress, max_new_tokens=args.max_new_tokens)
    report["thinking"] = thinking_state(runtime.template)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"model: {status.model_name} ({args.chat} mode, thinking {report['thinking']})")
    print(f"{'task':<20}{'n':>6}{'accuracy':>10}{'strict':>8}{'95% CI':>18}{'majority':>10}")
    for task, t in report["tasks"].items():
        ci = f"[{t['ci95'][0]:.3f}, {t['ci95'][1]:.3f}]"
        print(f"{task:<20}{t['n']:>6}{t['accuracy']:>10.3f}{t['strict_accuracy']:>8.3f}{ci:>18}"
              f"{t['majority_baseline']['accuracy']:>10.3f}")
    o, g = report["overall"], report["generation"]
    print(f"{'overall':<20}{o['n']:>6}{o['accuracy']:>10.3f}{o['strict_accuracy']:>8.3f}   macro {o['macro_accuracy']:.3f} "
          f"(majority baseline macro {o['macro_majority_baseline']:.3f})")
    print(f"generated {g['generated_tokens']} tokens in {g['seconds']} s ({g['tokens_per_second']} tok/s); "
          f"{g['replies_cut_at_max_new_tokens']} replies hit the length limit{_peak_memory_note(report)}")
    return 0


def _peak_memory_note(report: dict[str, Any]) -> str:
    """"; peak memory 9.1 GiB" from a report's environment, or "" where it was not recorded."""
    peak = report.get("environment", {}).get("peak_memory_bytes") if isinstance(report.get("environment"), dict) else None
    return f"; peak memory {peak / 2**30:.1f} GiB" if isinstance(peak, int) and peak > 0 else ""


def cmd_eval_gate(args: argparse.Namespace) -> int:
    from foundation_model.evaluation.gate import load_gate, render, run_gate

    gate = load_gate(args.gate)
    out = Path(args.out) if args.out else None
    if out is not None and out.exists() and not args.force:
        print(f"{out} exists; refusing to overwrite (add --force to replace it)", file=sys.stderr)
        return 1
    result = run_gate(gate)
    print(render(result), end="")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {out}")
    return 0 if result.passed else 1


def cmd_eval_replies(args: argparse.Namespace) -> int:
    import torch

    from foundation_model.architecture.cpu_math import math_environment
    from foundation_model.core.config import sha256_file
    from foundation_model.core.metadata import utc_now_iso
    from foundation_model.evaluation.reply_likelihood import load_conversations, reply_nll
    from foundation_model.runtime.inference import InferenceRuntime

    if args.threads:
        torch.set_num_threads(args.threads)
    runtime = InferenceRuntime.from_checkpoint(args.checkpoint, dtype=args.dtype, adapter=args.adapter,
                                               allow_large_allocation=args.allow_large_model)
    status = runtime.status()
    model = runtime.backend.model  # type: ignore[union-attr]
    started = time.monotonic()
    result = reply_nll(model, runtime.template, load_conversations(args.records))
    seconds = time.monotonic() - started
    report = {"report": "likelihood of recorded assistant replies (teacher forcing)", "created_at": utc_now_iso(),
              "model": {"name": status.model_name, "checkpoint": args.checkpoint, "adapter": runtime.adapter,
                        "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
                        "quantization": runtime.quantization},
              "records_file": {"path": args.records, "sha256": sha256_file(args.records)},
              "environment": math_environment(),
              "speed": {"seconds": round(seconds, 2),
                        "reply_tokens_per_second": round(int(result["reply_tokens"]) / max(seconds, 1e-9), 1)},
              **result}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"model: {status.model_name}: {result['records']} replies, {result['reply_tokens']} tokens, "
          f"NLL {result['nll_per_token']} nats/token (perplexity {result['perplexity']}); scored in "
          f"{seconds:.1f} s{_peak_memory_note(report)}")
    return 0


def cmd_eval_tasks(args: argparse.Namespace) -> int:
    import torch

    from foundation_model.architecture.model.language_model import FoundationLM
    from foundation_model.core.config import load_model_config
    from foundation_model.core.identity import served_model_id
    from foundation_model.evaluation.verified_tasks import evaluation_report
    from foundation_model.runtime.model_loader import load_checkpoint
    from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

    if bool(args.checkpoint) == bool(args.random_init):
        print("error: pass exactly one of --checkpoint or --random-init", file=sys.stderr)
        return 2
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.chat:
        return _eval_tasks_chat(args)
    if args.adapter:
        print("error: --adapter needs --chat (adapters are used with chat models)", file=sys.stderr)
        return 2
    if args.checkpoint:
        loaded = load_checkpoint(args.checkpoint, allow_large_allocation=args.allow_large_model)
        model, tokenizer = loaded.model, loaded.tokenizer or load_tokenizer("byte_level")
        label = {"name": served_model_id(model.config.name), "checkpoint": args.checkpoint,
                 "weights_status": loaded.metadata.status.value,
                 "weights_sha256": loaded.metadata.weights_sha256, "parameters": model.num_parameters()}
    else:
        model = FoundationLM(load_model_config(args.model_config), seed=args.init_seed)
        tokenizer = load_tokenizer("byte_level")
        label = {"name": served_model_id(model.config.name), "random_init": args.model_config,
                 "seed": args.init_seed, "weights_status": "random_init",
                 "parameters": model.num_parameters()}
    model.eval()
    report = evaluation_report(model, tokenizer, args.test, model_label=label, limit_per_task=args.limit_per_task,
                               batch_size=args.batch_size)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"model: {label}")
    print(f"{'task':<20}{'n':>6}{'accuracy':>10}{'95% CI':>18}{'majority':>10}")
    for task, t in report["tasks"].items():
        ci = f"[{t['ci95'][0]:.3f}, {t['ci95'][1]:.3f}]"
        print(f"{task:<20}{t['n']:>6}{t['accuracy']:>10.3f}{ci:>18}{t['majority_baseline']['accuracy']:>10.3f}")
    o = report["overall"]
    print(f"{'overall':<20}{o['n']:>6}{o['accuracy']:>10.3f}   macro {o['macro_accuracy']:.3f} "
          f"(majority baseline macro {o['macro_majority_baseline']:.3f})")
    return 0


# --------------------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------------------


def _model_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--checkpoint", help="local checkpoint directory")
    p.add_argument("--random-init", action="store_true", help="explicit random-weights development model (untrained)")
    p.add_argument("--model-config", default="debug", help="model profile for --random-init (default: debug)")
    p.add_argument("--tokenizer", default="byte_level")
    p.add_argument("--init-seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    _large_model_option(p)


def _large_model_option(p: argparse.ArgumentParser) -> None:
    from foundation_model.core.errors import ALLOW_LARGE_MODEL_HELP, ALLOW_LARGE_MODEL_OPTION

    p.add_argument(ALLOW_LARGE_MODEL_OPTION, action="store_true", help=ALLOW_LARGE_MODEL_HELP)


def build_parser() -> argparse.ArgumentParser:
    from foundation_model.training.cli import add_tokenizer_train_parser, add_train_parser

    parser = argparse.ArgumentParser(prog="fm", description="Toolkit for the Asble language models (no training without explicit owner approval).")
    parser.add_argument("--version", action="version", version=f"fm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="environment, flags and lock status").set_defaults(func=cmd_info)
    p = sub.add_parser("params", help="analytic parameter counts per model profile")
    p.add_argument("--model", action="append")
    p.set_defaults(func=cmd_params)

    p = sub.add_parser("tokenize", help="encode text")
    p.add_argument("text")
    p.add_argument("--tokenizer", default="byte_level")
    p.add_argument("--no-special", action="store_true")
    p.set_defaults(func=cmd_tokenize)
    p = sub.add_parser("detokenize", help="decode token IDs")
    p.add_argument("ids", nargs="+", type=int)
    p.add_argument("--tokenizer", default="byte_level")
    p.add_argument("--skip-special", action="store_true")
    p.set_defaults(func=cmd_detokenize)

    p = sub.add_parser("generate", help="generate text (random-weight output is labelled as such)")
    p.add_argument("prompt")
    _model_source_args(p)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--stop", action="append", default=[])
    p.add_argument("--seed", type=int)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--chat", action="store_true", help="wrap the prompt as a user chat message")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("chat", help="terminal chat with a local model (same as the 'asble' command; see fm chat --help)",
                       add_help=False)
    p.set_defaults(func=cmd_chat)
    p = sub.add_parser("serve", help="run the local API server")
    _model_source_args(p)
    p.add_argument("--config", help="server settings YAML (e.g. configs/serving/default.yaml)")
    p.add_argument("--host", help="bind address (default 127.0.0.1)")
    p.add_argument("--port", type=int)
    p.add_argument("--api-key-env", help="NAME of the env var holding the API key (default FM_API_KEY)")
    p.add_argument("--max-concurrent-requests", type=int)
    p.set_defaults(func=cmd_serve)

    add_train_parser(sub)

    tok = sub.add_parser("tokenizer", help="tokenizer commands")
    tsub = tok.add_subparsers(dest="tokenizer_command", required=True)
    p = tsub.add_parser("info")
    p.add_argument("--tokenizer", default="byte_level")
    p.set_defaults(func=cmd_tokenizer_info)
    add_tokenizer_train_parser(tsub)

    data = sub.add_parser("data", help="dataset manifests and preparation")
    dsub = data.add_subparsers(dest="data_command", required=True)
    p = dsub.add_parser("create-manifest", help="manifest skeleton for local files (not authorized)")
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--format", default="jsonl")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_data_create)
    p = dsub.add_parser("validate")
    p.add_argument("manifest")
    p.add_argument("--verify-hashes", action="store_true")
    p.set_defaults(func=cmd_data_validate)
    p = dsub.add_parser("card", help="a Markdown data card for a manifest: licence, provenance, review, counts read "
                                     "from the files, hash and personal-data checks (reads only; quotes no record)")
    p.add_argument("manifest")
    p.add_argument("--out", help="write the card to this file (default: print it)")
    p.add_argument("--force", action="store_true", help="with --out: replace an existing file")
    p.add_argument("--max-records", type=int, help="read at most this many records (default: all)")
    p.set_defaults(func=cmd_data_card)
    p = dsub.add_parser("prepare", help="filter/dedup/split/tokenize an AUTHORIZED manifest (needs --confirm)")
    p.add_argument("manifest")
    p.add_argument("--tokenizer", default="byte_level")
    p.add_argument("--out", required=True)
    p.add_argument("--max-records", type=int)
    p.add_argument("--eval-set", action="append", default=[], metavar="FILE",
                   help="evaluation set (.jsonl, .yaml, .txt) whose examples no record may contain (repeatable); "
                        "see fm data overlap")
    p.add_argument("--keep-contaminated", action="store_true",
                   help="count records that contain an evaluation example but keep them")
    p.add_argument("--confirm", action="store_true")
    p.set_defaults(func=cmd_data_prepare)
    p = dsub.add_parser("overlap", help="report which evaluation examples appear in training files (reads only; "
                                        "exit 1 if any do)")
    p.add_argument("train", nargs="+", help="training JSONL files (records with text or messages)")
    p.add_argument("--eval-set", action="append", required=True, metavar="FILE",
                   help="evaluation set: .jsonl (question, prompt, text or user turns), .yaml (question, prompt, "
                        "text and document fields, top-level lists), .txt (blank-line separated); repeatable")
    p.add_argument("--ngram", type=int, default=13, help="words per n-gram for long examples (default 13)")
    p.add_argument("--min-words", type=int, default=3,
                   help="shorter examples are too short to check; they are counted (default 3)")
    p.add_argument("--fail-share", type=float, default=0.5,
                   help="an example a training text does not contain whole counts as found when the text has this "
                        "share of its n-grams (default 0.5)")
    p.add_argument("--examples", type=int, default=3, help="matches to show per evaluation set (default 3)")
    p.add_argument("--out", help="also write the report to this new JSON file")
    p.set_defaults(func=cmd_data_overlap)
    p = dsub.add_parser("personal-data", help="list the records that look like they contain personal data (reads "
                                              "only; exit 1 if any do)")
    p.add_argument("manifest")
    p.add_argument("--max-records", type=int)
    p.add_argument("--examples", type=int, default=50, help="flagged record ids to list (default 50)")
    p.set_defaults(func=cmd_data_personal)
    p = dsub.add_parser("synth", help="generate the synthetic verifiable task dataset (local; never overwrites)")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--train-per-task", type=int, default=60000)
    p.add_argument("--validation-per-task", type=int, default=200)
    p.add_argument("--test-per-task", type=int, default=300)
    p.add_argument("--tasks", nargs="*", help="subset of task names (default: all)")
    p.set_defaults(func=cmd_data_synth)

    ev = sub.add_parser("eval", help="evaluation on local data")
    esub = ev.add_subparsers(dest="eval_command", required=True)
    p = esub.add_parser("tokenizer")
    p.add_argument("--tokenizer", default="byte_level")
    p.add_argument("--file", help="local .jsonl ({'text': ...}) or text file (blank-line separated)")
    p.add_argument("--max-docs", type=int, default=1000)
    p.set_defaults(func=cmd_eval_tokenizer)
    p = esub.add_parser("perplexity")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--max-docs", type=int, default=100)
    p.add_argument("--max-tokens-per-doc", type=int, default=4096)
    p.add_argument("--window", type=int)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out")
    p.set_defaults(func=cmd_eval_perplexity)
    p = esub.add_parser("tasks", help="verified-answer accuracy on synthetic tasks (greedy decoding)")
    p.add_argument("--chat", choices=["direct", "reasoning"],
                   help="ask each question as a chat turn (chat models): final answer only, or step by step")
    p.add_argument("--adapter", help="with --chat: a LoRA adapter directory to apply to the checkpoint")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], help="with --chat: weight dtype (default: as stored)")
    p.add_argument("--system", help="with --chat: system prompt (default: the Asble prompt from the checkpoint)")
    p.add_argument("--no-system", action="store_true", help="with --chat: no system prompt")
    p.add_argument("--max-new-tokens", type=int, help="with --chat: reply length limit")
    p.add_argument("--think", choices=["on", "off"],
                   help="with --chat, a model with a thinking switch: reason first or not (default: the model's own)")
    p.add_argument("--checkpoint", help="local checkpoint directory")
    p.add_argument("--random-init", action="store_true", help="evaluate an untrained model (baseline)")
    p.add_argument("--model-config", default="small")
    p.add_argument("--init-seed", type=int, default=1234)
    p.add_argument("--test", required=True, help="test.jsonl written by `fm data synth`")
    p.add_argument("--limit-per-task", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", help="write the full JSON report here")
    _large_model_option(p)
    p.set_defaults(func=cmd_eval_tasks)

    p = esub.add_parser("replies", help="likelihood of recorded assistant replies (drift check after fine-tuning)")
    p.add_argument("--checkpoint", required=True, help="local checkpoint directory (a chat model)")
    p.add_argument("--adapter", help="a LoRA adapter directory to apply to the checkpoint")
    p.add_argument("--records", required=True, help="JSONL conversations ending in an assistant reply")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], help="weight dtype (default: as stored)")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", help="write the full JSON report here")
    _large_model_option(p)
    p.set_defaults(func=cmd_eval_replies)
    p = esub.add_parser("gate", help="apply a release gate's rules to saved reports; exit 1 blocks the release "
                                     "(reads reports only; see configs/evaluation/gates)")
    p.add_argument("gate", help="gate file (YAML): checks, each a candidate and a baseline report and a rule")
    p.add_argument("--out", help="also write the verdict to this JSON file")
    p.add_argument("--force", action="store_true", help="with --out: replace an existing file")
    p.set_defaults(func=cmd_eval_gate)

    ck = sub.add_parser("checkpoint", help="checkpoint utilities")
    csub = ck.add_subparsers(dest="checkpoint_command", required=True)
    p = csub.add_parser("inspect")
    p.add_argument("directory")
    p.set_defaults(func=cmd_checkpoint_inspect)
    p = csub.add_parser("list", help="checkpoints of a run directory with roles (latest/best/original)")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_checkpoint_list)
    p = csub.add_parser("validate", help="integrity checks; exit code 1 when a problem is found")
    p.add_argument("path")
    p.set_defaults(func=cmd_checkpoint_validate)
    p = csub.add_parser("compare", help="config differences and per-tensor relative change")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_checkpoint_compare)
    p = csub.add_parser("export", help="inference-only copy into a NEW directory (never overwrites)")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"])
    p.set_defaults(func=cmd_checkpoint_export)
    p = csub.add_parser("merge-adapter", help="a NEW checkpoint with a trained LoRA adapter merged into a copy of "
                                               "the weights it was trained on (the base and the adapter are only read)")
    p.add_argument("base", help="the checkpoint the adapter was trained on")
    p.add_argument("adapter", help="the adapter directory")
    p.add_argument("dst", help="a new, empty directory for the merged copy")
    p.add_argument("--precision", choices=["bf16", "int8", "int4"], default="bf16",
                   help="how the merged linear layers are stored (int8 and int4 approximate them; default bf16)")
    _large_model_option(p)
    p.set_defaults(func=cmd_checkpoint_merge_adapter)

    md = sub.add_parser("model", help="the base model Asble runs on: pinned download, import and checks")
    msub = md.add_subparsers(dest="model_command", required=True)
    p = msub.add_parser("fetch-base", help="download (only with --i-approve-download) and import the pinned "
                                           "Qwen2.5-1.5B-Instruct into a NEW directory, then verify it")
    p.add_argument("--out", required=True, help="new or empty directory for the imported model, e.g. /opt/asble/model")
    p.add_argument("--download-dir", required=True, help="where the publisher's files are saved (downloads resume)")
    p.add_argument("--i-approve-download", action="store_true",
                   help="required: download about 3.1 GB from huggingface.co (without it, only the plan is shown)")
    p.add_argument("--remove-download", action="store_true", help="delete the downloaded files after a verified import")
    p.set_defaults(func=cmd_model_fetch_base)
    p = msub.add_parser("verify-base", help="check that a directory holds exactly the pinned base model "
                                            "(exit code 1 when it does not)")
    p.add_argument("directory")
    p.add_argument("--no-hash", action="store_true", help="compare the recorded hashes only; do not re-hash the weights")
    p.set_defaults(func=cmd_model_verify_base)
    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw[:1] == ["chat"]:  # `fm chat ...` is the `asble` program; it parses its own options
        from foundation_model.chat_cli import main as chat_main

        return chat_main(raw[1:])
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:  # output piped into e.g. `head`, which closed early
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except Exception as exc:  # concise error for CLI users
        from foundation_model.core.errors import FoundationModelError, large_model_hint

        if isinstance(exc, FoundationModelError):
            text = large_model_hint(exc) if hasattr(args, "allow_large_model") else str(exc)
            print(f"error: {text}", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
