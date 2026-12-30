"""``asble``: chat with a local Asble model in the terminal.

The model runs on this computer's CPU with this project's own inference engine; nothing is
sent to any other service.  The program only displays text: it never executes anything a
model writes (tool calls are shown, not run).

Model selection, first match wins: ``--model DIR``, ``$ASBLE_MODEL``, the installers' model
folder (``/opt/asble/model``; on Windows ``%LOCALAPPDATA%\\Asble\\model``),
``./artifacts/models/qwen2.5-1.5b-instruct``.  A LoRA adapter fine-tuned on that model is
applied from ``--adapter DIR``, ``$ASBLE_ADAPTER`` or the installers' adapter folder
(``/opt/asble/adapter``; on Windows ``%LOCALAPPDATA%\\Asble\\adapter``); ``--no-adapter``
turns it off, and an adapter made for different base weights is refused.

Chat-tuned models (ChatML vocabularies, such as an imported Qwen2.5-Instruct) get a
multi-turn conversation.  This project's own synthetic-task models were never trained to
chat; for them the program asks single ``Q: ... A:`` questions and says so.  A model with
random (untrained) weights is labelled as such before every answer.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO


def install_home() -> str:
    """Where install.sh / install.ps1 put the model and the adapter on this platform."""
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return os.path.join(os.environ["LOCALAPPDATA"], "Asble")
    return "/opt/asble"


DEFAULT_LOCATIONS = (os.path.join(install_home(), "model"), "artifacts/models/qwen2.5-1.5b-instruct")
DEFAULT_ADAPTER_LOCATIONS = (os.path.join(install_home(), "adapter"),)
HELP = """commands:
  /help            this text
  /reset           forget the conversation so far
  /system TEXT     replace the system prompt (and reset the conversation)
  /info            where the model's weights come from
  /exit            quit (also Ctrl-D)
Paste multi-line text between two lines containing only three double quotes.
Ctrl-C stops an answer that is being written."""


def resolve_model_dir(explicit: str | None) -> Path | None:
    candidates = [explicit] if explicit else [os.environ.get("ASBLE_MODEL"), *DEFAULT_LOCATIONS]
    for candidate in candidates:
        if candidate and (Path(candidate).expanduser() / "metadata.json").is_file():
            return Path(candidate).expanduser()
    return None


def resolve_adapter_dir(explicit: str | None, disabled: bool) -> Path | None:
    from foundation_model.adapters.lora import is_adapter_directory

    if disabled:
        return None
    if explicit:
        return Path(explicit).expanduser()  # an explicit adapter that is missing is an error, reported on load
    for candidate in (os.environ.get("ASBLE_ADAPTER"), *DEFAULT_ADAPTER_LOCATIONS):
        if candidate and is_adapter_directory(Path(candidate).expanduser()):
            return Path(candidate).expanduser()
    return None


def describe_origin(meta: Any, adapter: dict[str, Any] | None = None) -> list[str]:
    """Human-readable lines on where a checkpoint's weights (and its adapter) come from."""
    from foundation_model.adapters.merge import MERGED_PROVENANCE, merged_description

    training = meta.training if isinstance(meta.training, dict) else {}
    status = meta.status.value
    provenance = training.get("provenance")
    if provenance == MERGED_PROVENANCE:
        if training.get("source_repo"):
            rev = str(training.get("source_revision", ""))[:12]
            lines = [f"Weights: {training.get('source_repo')} (revision {rev}), trained by "
                     f"{training.get('trained_by')}, {training.get('license')} licence."]
        elif status == "trained":
            lines = ["Weights: a checkpoint trained by this project."]
        else:
            lines = [f"Weights status: {status} (not a trained assistant)."]
        lines.append(f"Fine-tuned by this project: {merged_description(training)}.")
        lines.append("It runs in Asble's own engine on this computer's CPU and sends nothing anywhere.")
    elif provenance == "imported":
        rev = str(training.get("source_revision", ""))[:12]
        lines = [f"Weights: {training.get('source_repo')} (revision {rev}), trained by {training.get('trained_by')}, "
                 f"{training.get('license')} licence.",
                 "Imported unchanged into Asble's own engine; it runs on this computer's CPU and sends nothing anywhere."]
    elif status == "trained":
        lines = ["Weights: trained by this project (see the checkpoint's training record)."]
    else:
        lines = [f"Weights status: {status} (not a trained assistant)."]
    if adapter is not None:
        record = adapter.get("training") or {}
        if adapter.get("trained"):
            lines.append(f"Fine-tuned by this project: LoRA adapter {adapter.get('name')} "
                         f"(run {record.get('run_id')}, {record.get('step')} steps, {record.get('tokens_seen')} training tokens).")
        else:
            lines.append(f"LoRA adapter {adapter.get('name')} is untrained (no effect on the answers).")
    return lines


def _read_message(stream: TextIO, out: TextIO) -> str | None:
    out.write("\nyou> ")
    out.flush()
    line = stream.readline()
    if not line:
        return None
    if line.strip() == '"""':
        lines = []
        while True:
            more = stream.readline()
            if not more or more.strip() == '"""':
                break
            lines.append(more.rstrip("\n"))
        return "\n".join(lines)
    return line.rstrip("\n")


def run_chat(args: argparse.Namespace, stdin: TextIO = sys.stdin, out: TextIO = sys.stdout) -> int:
    import torch

    from foundation_model.conversation.messages import Message
    from foundation_model.core.errors import FoundationModelError
    from foundation_model.core.identity import system_prompt
    from foundation_model.data.synthetic import eval_prompt
    from foundation_model.generation.config import GenerationConfig
    from foundation_model.runtime.inference import InferenceRuntime
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    model_dir = resolve_model_dir(args.model)
    if model_dir is None:
        print("No model found. Pass --model DIR or set ASBLE_MODEL to a checkpoint directory "
              f"(looked in: {', '.join(DEFAULT_LOCATIONS)}).", file=sys.stderr)
        return 2
    _config, meta = read_checkpoint_metadata(model_dir)
    adapter_dir = resolve_adapter_dir(args.adapter, args.no_adapter)
    threads = args.threads or os.cpu_count() or 1
    torch.set_num_threads(threads)
    started = time.perf_counter()
    print(f"Loading {model_dir}" + (f" with adapter {adapter_dir}" if adapter_dir else "") + " ...", file=out, flush=True)
    try:
        runtime = InferenceRuntime.from_checkpoint(model_dir, dtype=args.dtype, adapter=adapter_dir)
    except FoundationModelError as exc:
        print(f"Could not load the model: {exc}", file=sys.stderr)
        return 2
    runtime.max_seq_len = min(args.context, runtime.max_seq_len or args.context)
    status = runtime.status()
    chat_mode = getattr(runtime.template, "format_name", None) == "chatml"
    print(f"\nAsble terminal chat - model {status.model_name} (loaded in {time.perf_counter() - started:.0f} s, "
          f"{threads} CPU threads)", file=out)
    for line in describe_origin(meta, runtime.adapter):
        print(line, file=out)
    if not status.weights_trained:
        print(f"WARNING: {status.warning}", file=out)
    if chat_mode:
        print("A small model: it makes mistakes, so check anything important.", file=out)
    else:
        print("This model was trained only on synthetic question-answer tasks (arithmetic, sorting, ...), not to chat;\n"
              "each line you type is asked as a single 'Q: ... A:' question.", file=out)
    print("Type /help for commands, /exit to quit.", file=out)

    training = meta.training if isinstance(meta.training, dict) else {}
    default_system = args.system if args.system is not None else system_prompt(
        training.get("source_repo"), training.get("trained_by")) if chat_mode else ""
    system = "" if args.no_system else default_system
    history: list[Message] = []
    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens, do_sample=not args.greedy, temperature=args.temperature,
        top_p=args.top_p, top_k=args.top_k, repetition_penalty=args.repetition_penalty, seed=args.seed,
        max_time_seconds=args.max_seconds)
    while True:
        try:
            text = _read_message(stdin, out)
        except KeyboardInterrupt:
            print("", file=out)
            continue
        if text is None or text.strip() in ("/exit", "/quit"):
            print("bye", file=out)
            return 0
        command = text.strip()
        if not command:
            continue
        if command == "/help":
            print(HELP, file=out)
            continue
        if command == "/reset":
            history.clear()
            print("(conversation cleared)", file=out)
            continue
        if command.startswith("/system"):
            system = command[len("/system"):].strip()
            history.clear()
            print("(system prompt replaced; conversation cleared)", file=out)
            continue
        if command == "/info":
            for line in describe_origin(meta, runtime.adapter):
                print(line, file=out)
            print(f"System prompt: {system or '(none)'}", file=out)
            continue

        out.write("asble> ")
        out.flush()
        answer: list[str] = []
        tokens = 0
        t0 = time.perf_counter()
        try:
            if chat_mode:
                messages = ([Message("system", system)] if system else []) + history + [Message("user", text)]
                chunks = runtime.stream_chat(messages, config)
            else:
                # the exact prompt format the synthetic-task models were trained and evaluated with
                tok = runtime.tokenizer
                ids = [tok.eos_id, *tok.encode(eval_prompt(text), add_bos=False)]
                chunks = runtime.stream_token_ids(ids, config.updated(do_sample=False, stop_sequences=["\n"]))
            for chunk in chunks:
                out.write(chunk.text)
                out.flush()
                answer.append(chunk.text)
                tokens = chunk.completion_tokens or tokens
        except KeyboardInterrupt:
            out.write(" [stopped]")
        except FoundationModelError as exc:  # e.g. a message longer than the context window
            out.write(f"\n[error: {exc}]\n")
            continue
        elapsed = time.perf_counter() - t0
        out.write("\n")
        if args.stats and tokens:
            print(f"   ({tokens} tokens in {elapsed:.1f} s, {tokens / max(elapsed, 1e-9):.1f} tokens/s)", file=out)
        if not status.weights_trained:
            print(f"   [{status.warning}]", file=out)
        if chat_mode:
            history += [Message("user", text), Message("assistant", "".join(answer).strip())]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="asble", description="Chat with a local Asble model in the terminal (runs offline, on the CPU).")
    p.add_argument("--model", help=f"checkpoint directory (default: $ASBLE_MODEL, then {DEFAULT_LOCATIONS[0]})")
    p.add_argument("--adapter", help=f"LoRA adapter directory (default: $ASBLE_ADAPTER, then {DEFAULT_ADAPTER_LOCATIONS[0]} if present)")
    p.add_argument("--no-adapter", action="store_true", help="use the model without any adapter")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (default: all cores)")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="weight precision in memory")
    p.add_argument("--context", type=int, default=4096, help="maximum conversation length in tokens (default 4096)")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--greedy", action="store_true", help="always pick the most likely token (deterministic)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=600.0, help="time limit for one answer")
    p.add_argument("--system", default=None, help="system prompt (default: an honest description of the model)")
    p.add_argument("--no-system", action="store_true", help="send no system prompt")
    p.add_argument("--stats", action="store_true", help="print tokens per second after each answer")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_chat(args)
    except KeyboardInterrupt:
        print("\nbye")
        return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
