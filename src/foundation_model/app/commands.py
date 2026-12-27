"""The ``asble`` commands other than chat: models, pull, rm, info, default, doctor, bench."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
import time
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from foundation_model.app.catalog import (
    CATALOG,
    PRECISIONS,
    CatalogError,
    CatalogModel,
    PinnedAdapter,
    find,
    of_kind,
    resolve,
)
from foundation_model.app.pull import PullPlan, plan_pull, pull
from foundation_model.app.store import InstalledModel, Store
from foundation_model.app.system import (
    DEFAULT_CONTEXT,
    LOW_DISK_SHARE,
    Machine,
    choose_precision,
    disk_space,
    fit,
    low_disk,
    machine,
    memory_needed,
    needs_swap,
)

__all__ = ["bench", "bench_history", "doctor", "download_adapter", "info", "measure", "model_pairs", "offer_adapter",
           "offer_pull", "remove", "set_default", "show_models", "show_plan"]

KIND_TITLES = (("chat", "Chat"), ("code", "Coding"), ("reasoning", "Reasoning: thinks step by step before it answers"))


def gb(count: float) -> str:
    return f"{count / 1e9:.1f} GB" if count >= 1e8 else f"{count / 1e6:.0f} MB"


def _publisher(model: CatalogModel) -> str:
    return model.publisher.split(" (")[0]


# ---------------------------------------------------------------------------------- models
def show_models(screen: Any, store: Store, *, host: Machine | None = None) -> None:
    host = host or machine()
    installed = {m.name: m for m in store.installed()}
    default = store.default_model()
    fancy = bool(screen.rich)
    marks = {"yes": "✓" if fancy else "yes", "tight": "tight", "no": "✗" if fancy else "no", "unknown": "?"}
    styles = [None, "asble.accent", None, "asble.dim", None, None, None, None, "asble.dim"] if fancy else None
    for kind, title in KIND_TITLES:
        rows = []
        for model in of_kind([kind]):
            copy = installed.get(model.name)
            precision = copy.precision if copy else (choose_precision(model, host) or "int4")
            mark = ("●" if fancy else "*") if model.name == default else (("✓" if fancy else "+") if copy else "")
            verdict = fit(model, precision, host)
            fits: Any = marks[verdict]
            if fancy:
                from rich.text import Text

                fits = Text(fits, style={"yes": "asble.ok", "tight": "asble.warn", "no": "asble.err"}.get(verdict, ""))
            rows.append([mark, ", ".join(model.aliases), model.name, _publisher(model), f"{model.parameters / 1e9:.1f} B",
                         gb(model.download_bytes), f"{gb(memory_needed(model, precision))} {precision}", fits,
                         model.license])
        kwargs = {"styles": styles} if fancy else {}
        screen.table(title, ["", "alias", "name", "by", "size", "download", "memory", "fits", "licence"], rows,
                     **kwargs)
    default_mark, installed_mark = ("●", "✓") if fancy else ("*", "+")
    screen.note(f"{default_mark} default · {installed_mark} installed · memory: estimated for a {DEFAULT_CONTEXT:,}-token "
                f"conversation at the precision shown; this computer has {host.memory_available / 1e9:.1f} GB free.")
    screen.note("Download one: asble pull NAME · chat with one: asble -NAME (for example asble -big)")


# ---------------------------------------------------------------------------------- details
def model_pairs(entry: CatalogModel | None, *, path: Path | None = None, training: dict[str, Any] | None = None,
                precision: str | None = None, weights_bytes: int | None = None) -> list[tuple[str, str]]:
    training = training or {}
    pairs: list[tuple[str, str]] = []
    if entry is not None:
        pairs += [("model", f"{entry.title}" + (f"  (alias: {', '.join(entry.aliases)})" if entry.aliases else "")),
                  ("trained by", entry.trained_by),
                  ("licence", f"{entry.license} · {entry.license_url}" + (f"\n{entry.license_note}" if entry.license_note else "")),
                  ("source", f"{entry.url} at revision {entry.revision[:12]}"),
                  ("size", f"{entry.parameters / 1e9:.2f} billion parameters · up to {entry.context:,} tokens of context"),
                  ("good for", entry.summary)]
        thinking = {"none": "answers directly", "hybrid": "can think step by step first (/think on|off)",
                    "always": "always thinks step by step first"}[entry.thinking]
        pairs.append(("style", thinking))
        sampling = ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in entry.sampling.items())
        pairs.append(("sampling", f"{sampling} (the publisher's recommendation)"))
    else:
        pairs += [("weights", str(training.get("source_repo") or "this project's own checkpoint")),
                  ("trained by", str(training.get("trained_by") or "unknown")),
                  ("licence", str(training.get("license") or "unknown"))]
        if training.get("source_revision"):
            pairs.append(("revision", str(training["source_revision"])[:12]))
    if path is not None:
        stored = f"{path}"
        if precision:
            stored += f" · {precision}"
        if weights_bytes:
            stored += f" · {gb(weights_bytes)}"
        pairs.append(("stored at", stored))
    return pairs


def info(screen: Any, store: Store, name: str) -> int:
    try:
        entry = resolve(name)
    except CatalogError as exc:
        copy = store.get(name)
        if copy is None:
            screen.error(str(exc))
            return 2
        screen.panel(copy.name, model_pairs(None, path=copy.path, precision=copy.precision,
                                            weights_bytes=copy.weights_bytes))
        return 0
    copy = store.get(entry.name)
    pairs = model_pairs(entry, path=copy.path if copy else None, precision=copy.precision if copy else None,
                        weights_bytes=copy.weights_bytes if copy else None)
    if copy is None:
        pairs.append(("installed", f"no · asble pull {entry.aliases[0] if entry.aliases else entry.name}"))
    host = machine()
    memory = " · ".join(f"{p} {gb(memory_needed(entry, p))} ({fit(entry, p, host)})" for p in PRECISIONS)
    pairs.append(("memory to chat", memory + f"  ·  {gb(host.memory_available)} free now"))
    files = [f"{f.name}  {gb(f.size)}  sha256 {f.sha256[:16]}..." for f in entry.files]
    pairs.append(("files", "\n".join(files)))
    if entry.adapter is not None:
        from foundation_model.app.adapter import adapter_state, installed_copy

        adapter = entry.adapter
        where = installed_copy(store, adapter)
        if copy is not None:
            state = adapter_state(store, copy)
            status = {"installed": f"installed ({state.path}); asble --no-adapter answers without it"
                                   + (f"; this {copy.precision} copy runs it on approximated weights (measured on bf16)"
                                      if copy.precision != "bf16" else ""),
                      "other-weights": "not usable: these weights are not the ones it was trained on",
                      "other": f"not installed: a different adapter is in {state.path}",
                      }.get(state.status, f"not installed · asble pull {entry.aliases[0] if entry.aliases else entry.name}")
        else:
            status = f"installed ({where})" if where else "installed with the bf16 model by asble pull"
        pairs.append(("adapter", f"{adapter.title} · {adapter.license} · fine-tuned by {adapter.trained_by}\n"
                                 f"{adapter.summary} ({adapter.report})\n"
                                 f"{adapter.url} (commit {adapter.commit[:12]}), {gb(adapter.download_bytes)}\n"
                                 f"{status}"))
    screen.panel(f"{entry.name}", pairs, notes=[
        "Every file is pinned to this revision and checked against its SHA-256 when it is downloaded.",
        "The weights are converted to Asble's own format and run by Asble's own engine on this computer."])
    return 0


# ---------------------------------------------------------------------------------- pull
def show_plan(screen: Any, plan: PullPlan, *, chosen_automatically: bool, mirror: str | None = None,
              adapter: PinnedAdapter | None = None) -> None:
    model = plan.model
    remaining, total = plan.download_bytes, model.download_bytes
    download = gb(total) if remaining >= total else f"{gb(remaining)} left of {gb(total)} (resuming)"
    stored = f"{plan.precision} · {gb(model.weights_bytes[plan.precision])}"
    if chosen_automatically and plan.precision != "bf16":
        stored += f" (full precision, bf16, would need {gb(memory_needed(model, 'bf16'))} of memory)"
    pairs = [("model", f"{model.title}" + (f"  ({', '.join(model.aliases)})" if model.aliases else "")),
             ("trained by", model.trained_by),
             ("licence", f"{model.license} · {model.license_url}" + (f"\n{model.license_note}" if model.license_note else "")),
             ("from", f"{model.url} (revision {model.revision[:12]})" + (f"\nthrough the mirror {mirror}" if mirror else "")),
             ("download", f"{download} in {len(model.files)} files, each checked against its SHA-256"),
             ("stored as", stored),
             ("memory", f"about {gb(plan.memory_needed)} to chat; {gb(plan.memory_available)} free now")]
    for path, needed, free in plan.disk:
        pairs.append(("disk", f"{gb(needed)} needed under {path}, {gb(free)} free"))
    if adapter is not None:
        pairs.append(("and its adapter", f"{adapter.title}: {gb(adapter.download_bytes)} from github.com, "
                                         f"{adapter.license}, fine-tuned by {adapter.trained_by}\n"
                                         f"{adapter.summary} ({adapter.report})"))
    notes = ["The raw download is deleted after conversion unless you pass --keep-download."]
    if adapter is not None:
        notes.append("The chat applies the adapter to this model; asble --no-adapter answers without it, and "
                     "asble pull --no-adapter does not download it.")
    if plan.precision == "int4":
        notes.append("int4 stores weights in 4 bits: it fits in less memory but answers measurably less well than bf16.")
    screen.panel(f"Download {model.name}", pairs, notes=notes)


def offer_pull(screen: Any, store: Store, model: CatalogModel, *, precision: str = "auto", assume_yes: bool = False,
               keep_download: bool = False, with_adapter: bool = True) -> InstalledModel | None:
    """Show what downloading ``model`` involves, ask, then download, verify and convert it, and
    the adapter this project published for it (unless ``with_adapter`` is False)."""
    from foundation_model.app.adapter import adapter_for, installed_copy
    from foundation_model.app.catalog import HF, hf_endpoint
    from foundation_model.interop.base_model import FetchError

    try:
        endpoint = hf_endpoint()
    except CatalogError as exc:
        screen.error(str(exc))
        return None
    plan = plan_pull(store, model, precision)
    if plan.already_installed is not None:
        screen.note(f"{model.name} is already installed ({plan.already_installed.precision}, "
                    f"{plan.already_installed.path}).")
        if with_adapter:
            offer_adapter(screen, store, plan.already_installed, assume_yes=assume_yes)
        return plan.already_installed
    adapter = adapter_for(model, plan.precision) if with_adapter else None
    if adapter is not None and installed_copy(store, adapter) is not None:
        adapter = None  # already there (for example, kept when the model was removed)
    show_plan(screen, plan, chosen_automatically=precision == "auto", mirror=None if endpoint == HF else endpoint,
              adapter=adapter)
    problems = plan.problems()
    if problems:
        for problem in problems:
            screen.error(problem)
        return None
    if plan.memory_fit == "no":
        screen.warn(f"{model.name} needs about {gb(plan.memory_needed)} of memory and {gb(plan.memory_available)} is free "
                    "now: it may not load on this computer.")
    elif plan.memory_fit == "tight":
        smaller = {"bf16": "int8", "int8": "int4"}.get(plan.precision)
        hint = f", or download a smaller copy with --precision {smaller}" if smaller else ""
        screen.warn(f"{model.name} needs about {gb(plan.memory_needed)} of the {gb(plan.memory_available)} free now: "
                    f"close other programs before chatting with it{hint}.")
    if not assume_yes:
        if not screen.interactive:
            screen.error("Not downloading without a yes: run it in a terminal, or add --yes.")
            return None
        host = urllib.parse.urlparse(endpoint).hostname
        total = plan.download_bytes + (adapter.download_bytes if adapter is not None else 0)
        hosts = f"{host} and github.com" if adapter is not None else host
        if not screen.confirm(f"Download {gb(total)} from {hosts}?"):
            screen.note("Nothing was downloaded.")
            return None
    started = time.monotonic()
    try:
        with screen.pull_progress(model.download_bytes) as on_event:
            installed = pull(plan, approved=True, keep_download=keep_download, on_event=on_event)
    except KeyboardInterrupt:
        screen.warn(f"Stopped. What was downloaded is kept: `asble pull {model.name}` resumes.")
        return None
    except (FetchError, OSError) as exc:
        screen.error(f"Could not install {model.name}: {exc}")
        return None
    seconds = time.monotonic() - started
    screen.ok(f"Installed {model.name} ({installed.precision}, {gb(installed.weights_bytes)}) in {seconds / 60:.1f} min "
              f"at {installed.path}")
    if store.load_settings().get("default_model") is None and len(store.installed()) == 1:
        store.set_default(model.name)
        screen.note(f"{model.name} is now the default: plain `asble` starts it.")
    if adapter is not None:
        download_adapter(screen, store, adapter)
    return installed


def download_adapter(screen: Any, store: Store, adapter: PinnedAdapter) -> bool:
    """Download and verify ``adapter`` (the user already said yes); a failure leaves the model usable."""
    from foundation_model.app.adapter import install_adapter
    from foundation_model.interop.base_model import FetchError

    try:
        with screen.pull_progress(adapter.download_bytes) as on_event:
            path = install_adapter(store, adapter, approved=True, on_event=on_event)
    except KeyboardInterrupt:
        screen.warn("Stopped. The model works without the adapter; `asble pull` again resumes the adapter.")
        return False
    except (FetchError, OSError) as exc:
        screen.warn(f"The adapter was not installed ({exc}). The model works without it; `asble pull` again "
                    "tries once more.")
        return False
    screen.ok(f"Installed {adapter.title} at {path}: the chat applies it (asble --no-adapter answers without it).")
    return True


def offer_adapter(screen: Any, store: Store, installed: InstalledModel, *, assume_yes: bool = False) -> bool:
    """For an installed model: offer the adapter this project published for it, if it is missing."""
    from foundation_model.app.adapter import adapter_state

    state = adapter_state(store, installed)
    adapter = state.adapter
    if adapter is None:
        return False
    if state.status == "installed":
        screen.note(f"{adapter.title} is installed too ({state.path}); asble --no-adapter answers without it.")
        return True
    if state.status == "other-weights":
        screen.note(f"{adapter.title} was trained on other weights than these; it is not used with them.")
        return False
    if state.status == "other":
        screen.note(f"A different adapter is in {state.path}; it was left as it is.")
        return False
    screen.line(f"{adapter.title}, fine-tuned by {adapter.trained_by} on this model, is not installed: "
                f"{gb(adapter.download_bytes)} from github.com, {adapter.license}.")
    screen.note(f"{adapter.summary} ({adapter.report})")
    if not assume_yes:
        if not screen.interactive:
            screen.note("Add it with: asble pull " + (installed.catalog.aliases[0] if installed.catalog and
                                                      installed.catalog.aliases else installed.name) + " --yes")
            return False
        if not screen.confirm(f"Download the adapter ({gb(adapter.download_bytes)} from github.com)?"):
            screen.note("Not downloaded: the model answers without it.")
            return False
    return download_adapter(screen, store, adapter)


def remove(screen: Any, store: Store, name: str, *, assume_yes: bool = False) -> int:
    copy = store.get(name)
    if copy is None:
        screen.error(f"{name} is not installed (asble models lists what is).")
        return 2
    if copy.shared:
        screen.error(f"{copy.name} was installed for everyone in {copy.path.parent}; remove it as its owner "
                     f"(for example: sudo asble rm {copy.name}).")
        return 2
    question = f"Delete {copy.name} ({gb(copy.weights_bytes)}) at {copy.path}?"
    if not assume_yes and not screen.confirm(question):
        screen.note("Nothing was deleted.")
        return 1
    store.remove(copy)
    _record(screen, store, "rm", model=copy.name, precision=copy.precision)
    screen.ok(f"Deleted {copy.name}.")
    return 0


def set_default(screen: Any, store: Store, name: str) -> int:
    copy = store.get(name)
    if copy is None:
        screen.error(f"{name} is not installed; download it first with asble pull {name}.")
        return 2
    store.set_default(copy.name)
    _record(screen, store, "default", model=copy.name)
    screen.ok(f"Plain `asble` now starts {copy.name}.")
    return 0


def _record(screen: Any, store: Store, action: str, **fields: Any) -> None:
    """Record a change in the server's audit log when this home runs a server (see ``record_change``)."""
    from foundation_model.app.groups import record_change
    from foundation_model.services.paths import Home

    record_change(Home.of(store), action, warn=screen.warn, **fields)


# ---------------------------------------------------------------------------------- doctor
def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def doctor(screen: Any, store: Store) -> int:
    host = machine()
    import torch

    from foundation_model.architecture.cpu_math import describe_bf16_math, native_bf16_math

    try:
        bf16_math, blocks = describe_bf16_math(), not native_bf16_math()
    except ValueError as exc:  # an FM_BF16_MATH value that means nothing
        bf16_math, blocks = str(exc), False

    pairs = [("system", f"{host.system} · Python {platform.python_version()} · PyTorch {torch.__version__}"),
             ("processor", f"{host.cpu} · {host.cores} threads" + (f" · {', '.join(host.features)}" if host.features else "")),
             ("bf16 math", bf16_math),
             ("memory", f"{host.memory_total / 1e9:.1f} GB, {host.memory_available / 1e9:.1f} GB free"),
             ("swap", f"{gb(host.swap_total)}, {gb(host.swap_free)} free" if host.swap_total else "none")]
    try:
        disk_total, disk_left = disk_space(store.home)
    except OSError:
        disk_total = disk_left = 0
    low_space = low_disk(disk_total, disk_left)
    pairs.append(("models folder", f"{store.home} · {gb(disk_left)} free of {gb(disk_total)} on its disk"
                                   + (" (low)" if low_space else "")))
    extras = [(name, _version(name)) for name in ("rich", "prompt_toolkit", "tokenizers")]
    pairs.append(("interface", ", ".join(f"{n} {v}" if v else f"{n} missing" for n, v in extras)))
    installed = store.installed()
    memory_notes = _memory_notes(installed, host)
    if installed:
        lines = [f"{m.name}: {m.precision}, {gb(m.weights_bytes)} · {verdict}" + (" (installer's folder)" if m.legacy
                                                                               else "")
                 for m, verdict in zip(installed, memory_notes.verdicts, strict=True)]
        pairs.append(("installed", "\n".join(lines)))
    else:
        pairs.append(("installed", "none yet · asble pull medium"))
    fitting = [m for m in CATALOG if choose_precision(m, host) is not None]
    pairs.append(("fits here", f"{len(fitting)} of {len(CATALOG)} catalog models "
                               f"(largest: {max(fitting, key=lambda m: m.parameters).name if fitting else 'none'})"))
    notes = []
    if any(v is None for n, v in extras if n in ("rich", "prompt_toolkit")):
        notes.append("Install the terminal interface with: pip install 'foundation-model[cli]' "
                     "(the plain interface works without it).")
    if _version("tokenizers") is None:
        notes.append("The tokenizers package is missing; imported models need it.")
    if blocks:
        notes.append("bf16 models read prompts here in float32 blocks, which is faster on this CPU. An int8 copy "
                     "may also write faster than bf16 here: asble bench shows the speed of each copy.")
    notes += memory_notes.notes
    if low_space:
        notes.append(f"Only {disk_left / disk_total:.0%} of the disk with the models folder is free ({gb(disk_left)} "
                     f"of {gb(disk_total)}): below {LOW_DISK_SHARE:.0%}, downloads, updates, backups and logs can "
                     "fail. asble storage status shows what asble keeps there; asble storage clean removes what "
                     "interrupted downloads left, and asble rm NAME a model.")
    screen.panel("asble doctor", pairs, notes=notes)
    return 0


@dataclass
class MemoryNotes:
    verdicts: list[str]  # one per installed model: what it needs, and whether it fits the memory free now
    notes: list[str]


def _memory_notes(installed: Sequence[InstalledModel], host: Machine) -> MemoryNotes:
    """Each installed model against the memory free now, by the estimate (and the share of the free
    memory) the server loads models by; a model that would fit only by using swap is named."""
    from foundation_model.services.manager import LOAD_LIMIT, model_memory_needed
    from foundation_model.services.monitor import ROOMY

    free, verdicts, notes = host.memory_available, list[str](), list[str]()
    tight = False
    for model in installed:
        needed = model_memory_needed(model, DEFAULT_CONTEXT)
        smaller = {"bf16": "int8", "int8": "int4"}.get(model.precision)
        hint = (f"use a smaller copy: asble pull {model.name} --precision {smaller}" if smaller
                else "use a smaller model")
        if free <= 0:
            verdicts.append(f"needs about {gb(needed)}")
        elif needed <= free * ROOMY:
            verdicts.append(f"needs about {gb(needed)}: fits")
        elif needed <= free * LOAD_LIMIT:
            verdicts.append(f"needs about {gb(needed)}: tight")
            tight = True
        elif needs_swap(needed, host, LOAD_LIMIT):
            verdicts.append(f"needs about {gb(needed)}: only with swap")
            notes.append(f"{model.name} ({model.precision}) needs about {gb(needed)} and {gb(free)} of memory is free: "
                         f"it would run only by using swap ({gb(host.swap_free)} free), and its answers would crawl. "
                         f"The server does not load it. Close other programs first, or {hint}.")
        else:
            verdicts.append(f"needs about {gb(needed)}: too big now")
            notes.append(f"{model.name} ({model.precision}) needs about {gb(needed)} and {gb(free)} of memory is free "
                         f"now: close other programs before chatting with it, or {hint}.")
            tight = True
    if tight and host.swap_total == 0 and free > 0:
        notes.append("There is no swap here: if memory runs out while a model answers, the system ends a program (the "
                     "out-of-memory killer) instead of slowing down. While a model fits only tightly, keep other "
                     "programs small.")
    return MemoryNotes(verdicts, notes)


# ---------------------------------------------------------------------------------- bench
BENCH_TEXT = ("The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
              "How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow. ")


def measure(screen: Any, app_open: Any, *, prompt_tokens: int = 512, new_tokens: int = 64) -> dict[str, Any]:
    """Reading and writing speed of the loaded model on this computer, measured now (greedy, no stop)."""
    from foundation_model.generation.config import GenerationConfig

    runtime = app_open.model.runtime
    tokenizer = runtime.tokenizer
    ids = (tokenizer.encode(BENCH_TEXT * (prompt_tokens // 8 + 1)))[:prompt_tokens]
    config = GenerationConfig(max_new_tokens=new_tokens, do_sample=False, stop_on_eos=False)
    marks: dict[str, float] = {}
    with screen.status(f"Measuring {app_open.model.label}: reading {len(ids)} tokens, writing {new_tokens} ..."):
        started = time.monotonic()
        written = 0
        for chunk in runtime.stream_prepared(ids, config, on_prefill=lambda d, t: marks.setdefault("read", time.monotonic())
                                             if d >= t else None):
            written = chunk.completion_tokens or written
        ended = time.monotonic()
    read_at = marks.get("read", ended)
    from foundation_model.app.system import estimated_memory
    from foundation_model.core.device import peak_memory_bytes

    model = app_open.model
    return {"peak_memory_bytes": peak_memory_bytes(),
            # what the server would expect this model to need for a conversation of this length
            "estimated_memory_bytes": estimated_memory(model.entry, model.precision, model.weights_bytes,
                                                       len(ids) + new_tokens),
            "prompt_tokens": len(ids), "new_tokens": new_tokens, "written_tokens": written,
            "reading_seconds": round(read_at - started, 4), "writing_seconds": round(ended - read_at, 4),
            "reading_tokens_per_second": round(len(ids) / max(read_at - started, 1e-9), 2),
            "writing_tokens_per_second": round(written / max(ended - read_at, 1e-9), 3)}


def bench(screen: Any, app_open: Any, *, prompt_tokens: int = 512, new_tokens: int = 64,
          save_home: Path | None = None, label: str | None = None, as_json: bool = False) -> int:
    """Measure the loaded model's speed and show it; with ``save_home``, keep it in the bench history
    there and compare it with the last saved result measured the same way (``app/benchmarks.py``)."""
    import json

    from foundation_model.app import benchmarks
    from foundation_model.app.system import machine

    measured = measure(screen, app_open, prompt_tokens=prompt_tokens, new_tokens=new_tokens)
    entry = benchmarks.record(measured, model=app_open.model, host=machine(), threads=_threads(), label=label)
    before, saved_to = None, None
    if save_home is not None:
        before = benchmarks.previous(benchmarks.load(save_home), entry)
        saved_to = benchmarks.save(save_home, entry)
    if as_json:
        print(json.dumps(entry, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    adapter = app_open.model.adapter
    notes = ["Measured just now on this computer; other programs running at the same time slow it down."]
    peak, guess = measured.get("peak_memory_bytes"), measured.get("estimated_memory_bytes")
    if peak and guess and peak > guess * 1.10:
        notes.append(f"This process used {peak / guess - 1:.0%} more memory than the estimate the server loads models "
                     "by: with this model, a load the estimate allows can still run short of memory.")
    if saved_to is not None:
        notes.append(f"Saved as {entry['machine_name']} in {saved_to} (asble bench --history lists the saved results).")
        if before is not None:
            notes.append("Same machine, model, precision, adapter and threads: "
                         f"{benchmarks.describe_change(entry, before)}.")
    screen.panel(f"bench · {app_open.model.label}", [
        ("model", f"{app_open.model.title}, {app_open.model.precision}"),
        ("adapter", f"{adapter.get('name')} (LoRA, applied unmerged)" if adapter else "none"),
        ("reading", f"{measured['reading_tokens_per_second']:,.0f} tokens/s ({measured['prompt_tokens']} tokens in "
                    f"{measured['reading_seconds']:.2f} s)"),
        ("writing", f"{measured['writing_tokens_per_second']:,.1f} tokens/s ({measured['written_tokens']} tokens in "
                    f"{measured['writing_seconds']:.2f} s, greedy)"),
        ("memory", _memory_row(measured)),
        ("threads", str(entry["threads"]))], notes=notes)
    return 0


def bench_history(screen: Any, home: Path, *, model: str | None = None, label: str | None = None,
                  as_json: bool = False) -> int:
    """The saved ``asble bench --save`` results, oldest first (loads no model)."""
    import json

    from foundation_model.app import benchmarks

    name = None
    if model:
        entry = find(model)
        name = entry.name if entry is not None else model
    entries = benchmarks.matching(benchmarks.load(home), name, label)
    if as_json:
        print(json.dumps(entries, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    if not entries:
        which = " and ".join(part for part in (name and f"model {name}", label and f"machine {label}") if part)
        screen.note(f"No saved results{' for ' + which if which else ''} yet: "
                    "asble bench --save measures the speed and keeps the result.")
        return 0
    rows = [(str(e.get("time", "?"))[:16].replace("T", " "), str(e.get("machine_name", "?")), str(e.get("model", "?")),
             str(e.get("precision", "?")), str(e.get("adapter") or "none"), str(e.get("threads", "?")),
             _speed(e.get("reading_tokens_per_second"), 0), _speed(e.get("writing_tokens_per_second"), 1),
             _memory_pair(e), str(e.get("asble_version", "?"))) for e in entries]
    screen.table("saved benchmark results, oldest first (tokens per second)",
                 ["when (UTC)", "machine", "model", "precision", "adapter", "threads", "reading", "writing",
                  "GiB peak/est.", "version"],
                 rows, footer=f"{len(entries)} result{'' if len(entries) == 1 else 's'} in "
                              f"{benchmarks.history_path(home)}; speeds depend on what else ran at the time; memory: "
                              "the process's measured peak and the estimate the server loads models by")
    return 0


def _memory_row(measured: dict[str, Any]) -> str:
    """The measured peak next to the estimate the server loads models by, for the same conversation."""
    peak, guess = measured.get("peak_memory_bytes"), measured.get("estimated_memory_bytes")
    tokens = int(measured.get("prompt_tokens", 0)) + int(measured.get("new_tokens", 0))
    estimate = f"estimated {guess / 2**30:.1f} GiB for these {tokens} tokens" if guess else ""
    if not peak:
        return "not measured on this system" + (f"; {estimate}" if estimate else "")
    text = f"{peak / 2**30:.1f} GiB at most for this process (model loaded)"
    return text + (f"; {estimate} (measured: {peak / guess:.0%} of it)" if guess else "")


def _memory_pair(entry: dict[str, Any]) -> str:
    peak, guess = entry.get("peak_memory_bytes"), entry.get("estimated_memory_bytes")
    if not isinstance(peak, (int, float)) or not peak:
        return "?"
    return f"{peak / 2**30:.1f}" + (f"/{guess / 2**30:.1f}" if isinstance(guess, (int, float)) and guess else "")


def _speed(value: Any, decimals: int) -> str:
    return f"{value:,.{decimals}f}" if isinstance(value, (int, float)) else "?"


def _threads() -> int:
    import torch

    return int(torch.get_num_threads())


# How long a command waits for piped text to start arriving (see stdin_text).
STDIN_WAIT_SECONDS = 2.0


def stdin_text(*, wait: float | None = STDIN_WAIT_SECONDS, limit: int | None = None) -> str | None:
    """Text piped into the command (``cat notes.md | asble run "summarize this"``), or None.

    Standard input is read only when it is not a terminal and, unless ``wait`` is None, when
    something (text, or its end) arrives within ``wait`` seconds: ``ssh server asble run ...``,
    a script or a service may leave standard input open without ever writing to it, and the
    command must not wait for ever.  ``--stdin`` sets ``wait`` to None: it waits however long."""
    stream = sys.stdin
    if stream is None or stream.closed or stream.isatty():
        return None
    if wait is not None and os.name != "nt":  # Windows cannot wait on a pipe this way: it just reads
        import select

        try:
            ready, _, _ = select.select([stream], [], [], wait)
        except (OSError, ValueError, TypeError):  # not a real file (tests pass text streams): read it
            ready = [stream]
        if not ready:
            print(f"(nothing arrived on standard input within {wait:g} s, so it was not read; "
                  "--stdin waits for it)", file=sys.stderr)
            return None
    data = stream.read() if limit is None else stream.read(limit)
    return data if data.strip() else None
