"""The chat: loading a model, the conversation loop and the slash commands.

Everything runs on this computer.  Code a model writes is never executed: it can be shown,
copied or saved to a file the user names, and that is all.  With ``/tools on`` the model may ask
for a built-in tool (calculator, clock, text statistics); each call is shown and runs only after
the user says yes (app/tools.py).
"""

from __future__ import annotations

import base64
import gc
import os
import re
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from foundation_model.app.catalog import CatalogError, CatalogModel, find, resolve
from foundation_model.app.commands import gb
from foundation_model.app.input import COMMANDS
from foundation_model.app.session import ChatSession, CodeBlock, Turn, code_blocks, read_attachment, transcript_markdown
from foundation_model.app.store import InstalledModel, Store, describe_checkpoint
from foundation_model.app.tools import DECLINED, MAX_CALLS_PER_REPLY, MAX_TOOL_ROUNDS, ChatTools, call_text
from foundation_model.app.workspace import Workspace, WorkspaceError, file_diff

__all__ = ["ChatApp", "ChatOptions", "LoadedModel", "find_model", "generation_config", "load_model"]

DEFAULT_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05}
MAX_NEW_TOKENS = {"chat": 1024, "code": 2048, "reasoning": 4096}
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
MAX_COPY_CHARS = 100_000


class ModelUnavailable(Exception):
    """The model is not installed (and was not downloaded)."""


@dataclass
class ChatOptions:
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    max_new_tokens: int | None = None
    greedy: bool = False
    seed: int | None = None
    max_seconds: float = 1800.0  # a safety net: the token limit normally ends an answer first
    system: str | None = None
    no_system: bool = False
    think: bool | None = None
    context: int = 8192
    threads: int = 0
    adapter: str | None = None
    no_adapter: bool = False
    no_history: bool = False
    stats: bool = False
    show_reasoning: bool = True
    workspace: str | None = None  # coding mode: the folder it reads from and writes to (asble code)
    tools: bool = False  # offer the built-in tools to the model (each call asks first)

    def sampling_overrides(self) -> dict[str, float]:
        return {key: getattr(self, key) for key in ("temperature", "top_p", "top_k", "repetition_penalty")
                if getattr(self, key) is not None}


@dataclass
class LastWrite:
    """What the chat's last file write replaced, for ``/undo-write`` (one per file of a change)."""

    path: Path
    label: str
    before: bytes | None  # None: the write created the file
    after: bytes
    at: str


@dataclass
class LoadedModel:
    name: str
    label: str  # what the screen calls it: its first alias, else its name
    path: Path
    entry: CatalogModel | None
    runtime: Any
    precision: str
    weights_bytes: int
    load_seconds: float
    training: dict[str, Any]
    adapter: dict[str, Any] | None = None

    @property
    def title(self) -> str:
        if self.entry is not None:
            return self.entry.title
        repo = self.training.get("source_repo")
        return str(repo).split("/", 1)[-1] if repo else self.path.name

    @property
    def trained_by(self) -> str | None:
        return self.entry.trained_by if self.entry else self.training.get("trained_by")

    @property
    def license(self) -> str | None:
        return self.entry.license if self.entry else self.training.get("license")


def default_threads() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def find_model(store: Store, spec: str) -> tuple[InstalledModel | None, CatalogModel | None]:
    """``(installed copy or None, catalog entry or None)`` for a catalog name or alias, an installed
    model's directory name, or a checkpoint directory.  Unknown names raise :class:`CatalogError`."""
    entry = find(spec)
    installed = store.get(spec)
    if installed is not None:
        return installed, installed.catalog or entry
    if entry is not None:
        return None, entry
    path = Path(spec).expanduser()
    if (path / "metadata.json").is_file():
        described = describe_checkpoint(path)
        if described is None:
            raise CatalogError(f"{path} has a metadata.json that cannot be read")
        return described, described.catalog
    raise CatalogError(str(resolve(spec)))  # pragma: no cover - resolve raises with suggestions


def pick_adapter(store: Store, model: InstalledModel, options: ChatOptions) -> Path | None:
    """The LoRA adapter to apply: ``--adapter``, else the first installed adapter that was trained on
    these weights or on another precision of the same imported model (it records their SHA-256 and
    source; see :func:`foundation_model.app.adapter.adapter_match`); ``--no-adapter`` turns it off."""
    from foundation_model.app.adapter import adapter_candidates, adapter_match

    if options.no_adapter:
        return None
    if options.adapter:
        return Path(options.adapter).expanduser()
    if os.environ.get("ASBLE_ADAPTER"):
        candidates = [Path(os.environ["ASBLE_ADAPTER"]).expanduser()]
    else:
        candidates = adapter_candidates(store, model)
    return next((candidate for candidate in candidates if adapter_match(candidate, model) is not None), None)


def load_model(store: Store, model: InstalledModel, options: ChatOptions, screen: Any) -> LoadedModel:
    """Load an installed model into memory (with the matching adapter, if any)."""
    import torch

    from foundation_model.runtime.inference import InferenceRuntime
    from foundation_model.runtime.model_loader import read_checkpoint_metadata

    torch.set_num_threads(options.threads or default_threads())
    entry = model.catalog
    label = entry.aliases[0] if entry is not None and entry.aliases else model.name
    adapter = pick_adapter(store, model, options)
    _config, meta = read_checkpoint_metadata(model.path)
    started = time.monotonic()
    size = f" ({gb(model.weights_bytes)})" if model.weights_bytes else ""
    with screen.status(f"Loading {label}{size} ..."):
        runtime = InferenceRuntime.from_checkpoint(model.path, adapter=adapter, allow_large_allocation=True)
    if not runtime.chat_settings and entry is not None:  # imports made before chat settings were recorded
        runtime.apply_chat_settings(entry.chat_settings())
    training = meta.training if isinstance(meta.training, dict) else {}
    return LoadedModel(name=model.name, label=label, path=model.path, entry=entry, runtime=runtime,
                       precision=model.precision, weights_bytes=model.weights_bytes,
                       load_seconds=time.monotonic() - started, training=training, adapter=runtime.adapter)


def generation_config(model: LoadedModel, options: ChatOptions, *, thinking: bool,
                      overrides: dict[str, Any] | None = None, max_new_tokens: int | None = None) -> Any:
    """The publisher's recommended sampling for this model (and thinking mode), with the user's changes."""
    from foundation_model.generation.config import GenerationConfig

    settings = model.runtime.chat_settings or {}
    sampling = dict(settings.get("sampling") or DEFAULT_SAMPLING)
    if settings.get("thinking") == "hybrid" and not thinking and settings.get("sampling_no_think"):
        sampling = dict(settings["sampling_no_think"])
    sampling.update(options.sampling_overrides())
    sampling.update(overrides or {})
    kind = str(settings.get("kind", "chat"))
    limit = max_new_tokens or options.max_new_tokens or MAX_NEW_TOKENS.get(kind, 1024)
    values = {key: sampling[key] for key in SAMPLING_KEYS if key in sampling}
    return GenerationConfig(max_new_tokens=limit, do_sample=not options.greedy, seed=options.seed,
                            max_time_seconds=options.max_seconds, **values).validate()


CODING_PROMPT = ("You are working as a coding assistant on the project folder \"{folder}\". You see only the files "
                 "the user attaches or lets you read; you cannot run commands, change files yourself or execute "
                 "code, and nothing you write is run. When you change a file, give its complete new text in one "
                 "fenced code block and name the file just before it, as its path in the folder on a line of its "
                 "own (for example **src/app.py**); for a change to several files, one such block per file. Point "
                 "out what the user should check before running your code.")

_PICK = re.compile(r"^(\d+)(?:=(.+))?$")


def several_picks(arg: str) -> tuple[bool, list[tuple[int, str]]] | None:
    """What ``/code`` and ``/diff`` were given in their form for named blocks, as ``(all, [(block, path), ...])``
    (path "" for the file the answer names): ``all``, ``1 3``, ``2=src/app.py`` or a mix.  None for the
    one-file form ``[N] PATH``."""
    try:
        words = shlex.split(arg) if ('"' in arg or "'" in arg) else arg.split()
    except ValueError:
        return None
    every, picks = False, list[tuple[int, str]]()
    for word in words:
        if word.lower() == "all":
            every = True
            continue
        match = _PICK.match(word)
        if match is None:
            return None
        picks.append((int(match.group(1)), match.group(2) or ""))
    return (every, picks) if every or picks else None


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _files(count: int) -> str:
    return f"{count} file{'s' if count != 1 else ''}"


def default_system_prompt(model: LoadedModel) -> str | None:
    from foundation_model.core.identity import system_prompt

    if (model.runtime.chat_settings or {}).get("system_prompt") is False:
        return None  # e.g. DeepSeek-R1: "avoid adding a system prompt"
    return system_prompt(model.title if model.entry else model.training.get("source_repo"), model.trained_by)


def speed(per_second: float) -> str:
    """Tokens per second for people: 12.3, 0.85 (a slow machine), never a misleading 0.0."""
    return f"{per_second:.1f}" if per_second >= 1 or per_second == 0 else f"{per_second:.2g}"


def footer_text(turn: Turn, session: ChatSession) -> str:
    stats = turn.stats
    parts = []
    if turn.stopped:
        parts.append("■ stopped")
    if stats.read_tokens:
        parts.append(f"read {stats.read_tokens:,} tokens in {stats.reading_seconds:.1f} s")
    if stats.completion_tokens:
        parts.append(f"wrote {stats.completion_tokens:,} at {speed(stats.tokens_per_second)}/s")
    calls = sum(len(step.calls) for step in turn.steps)
    if calls:
        ran = sum(1 for step in turn.steps for result in step.results if result.ok)
        parts.append(f"{calls} tool call{'s' if calls != 1 else ''}, {ran} run")
    line = "  " + " · ".join(parts)
    notes = []
    if stats.finish_reason == "length":
        notes.append(f"stopped at the {session.config.max_new_tokens:,}-token limit; /max {2 * session.config.max_new_tokens}"
                     " allows longer answers")
    elif stats.finish_reason == "time_limit":
        limit = session.config.max_time_seconds or 0
        notes.append(f"stopped at the {limit / 60:.0f}-minute limit for one answer; asble --max-seconds "
                     f"{int(2 * limit)} allows longer")
    elif stats.finish_reason == "context_length":
        notes.append("the conversation filled the context; /compact replaces its earlier messages with a summary, "
                     "/new starts a fresh one")
    if stats.dropped_messages:
        notes.append(f"{stats.dropped_messages} older messages were left out to fit the {session.context:,}-token "
                     "context; /compact replaces earlier messages with a summary the model writes")
    if stats.truncated_message:
        notes.append(f"the start of your message was cut to fit the {session.context:,}-token context")
    if not turn.kept:
        notes.append("no answer was written, so this exchange was not added to the conversation")
    return line + "".join(f"\n  ({note})" for note in notes)


class ChatApp:
    """The interactive chat (and ``asble run``, which asks one question)."""

    def __init__(self, store: Store, screen: Any, options: ChatOptions) -> None:
        self.store, self.screen, self.options = store, screen, options
        self.model: LoadedModel | None = None
        self.session: ChatSession | None = None
        self.pending: list[tuple[Path, str]] = []  # attached files for the next message
        self.custom_system = options.system is not None or options.no_system
        self.overrides: dict[str, Any] = {}  # /temp
        self.max_new_tokens: int | None = None  # /max
        self.no_history = options.no_history
        self._prompt_session: Any = None
        self._carried: list[Turn] = []  # the conversation, kept while no model is loaded
        self._carried_summary: tuple[str | None, list[Turn]] = (None, [])  # its /compact summary, likewise
        self.workspace = Workspace.open(options.workspace, home=store.home) if options.workspace else None
        self.last_write: list[LastWrite] = []  # for /undo-write: each file the last write or change wrote
        self.tools_on = options.tools  # /tools on|off
        self.tools: ChatTools | None = None
        self._audit_warned = False

    # ------------------------------------------------------------------ models
    def open(self, model: InstalledModel) -> None:
        """Load ``model`` and start (or continue) the conversation with it."""
        if self.session is not None:
            self._carried = list(self.session.turns)
            self._carried_summary = (self.session.summary, list(self.session.compacted))
        self.unload()  # first: two models may not fit in memory together
        loaded = load_model(self.store, model, self.options, self.screen)
        if getattr(loaded.runtime.template, "format_name", None) not in ("chatml", "deepseek-r1"):
            raise ModelUnavailable(f"{loaded.path} was not trained to chat; use `asble-classic --model {loaded.path}`")
        self.model = loaded
        if self.options.no_system:
            system = None
        elif self.options.system is not None:
            system = self.options.system
        else:
            system = default_system_prompt(loaded)
            if system is not None and self.workspace is not None:
                system += " " + CODING_PROMPT.format(folder=self.workspace.root.name)
        context = min(self.options.context, loaded.runtime.max_seq_len or self.options.context)
        self.session = ChatSession(loaded.runtime, label=loaded.label, config=None, system=system, context=context)
        if self.options.think is not None:
            self.session.set_thinking(self.options.think)
        self.session.turns, self._carried = self._carried, []
        (self.session.summary, self.session.compacted), self._carried_summary = self._carried_summary, (None, [])
        self.refresh_config()
        self._apply_tools()

    def unload(self) -> None:
        if self.session is not None:
            self.session.prompt_cache.clear()
        self.session, self.model = None, None
        gc.collect()

    def _apply_tools(self) -> None:
        """Describe the built-in tools to the model when they are on and it can take them."""
        assert self.model is not None and self.session is not None
        if self.tools_on and not self.session.takes_tools:
            self.tools_on = False
            self.screen.warn(f"{self.model.label} cannot be given tools: its chat format has no tool-call markers. "
                             "Tools are off.")
        if self.tools_on:
            self.tools = self.tools or self._make_tools()
            self.session.tool_definitions = self.tools.definitions()
        else:
            self.session.tool_definitions = None

    def _make_tools(self) -> ChatTools:
        from foundation_model.services.audit import AuditLog
        from foundation_model.services.paths import Home
        from foundation_model.tools.builtin import default_registry

        registry = default_registry()
        if self.workspace is not None:  # coding mode: the model may also ask to list, read and search its files
            from foundation_model.app.workspace_tools import workspace_tools

            for spec in workspace_tools(self.workspace, home=Home.of(self.store).root):
                registry.register(spec)
        return ChatTools(registry, audit=AuditLog(Home.of(self.store).audit_dir).event)

    def _record(self, calls: list[Any], decision: str, **fields: Any) -> None:
        """Audit entries for ``calls``: the tool and what was decided, never the arguments or the result."""
        if self.tools is None:
            return
        try:
            for call in calls:
                self.tools.record(call, decision, model=self.model.label if self.model else None, **fields)
        except OSError as exc:
            if not self._audit_warned:
                self._audit_warned = True
                self.screen.warn(f"The tool audit log could not be written ({_one_line(str(exc), 160)}).")

    def refresh_config(self) -> None:
        assert self.model is not None and self.session is not None
        self.session.config = generation_config(self.model, self.options, thinking=self.session.thinking,
                                                overrides=self.overrides, max_new_tokens=self.max_new_tokens)

    def _adapter_available(self, model: LoadedModel) -> bool:
        """True when this project published an adapter for ``model`` and none is installed or chosen."""
        adapter = model.entry.adapter if model.entry is not None else None
        if adapter is None or self.options.no_adapter or self.options.adapter:
            return False
        if os.environ.get("ASBLE_ADAPTER"):
            return False
        from foundation_model.app.adapter import adapter_places

        return not any((place / "adapter_config.json").is_file() for place in adapter_places(self.store, adapter))

    # ------------------------------------------------------------------ screen
    def welcome(self) -> None:
        assert self.model is not None and self.session is not None
        model, session = self.model, self.session
        status = model.runtime.status()
        by = f"by {model.trained_by}" if model.trained_by else "imported weights"
        threads = self.options.threads or default_threads()
        details = [f"{model.precision} · {gb(model.weights_bytes)} · {threads} thread{'s' if threads != 1 else ''} · "
                   f"{session.context:,}-token context · loaded in {model.load_seconds:.1f} s"]
        notes = ["Runs on this computer; your messages are not sent anywhere.",
                 "An open model can be wrong: check anything important."]
        if session.thinking_mode == "always":
            notes.insert(0, "Thinks step by step before it answers (Ctrl+C stops it).")
        elif session.thinking_mode == "hybrid":
            notes.insert(0, f"Thinking is {'on' if session.thinking else 'off'}: /think {'off' if session.thinking else 'on'} "
                            "to switch.")
        if model.adapter:
            record = model.adapter.get("training") or {}
            if model.adapter.get("trained"):
                notes.insert(0, f"Fine-tuned by this project: LoRA adapter {model.adapter.get('name')} "
                                f"({record.get('step', '?')} steps)"
                                + (f", applied to this {model.precision} copy's approximated weights (it was "
                                   "trained and measured on bf16)." if model.adapter.get("base_match") == "same source"
                                   else "."))
            else:
                notes.insert(0, f"LoRA adapter {model.adapter.get('name')} is untrained (no effect).")
        elif model.training.get("provenance") == "merged":
            from foundation_model.adapters.merge import merged_description

            notes.insert(0, f"Fine-tuned by this project: {merged_description(model.training)}"
                            + (f", stored as {model.precision}, which approximates the merged weights."
                               if model.precision in ("int8", "int4") else "."))
        elif self._adapter_available(model):
            assert model.entry is not None and model.entry.adapter is not None
            notes.append(f"This project's fine-tuned adapter for {model.label} is not installed: "
                         f"asble pull {model.label} adds it ({gb(model.entry.adapter.download_bytes)}).")
        if not status.weights_trained:
            notes.insert(0, f"WARNING: {status.warning}")
        if self.tools_on:
            notes.insert(0, "Tools are on: the model may ask for the calculator, the clock or text statistics"
                            + (", and to list, read and search this folder's files (never the secret ones"
                               + ("; each call runs in a sandbox that can read only this folder"
                                  if _file_tools_sandboxed() else "") + ")"
                               if self.workspace is not None else "")
                            + ". Each call is shown and runs only after you say yes (/tools off).")
        if self.workspace is not None:
            notes.insert(0, f"Coding mode in {self.workspace.root}: the model sees only the files you attach "
                            "(/ls lists them; /map attaches a short map of them) or, with /tools on, the ones it "
                            "asks to read and you allow; "
                            + ("new files are saved without asking (a trusted folder), replacing "
                               "a file always asks" if self.workspace.trusted else
                               "every save asks first") + ". The code it writes is never run by itself: /run "
                            "runs only a command you allowed, after your yes.")
        tips = [("/help", "commands"), ("/model", "switch"), ("/file", "attach"), ("Alt+Enter", "new line"),
                ("Ctrl+C", "stop")]
        if self.screen.rich:
            from foundation_model.app.render import welcome_panel

            if self.screen.console.width >= 60:
                self.screen.brand()
                self.screen.line()
            self.screen.console.print(welcome_panel(model.label, model.title, by, model.license, details, notes, tips,
                                                    warn=not status.weights_trained))
        else:
            self.screen.line(f"Asble - {model.label} ({model.title}) {by}, {model.license or 'licence unknown'}")
            for line in details + notes:
                self.screen.line(line)
            self.screen.line("Type /help for commands, /exit to quit.")

    def toolbar_parts(self) -> list[tuple[str, str]]:
        if self.model is None or self.session is None:
            return [("", " Asble")]
        session = self.session
        used = session.context_used()
        parts = [("class:bottom-toolbar.accent", f" {self.model.label}"),
                 ("", f" · {self.model.precision} · {_short(used)}/{_short(session.context)} context")]
        last = next((t for t in reversed(session.turns) if t.stats.completion_tokens), None)
        if last is not None:
            parts.append(("", f" · {speed(last.stats.tokens_per_second)} tokens/s"))
        if session.thinking_mode == "hybrid":
            parts.append(("", f" · thinking {'on' if session.thinking else 'off'}"))
        if self.tools_on:
            parts.append(("", " · tools on"))
        if self.pending:
            parts.append(("class:bottom-toolbar.accent", f" · {len(self.pending)} file(s) attached"))
        parts.append(("", "  ·  /help"))
        return parts

    # ------------------------------------------------------------------ loop
    def run(self) -> int:
        self.welcome()
        while True:
            text = self.screen.read_message(self)
            if text is None:
                break
            text = text.strip()
            if not text:
                continue
            if text.startswith("/") and not text.startswith("//"):
                if self.command(text) == "exit":
                    break
                continue
            self.send(text[1:] if text.startswith("//") else text)
        if self.tools is not None:
            self.tools.close()
        self.screen.note("Bye.")
        return 0

    def send(self, typed: str) -> Turn | None:
        from foundation_model.core.errors import FoundationModelError

        assert self.model is not None and self.session is not None
        text = typed
        if self.pending:
            text = "\n\n".join(block for _path, block in self.pending) + "\n\n" + typed
            self.pending = []
        try:
            return self._converse(text, typed)
        except FoundationModelError as exc:
            self.screen.error(str(exc))
            return None
        except KeyboardInterrupt:
            self.screen.note("■ stopped")
            return None

    def _converse(self, text: str, typed: str) -> Turn:
        """Ask, stream the reply, and answer the tool calls it makes (each one only after a yes)."""
        assert self.model is not None and self.session is not None
        with self.screen.reply(self.model.label, show_reasoning=self.options.show_reasoning) as view:
            turn = self.session.ask(text, view, typed=typed)
            view.finish(None if turn.pending else footer_text(turn, self.session))
        try:
            while turn.pending is not None:
                self._tool_round(turn)
        except KeyboardInterrupt:  # while a tool ran: the calls are forgotten, nothing more runs
            self.session.drop_tools(turn)
            raise
        if turn.tool_errors:
            self.screen.warn("The model wrote a tool call that could not be read (" + "; ".join(
                _one_line(error, 120) for error in turn.tool_errors[:3]) + "); it is shown as text above.")
        return turn

    def _tool_round(self, turn: Turn) -> None:
        """The model asked for tools: ask about each call, then stream its next reply."""
        assert self.model is not None and self.session is not None and turn.pending is not None
        if len(turn.steps) >= MAX_TOOL_ROUNDS:
            self._record(turn.pending.calls, "not_offered", reason="round limit")
            self.session.drop_tools(turn)
            self.screen.warn(f"The model asked for tools again after {MAX_TOOL_ROUNDS} rounds in one answer; "
                             "stopped there, and nothing more was run.")
            self.screen.note(footer_text(turn, self.session))
            return
        results = self._answer_calls(turn.pending.calls)
        if results is None:
            self.session.drop_tools(turn)
            self.screen.note("■ stopped: nothing more was run")
            return
        with self.screen.reply(self.model.label, show_reasoning=self.options.show_reasoning) as view:
            self.session.answer_tools(turn, results, view)
            view.finish(None if turn.pending else footer_text(turn, self.session))

    def _answer_calls(self, calls: list[Any]) -> list[Any] | None:
        """A result for each call: run after a yes, or saying why it did not run.  ``None``: the user
        pressed Ctrl-C at a question (nothing more runs)."""
        if self.tools is None or not self.tools_on:  # tools were turned off: nothing runs
            self._record(calls, "not_offered", reason="tools off")
            return [ChatTools.not_run(call, "tools are off") for call in calls]
        results = []
        for index, call in enumerate(calls):
            if index >= MAX_CALLS_PER_REPLY:
                if index == MAX_CALLS_PER_REPLY:
                    self.screen.warn(f"The model asked for {len(calls)} tools in one reply; only the first "
                                     f"{MAX_CALLS_PER_REPLY} are offered.")
                self._record([call], "not_offered", reason="call limit")
                results.append(ChatTools.not_run(call, f"at most {MAX_CALLS_PER_REPLY} calls in one reply"))
                continue
            refusal = self.tools.refusal(call)
            if refusal is not None:  # asked about nothing: it could not run anyway
                reason, problem = refusal
                self.screen.warn(f"The model asked for {call_text(call)}, which cannot run: {_one_line(problem, 200)}")
                self._record([call], "refused", reason=reason)
                results.append(ChatTools.not_run(call, problem))
                continue
            try:
                yes = self.screen.confirm(f"The model asks to run {call_text(call)}. Run it?", default=False, stop=True)
            except (KeyboardInterrupt, EOFError):
                self._record(calls[index:], "not_offered", reason="stopped")
                return None
            if not yes:
                self.screen.note(f"{call.name} was not run.")
                self._record([call], "declined")
                results.append(ChatTools.not_run(call, DECLINED))
                continue
            try:
                result = self.tools.run(call)
            except KeyboardInterrupt:  # it started; the chat stopped waiting for it
                self._record([call], "ran", reason="stopped")
                self._record(calls[index + 1:], "not_offered", reason="stopped")
                raise
            self._record([call], "ran", result=result)
            if result.ok:
                self.screen.ok(f"{call.name} → {_one_line(result.content, 200)}")
            else:
                self.screen.warn(f"{call.name} failed: {_one_line(result.content, 200)}")
            results.append(result)
        return results

    # ------------------------------------------------------------------ commands
    def command(self, text: str) -> str | None:
        name, _, arg = text.partition(" ")
        name, arg = name.lower(), arg.strip()
        name = {"/reset": "/new", "/q": "/exit", "/?": "/help"}.get(name, name)  # the first chat's names too
        if name in ("/exit", "/quit", "/bye"):
            return "exit"
        handler = getattr(self, "cmd_" + name[1:].replace("-", "_"), None)
        if name not in COMMANDS or handler is None:
            self.screen.warn(f"Unknown command {name}. Type /help for the list (start a message with // to send it as text).")
            return None
        handler(arg)
        return None

    def cmd_help(self, arg: str) -> None:
        rows = [[command, help_text] for command, help_text in COMMANDS.items()]
        self.screen.table("Commands", ["", ""], rows,
                          footer="Enter sends · Alt+Enter or a trailing \\ adds a line · Up/Down history · "
                                 "Tab completes · Ctrl+C stops an answer · Ctrl+D quits")
        if self.workspace is not None:
            self.screen.note(f"Coding mode in {self.workspace.root}: /file reads only files inside it (never .env, "
                             "keys or credentials), /code asks before it writes, and code is never run by itself: "
                             "Asble has no shell command, and code from the model is only shown or saved. /run runs "
                             "only a command you allowed for this folder in a terminal (asble workspace allow), "
                             "word for word, after your yes. /git shows the "
                             "folder's Git status and changes: it runs only git, read-only, with the repository's "
                             "own hooks, filters and diff programs switched off. /code all saves every code "
                             "block that names its file as one change: each diff is shown, one yes writes them all "
                             "(or none), and /undo-write undoes the whole change. /map attaches a short map of "
                             "the folder's files, with each Python module's classes and functions, read without "
                             "running anything (never a secret file). With /tools on, the "
                             "model can also ask to list, read and search the files inside it, never the secret "
                             "ones, each call after your yes.")

    def cmd_models(self, arg: str) -> None:
        from foundation_model.app.commands import show_models

        show_models(self.screen, self.store)

    def cmd_model(self, arg: str) -> None:
        if not arg:
            self.cmd_info("")
            self.screen.note("Switch with /model NAME (for example /model big); /models lists them.")
            return
        try:
            installed, entry = find_model(self.store, arg)
        except CatalogError as exc:
            self.screen.error(str(exc))
            return
        if installed is None:
            from foundation_model.app.commands import offer_pull

            assert entry is not None
            installed = offer_pull(self.screen, self.store, entry)
            if installed is None:
                return
        if self.model is not None and installed.path == self.model.path:
            self.screen.note(f"Already chatting with {self.model.label}.")
            return
        previous = self.store.get(self.model.name) if self.model is not None else None
        try:
            self.open(installed)
        except Exception as exc:  # noqa: BLE001 - report and go back to the previous model
            self.screen.error(f"Could not load {arg}: {exc}")
            if previous is not None:
                self.open(previous)
            return
        assert self.model is not None
        if not self.custom_system and self.session is not None:
            self.session.system = default_system_prompt(self.model)
        self.screen.ok(f"Now chatting with {self.model.label} ({self.model.title}); the conversation continues.")

    def cmd_new(self, arg: str) -> None:
        assert self.session is not None
        self.session.new()
        self.pending = []
        self.screen.ok("New conversation.")

    def cmd_compact(self, arg: str) -> None:
        assert self.model is not None and self.session is not None
        try:
            keep = int(arg) if arg else 1
            if keep < 0:
                raise ValueError
        except ValueError:
            self.screen.warn("Give the number of recent exchanges to keep as they are, for example /compact 2.")
            return
        earlier = max(0, len(self.session.exchanges) - keep)
        if not earlier:
            self.screen.note("Nothing to summarise yet: /compact replaces the earlier exchanges of a conversation with "
                             "a short summary written by the model"
                             + {0: ".", 1: " and keeps the last one as it is."}.get(keep, f" and keeps the last {keep}."))
            return
        count = f"{earlier} earlier exchange{'s' if earlier != 1 else ''}"
        what = count + (" and the summary before them" if self.session.summary else "")
        kept = {0: "", 1: " (the last exchange stays as it is)"}.get(keep, f" (the last {keep} stay as they are)")
        self.screen.note(f"Asking {self.model.label} to summarise {what}{kept}.")
        from foundation_model.core.errors import FoundationModelError

        try:
            with self.screen.reply(f"{self.model.label} · summary", show_reasoning=False) as view:
                result = self.session.compact(view, keep_last=keep)
                view.finish(None)
        except FoundationModelError as exc:
            self.screen.error(f"{exc}; the conversation is unchanged.")
            return
        except KeyboardInterrupt:
            self.screen.note("■ stopped; the conversation is unchanged.")
            return
        assert result is not None
        if result.turn.stopped:
            self.screen.note("■ stopped; the conversation is unchanged.")
        elif result.longer:
            self.screen.warn(f"The summary is no shorter than the {count} it would replace ({result.after_tokens:,} "
                             f"tokens instead of {result.before_tokens:,}), so the conversation is unchanged; /compact "
                             "helps once a conversation is long.")
        elif not result.changed:
            self.screen.warn("The model wrote no summary, so the conversation is unchanged.")
        else:
            cut = " The oldest part did not fit in the request, so it is not in the summary." if (
                result.turn.stats.truncated_message) else ""
            if result.overflowed:
                used = " Older messages were being left out to fit the context; the summary now stands for them."
            else:
                used = (f" The conversation now takes {result.after_tokens:,} tokens of the {self.session.context:,}-"
                        f"token context, instead of {result.before_tokens:,}.")
            self.screen.ok(f"{result.replaced} exchange{'s' if result.replaced != 1 else ''} replaced by this summary, "
                           "written by the model: it can leave out details or get them wrong. From now on the model "
                           "sees the summary, not those messages; /save still saves them all, /new starts over."
                           + cut + used)

    def cmd_clear(self, arg: str) -> None:
        self.cmd_new(arg)
        self.screen.clear()
        self.welcome()

    def cmd_system(self, arg: str) -> None:
        assert self.session is not None
        if not arg:
            self.screen.line(f"System prompt: {self.session.system or '(none)'}")
            return
        self.custom_system = True
        self.session.system = None if arg.lower() in ("off", "none") else arg
        self.screen.ok("System prompt removed." if self.session.system is None else "System prompt set.")

    def cmd_temp(self, arg: str) -> None:
        try:
            value = float(arg)
            if not 0 <= value <= 2:
                raise ValueError
        except ValueError:
            self.screen.warn("Give a temperature between 0 and 2, for example /temp 0.7.")
            return
        self.overrides["temperature"] = value
        self.refresh_config()
        self.screen.ok(f"Temperature {value:g}" + (" (always the most likely word)." if value == 0 else "."))

    def cmd_max(self, arg: str) -> None:
        try:
            value = int(arg.replace(",", "").replace("_", ""))
            if not 16 <= value <= 32768:
                raise ValueError
        except ValueError:
            self.screen.warn("Give a length in tokens between 16 and 32768, for example /max 2048.")
            return
        self.max_new_tokens = value
        self.refresh_config()
        self.screen.ok(f"Answers can now be up to {value:,} tokens long.")

    def cmd_think(self, arg: str) -> None:
        assert self.session is not None
        choice = arg.lower()
        if choice == "show":
            turn = self.session.last_answer() or (self.session.turns[-1] if self.session.turns else None)
            if turn is None or not turn.reasoning:
                self.screen.note("The last answer has no reasoning to show.")
                return
            self.screen.rule("reasoning")
            self.screen.line(turn.reasoning, "asble.think")
            self.screen.rule()
            return
        if choice not in ("on", "off"):
            mode = self.session.thinking_mode
            state = {"none": "this model does not think out loud",
                     "always": "this model always thinks before it answers"}.get(
                mode, f"thinking is {'on' if self.session.thinking else 'off'}")
            self.screen.note(f"Use /think on, /think off or /think show ({state}).")
            return
        if not self.session.set_thinking(choice == "on"):
            self.screen.warn("This model cannot switch its thinking: " + (
                "it always thinks first." if self.session.thinking_mode == "always" else "it does not think out loud."))
            return
        self.refresh_config()
        self.screen.ok(f"Thinking {choice}.")

    def cmd_file(self, arg: str) -> None:
        if not arg:
            names = ", ".join(path.name for path, _ in self.pending) or "none"
            self.screen.note(f"Attached for the next message: {names}. Attach with /file PATH.")
            return
        try:
            if self.workspace is not None:  # coding mode: only files inside the workspace, never secrets
                inside = self.workspace.readable(arg)
                path, block = read_attachment(inside, label=self.workspace.relative(inside))
            else:
                path, block = read_attachment(arg)
        except (ValueError, OSError) as exc:  # WorkspaceError is a ValueError
            self.screen.error(str(exc))
            return
        self.pending.append((path, block))
        self.screen.ok(f"Attached {path.name} ({path.stat().st_size / 1024:.1f} KB); it goes with your next message.")

    def cmd_save(self, arg: str) -> None:
        assert self.session is not None
        if not self.session.exchanges and not self.session.compacted:
            self.screen.note("Nothing to save yet.")
            return
        name = time.strftime("asble-chat-%Y%m%d-%H%M%S.md")
        if self.workspace is not None:
            try:
                target = self.workspace.resolve(arg or ".")
                target = self.workspace.writable(target / name if target.is_dir() else target)
            except WorkspaceError as exc:
                self.screen.error(str(exc))
                return
        else:
            target = Path(arg).expanduser() if arg else Path.cwd() / name
            if target.is_dir():
                target = target / name
        if target.exists() and not self.screen.confirm(f"{target} exists. Replace it?"):
            return
        try:
            self._write(target, transcript_markdown(self.session))
        except OSError as exc:
            self.screen.error(f"Could not save: {exc}")
            return
        self.screen.ok(f"Saved the conversation to {target}")

    def _pick_block(self, number: str | None) -> tuple[int, Any] | None:
        assert self.session is not None
        turn = self.session.last_answer()
        blocks = code_blocks(turn.answer) if turn else []
        if not blocks:
            self.screen.note("The last answer has no code block.")
            return None
        if number is None:
            if len(blocks) > 1:
                self.screen.note(f"The last answer has {len(blocks)} code blocks; using the last one "
                                 f"(give a number from 1 to {len(blocks)} to pick another).")
            return len(blocks), blocks[-1]
        index = int(number)
        if not 1 <= index <= len(blocks):
            self.screen.warn(f"Pick a block from 1 to {len(blocks)}.")
            return None
        return index, blocks[index - 1]

    def cmd_code(self, arg: str) -> None:
        several = several_picks(arg)
        if several is not None:
            self._several(*several, write=True, typed=arg.strip())
            return
        parts = arg.split(maxsplit=1)
        number = parts[0] if parts and parts[0].isdigit() else None
        rest = parts[1] if number is not None and len(parts) > 1 else ("" if number is not None else arg)
        if not rest:
            self.screen.warn("Say where to save it: /code [N] PATH (for example /code app.py).")
            return
        picked = self._pick_block(number)
        if picked is None:
            return
        index, block = picked
        if self.workspace is not None:
            self._save_in_workspace(index, block.code, rest)
            return
        self._save_outside(index, block, rest)

    def _save_outside(self, index: int, block: CodeBlock, rest: str) -> None:
        """/code outside coding mode: anywhere the owner names, asking before replacing a file."""
        target = Path(rest).expanduser()
        if target.is_dir():
            self.screen.error(f"{target} is a folder; give a file name.")
            return
        if not target.parent.exists():
            self.screen.error(f"The folder {target.parent} does not exist.")
            return
        if target.exists() and not self.screen.confirm(f"{target} exists. Replace it?"):
            return
        try:
            self._write(target, block.code)
        except OSError as exc:
            self.screen.error(f"Could not save: {exc}")
            return
        self.screen.ok(f"Saved code block {index} ({len(block.code.splitlines())} lines) to {target}. "
                       "It was not run; read it before you run it.")

    def _save_in_workspace(self, index: int, code: str, given: str, *, ask: bool = False) -> None:
        """Coding mode's /code: inside the workspace only; replacing shows the change and always asks, and so
        does a new file outside a trusted folder, or with ``ask`` (a file the answer named, not the owner)."""
        assert self.workspace is not None
        try:
            target = self.workspace.writable(given)
        except WorkspaceError as exc:
            self.screen.error(str(exc))
            return
        rel, lines = self.workspace.relative(target), len(code.splitlines())
        if target.exists():
            change, added, removed = self.workspace.diff(target, code)
            if not change:
                self.screen.note(f"{rel} already holds exactly this code; nothing was written.")
                return
            self.screen.line(change)
            if not self.screen.confirm(f"Replace {rel} with code block {index} (+{added} -{removed} lines)?"):
                self.screen.note("Not written.")
                return
        elif (ask or not self.workspace.trusted) and not self.screen.confirm(
                f"Write code block {index} ({lines} lines) to the new file {rel}?"):
            self.screen.note("Not written.")
            return
        try:
            self._write(target, code, label=rel)
        except OSError as exc:
            self.screen.error(f"Could not save: {exc}")
            return
        self.screen.ok(f"Saved code block {index} ({lines} lines) to {rel}. It was not run; read it before you run it.")

    def _write(self, target: Path, text: str, *, label: str | None = None) -> None:
        """Write ``text`` to ``target``, keeping what it replaced for /undo-write."""
        before = target.read_bytes() if target.exists() else None
        target.write_text(text, encoding="utf-8")
        self.last_write = [LastWrite(target, label or str(target), before, target.read_bytes(),
                                     time.strftime("%H:%M:%S"))]

    # ------------------------------------------------------------------ several files in one change
    def _plan(self, every: bool, picks: list[tuple[int, str]],
              verb: str) -> list[tuple[int, CodeBlock, str, bool]] | None:
        """The blocks to save and where, as ``[(block number, block, path, given by the owner), ...]``, or None
        after saying why not."""
        assert self.session is not None
        turn = self.session.last_answer()
        blocks = code_blocks(turn.answer) if turn else []
        if not blocks:
            self.screen.note("The last answer has no code block.")
            return None
        chosen: dict[int, tuple[str, bool]] = {}
        if every:
            chosen = {number: (block.path, False) for number, block in enumerate(blocks, 1) if block.path}
        for number, path in picks:
            if not 1 <= number <= len(blocks):
                self.screen.warn(f"Pick blocks from 1 to {len(blocks)}." if len(blocks) > 1
                                 else "The last answer has one code block: block 1.")
                return None
            if path:
                if number in chosen and chosen[number][1] and chosen[number][0] != path:
                    self.screen.warn(f"Code block {number} was given two files, {chosen[number][0]} and {path}.")
                    return None
                chosen[number] = (path, True)
            elif number not in chosen:
                if not blocks[number - 1].path:
                    form = f"{verb} {number} PATH" if len(picks) == 1 and not every else f"{verb} {number}=PATH"
                    self.screen.warn(f"Code block {number} names no file: say which file, as in {form}.")
                    return None
                chosen[number] = (blocks[number - 1].path, False)
        if not chosen:
            self.screen.note(f"The last answer's code block names no file: say where it goes, as in {verb} 1 PATH."
                             if len(blocks) == 1 else
                             f"None of the last answer's {len(blocks)} code blocks names its file: give the files "
                             f"yourself, as in {verb} 1=src/app.py 2=tests/test_app.py.")
            return None
        return [(number, blocks[number - 1], *chosen[number]) for number in sorted(chosen)]

    def _several(self, every: bool, picks: list[tuple[int, str]], *, write: bool, typed: str = "all") -> None:
        """/code and /diff for blocks picked by number or ``all``: one block goes the usual way, several are
        one change (coding mode only)."""
        verb = "/code" if write else "/diff"
        plan = self._plan(every, picks, verb)
        if plan is None:
            return
        if len(plan) == 1:
            number, block, path, given = plan[0]
            if self.workspace is None and not given:
                self.screen.note(f"Code block {number} names {path}. Outside coding mode, say where it goes: "
                                 f"{verb} {number} PATH.")
                return
            if not given:
                self.screen.note(f"Code block {number} names {path}.")
            if not write:
                self._diff_one(number, block, path)
            elif self.workspace is not None:
                self._save_in_workspace(number, block.code, path, ask=not given)
            else:
                self._save_outside(number, block, path)
            return
        if self.workspace is None:
            self.screen.note(f"Several files in one change work in coding mode (asble code FOLDER), where every "
                             f"file must be inside the folder. Here, save one block at a time: {verb} N PATH.")
            return
        self._change(plan, write=write, verb=verb, typed=typed)

    def _change(self, plan: list[tuple[int, CodeBlock, str, bool]], *, write: bool, verb: str,
                typed: str = "all") -> None:
        """Several blocks to several files of the workspace as one change: every file is checked before
        anything is shown, every diff is shown, one yes writes them all, and a failure puts back what was
        written; the change is one /undo-write."""
        space = self.workspace
        assert space is not None
        files: list[tuple[int, str, Path, str, bytes | None]] = []  # (block, path in the folder, file, new text, old)
        seen: dict[Path, int] = {}
        for number, block, given, _by_owner in plan:
            try:
                target = space.writable(given)
                before = target.read_bytes() if target.exists() else None
            except (WorkspaceError, OSError) as exc:
                others = " ".join(f"{n}={shlex.quote(p)}" if by_owner else str(n)
                                  for n, _b, p, by_owner in plan if n != number)
                self.screen.error(f"Code block {number} ({given}): {exc}. Nothing was written"
                                  + (f"; to leave that block out: {verb} {others}" if others else "") + ".")
                return
            if target in seen:
                self.screen.error(f"Code blocks {seen[target]} and {number} both name {space.relative(target)}, so "
                                  f"nothing was written: pick one of them, as in {verb} {number}.")
                return
            seen[target] = number
            files.append((number, space.relative(target), target, block.code, before))
        changes = []
        for number, rel, target, code, before in files:
            if before == code.encode("utf-8"):
                self.screen.note(f"{rel} already holds exactly code block {number}; it stays as it is.")
                continue
            diff, added, removed = space.diff(target, code)
            changes.append((number, rel, target, code, before))
            lines = len(code.splitlines())
            what = f"+{added} -{removed} lines" if before is not None else f"a new file, {lines} line{'s' * (lines != 1)}"
            self.screen.note(f"Code block {number} -> {rel} ({what}):")
            self.screen.line(diff)
            if before is not None:
                old_lines, new_lines = len(before.splitlines()), len(code.splitlines())
                if old_lines >= 20 and new_lines * 2 < old_lines:
                    self.screen.warn(f"{rel} has {old_lines} lines and code block {number} has {new_lines}: if the "
                                     "block is only part of the file, saving it loses the rest.")
        if not changes:
            self.screen.note("Every file already holds exactly its code block: there is nothing to write.")
            return
        replaced = sum(1 for change in changes if change[4] is not None)
        if not replaced:
            summary = f"{len(changes)} new files"
        else:
            summary = _files(len(changes)) + (f" ({replaced} replaced, {len(changes) - replaced} new)"
                                              if replaced < len(changes) else "")
        if not write:
            self.screen.note(f"The change touches {summary}. Nothing was written: /code {typed} saves it, after one "
                             "yes.")
            return
        if not self.screen.confirm(f"Save this change to {summary}?"):
            self.screen.note("Nothing was written.")
            return
        for _number, rel, target, _code, before in changes:  # still as shown, or the yes was for something else
            try:
                now = target.read_bytes() if target.exists() else None
            except OSError:
                now = b""
            if now != before:
                self.screen.error(f"{rel} changed while the change was shown, so nothing was written: look at it "
                                  f"again with /diff and save it again.")
                return
        at, done = time.strftime("%H:%M:%S"), list[LastWrite]()
        for _number, rel, target, code, before in changes:
            try:
                target.write_text(code, encoding="utf-8")
                done.append(LastWrite(target, rel, before, target.read_bytes(), at))
            except OSError as exc:
                lost = self._put_back(done + [LastWrite(target, rel, before, b"", at)])
                self.screen.error(f"Could not save {rel}: {exc}. " + (
                    "The files saved before it were put back as they were, so nothing changed." if not lost
                    else f"Could not put back {_join(lost)}: look at them before you go on."))
                return
        self.last_write = done
        self.screen.ok(f"Saved the change to {summary}: {_join([rel for _n, rel, *_rest in changes])}. It was not run; "
                       "read it before you run it. /undo-write undoes the whole change.")

    @staticmethod
    def _put_back(writes: list[LastWrite]) -> list[str]:
        """Undo ``writes``, newest first, without asking (a change that failed half-way); returns the files that
        could not be put back."""
        lost = []
        for last in reversed(writes):
            try:
                if last.before is not None:
                    last.path.write_bytes(last.before)
                elif last.path.exists():
                    last.path.unlink()
            except OSError as exc:
                lost.append(f"{last.label} ({exc})")
        return lost

    def cmd_undo_write(self, arg: str) -> None:
        """Put back what the last /code or /save replaced, or remove the file it created (asks first); after a
        change to several files, all of them."""
        if not self.last_write:
            self.screen.note("No file was written since the chat started or since the last undo, so there is nothing "
                             "to undo.")
            return
        if len(self.last_write) > 1:
            self._undo_change(self.last_write)
            return
        last = self.last_write[0]
        try:  # in coding mode, still inside the workspace (links followed) and not a protected file
            target = self.workspace.writable(last.path) if self.workspace is not None else last.path
            now = target.read_bytes() if target.exists() else None
        except (OSError, WorkspaceError) as exc:
            self.screen.error(f"Cannot undo the write to {last.label}: {exc}")
            return
        if last.before is None and now is None:
            self.last_write = []
            self.screen.note(f"{last.label}, which the write at {last.at} created, no longer exists: nothing to undo.")
            return
        changed_since = now is not None and now != last.after
        if changed_since:
            self.screen.warn(f"{last.label} changed after the write at {last.at}: undoing the write also loses "
                             "those changes.")
        if last.before is None:
            question = f"Remove {last.label}, which the write at {last.at} created?"
        else:
            if now is not None:
                change, _added, _removed = file_diff(target, last.before.decode("utf-8", errors="replace"),
                                                     label=last.label)
                if change:
                    self.screen.line(change)
            question = f"Put back the content {last.label} had before the write at {last.at}?"
        # A delete, and an undo that loses edits made after the write, ask a second time: neither is kept anywhere.
        again: str | None
        if last.before is None:
            again = (f"Delete {last.label} for good, with the changes made to it after the write? They are not "
                     "kept anywhere." if changed_since else
                     f"Delete {last.label} for good? A deleted file cannot be brought back from the chat.")
        else:
            again = (f"Lose the changes made to {last.label} after the write at {last.at}? They are not kept "
                     "anywhere." if changed_since else None)
        if not self.screen.confirm(question) or (again is not None and not self.screen.confirm(again)):
            self.screen.note("Nothing was changed.")
            return
        try:
            if last.before is None:
                target.unlink()
            else:
                target.write_bytes(last.before)
        except OSError as exc:
            self.screen.error(f"Could not undo the write: {exc}")
            return
        self.last_write = []  # one level: the write before it is not kept
        self.screen.ok(f"Removed {last.label}." if last.before is None
                       else f"{last.label} has its content from before the write at {last.at} again.")

    def _undo_change(self, group: list[LastWrite]) -> None:
        """/undo-write after a change to several files: every file is checked first, what would change is shown,
        and one yes (two for a delete or for losing later edits) undoes them all."""
        at = group[0].at
        rows = []
        for last in group:
            try:
                target = self.workspace.writable(last.path) if self.workspace is not None else last.path
                now = target.read_bytes() if target.exists() else None
            except (OSError, WorkspaceError) as exc:
                self.screen.error(f"Cannot undo the change at {at}: {last.label}: {exc}. Nothing was changed.")
                return
            rows.append((last, target, now))
        todo = [(last, target, now) for last, target, now in rows if now != last.before]
        if not todo:
            self.last_write = []
            self.screen.note(f"The {_files(len(group))} the change at {at} wrote have their earlier content again, "
                             "or are gone: nothing to undo.")
            return
        removed = [last.label for last, _target, _now in todo if last.before is None]
        edited = [last.label for last, _target, now in todo if now is not None and now != last.after]
        for last, target, _now in todo:
            if last.before is None:
                self.screen.note(f"{last.label}: remove it (the change created it).")
                continue
            self.screen.note(f"{last.label}: put back its content from before the change.")
            diff, _added, _removed = file_diff(target, last.before.decode("utf-8", errors="replace"), label=last.label)
            if diff:
                self.screen.line(diff)
        if edited:
            self.screen.warn(f"{_join(edited)} changed after the change at {at}: undoing it also loses those changes.")
        put_back = len(todo) - len(removed)
        actions = ([f"put back {_files(put_back)}"] if put_back else []) + (
            [f"remove {_files(len(removed))}"] if removed else [])
        question = f"Undo the change at {at}: {' and '.join(actions)}?"
        if removed and edited:
            again: str | None = (f"Delete {_join(removed)} for good and lose the changes made to {_join(edited)} "
                                 f"after the change at {at}? Neither can be brought back from the chat.")
        elif removed:
            again = (f"Delete {_join(removed)} for good? A deleted file cannot be brought back from the chat."
                     if len(removed) == 1 else
                     f"Delete {_join(removed)} for good? Deleted files cannot be brought back from the chat.")
        elif edited:
            again = (f"Lose the changes made to {_join(edited)} after the change at {at}? They are not kept "
                     "anywhere.")
        else:
            again = None
        if not self.screen.confirm(question) or (again is not None and not self.screen.confirm(again)):
            self.screen.note("Nothing was changed.")
            return
        failed = []
        for last, target, _now in todo:
            try:
                if last.before is None:
                    target.unlink()
                else:
                    target.write_bytes(last.before)
            except OSError as exc:
                failed.append(f"{last.label} ({exc})")
        if failed:  # the change stays recorded: files already put back are skipped by the next /undo-write
            self.screen.error(f"Could not undo {_join(failed)}; the other files have their earlier content again. "
                              "/undo-write tries the rest again.")
            return
        self.last_write = []
        restored = [last.label for last, _target, _now in todo if last.before is not None]
        parts = ([f"{_join(restored)} {'has its' if put_back == 1 else 'have their'} earlier content again"]
                 if restored else []) + ([f"{_join(removed)} {'was' if len(removed) == 1 else 'were'} removed"]
                                         if removed else [])
        self.screen.ok(f"Undid the change at {at}: {', and '.join(parts)}.")

    def cmd_diff(self, arg: str) -> None:
        several = several_picks(arg)
        if several is not None:
            self._several(*several, write=False, typed=arg.strip())
            return
        parts = arg.split(maxsplit=1)
        number = parts[0] if parts and parts[0].isdigit() else None
        rest = parts[1] if number is not None and len(parts) > 1 else ("" if number is not None else arg)
        if not rest:
            self.screen.warn("Say which file to compare with: /diff [N] PATH (for example /diff app.py).")
            return
        picked = self._pick_block(number)
        if picked is None:
            return
        self._diff_one(*picked, rest)

    def _diff_one(self, index: int, block: CodeBlock, rest: str) -> None:
        """Show what saving code block ``index`` to ``rest`` would change; writes nothing."""
        try:
            if self.workspace is not None:  # coding mode: inside the workspace, never a file that holds secrets
                target = self.workspace.resolve(rest)
                if self.workspace.is_secret(target):
                    raise WorkspaceError(f"{self.workspace.relative(target)} usually holds secrets, so coding mode "
                                         "does not read it")
                label = self.workspace.relative(target)
            else:
                target = Path(rest).expanduser()
                label = str(target)
            if target.is_dir():
                raise WorkspaceError(f"{rest} is a folder; give a file name")
            change, added, removed = file_diff(target, block.code, label=label)
        except (WorkspaceError, OSError) as exc:
            self.screen.error(str(exc))
            return
        if not change:
            self.screen.note(f"{rest} already holds exactly code block {index}.")
            return
        self.screen.line(change)
        state = "a new file" if not target.exists() else f"+{added} -{removed} lines"
        self.screen.note(f"Code block {index} against {rest}: {state}. Nothing was written (/code {index} {rest} "
                         "saves it, after asking).")

    def cmd_ls(self, arg: str) -> None:
        if self.workspace is None:
            self.screen.note("/ls lists a coding workspace: start one with asble code FOLDER.")
            return
        try:
            rows, total = self.workspace.listing(arg or ".")
        except WorkspaceError as exc:
            self.screen.error(str(exc))
            return
        if not rows:
            self.screen.note("No files here.")
            return
        for rel, size, secret in rows:
            self.screen.line(f"  {rel}  ({size / 1024:.1f} KB)" + ("  [holds secrets: never attached]" if secret else ""))
        more = f"; {total - len(rows)} more not shown (/ls FOLDER lists one folder)" if total > len(rows) else ""
        where = self.workspace.relative(self.workspace.resolve(arg or "."))
        where = "the workspace" if where == "." else where
        self.screen.note(f"{total} file{'s' if total != 1 else ''} in {where}{more}. Attach one with /file PATH.")

    def cmd_map(self, arg: str) -> None:
        from foundation_model.app.project_map import MAP_LABEL, build_map, map_budget

        if self.workspace is None:
            self.screen.note("/map gives the model a short map of a coding workspace's files: start one with asble "
                             "code FOLDER.")
            return
        assert self.session is not None
        try:
            result = build_map(self.workspace, arg or ".", budget=map_budget(self.session.context))
        except WorkspaceError as exc:
            self.screen.error(str(exc))
            return
        if not result.files:
            self.screen.note(f"There is no file to map in {result.where} (/map leaves out dependency, build, "
                             "version-control and secret folders, and what Git ignores).")
            return
        for line in result.lines:
            self.screen.line(line)
        label = Path(MAP_LABEL)
        replaced = any(path == label for path, _block in self.pending)
        self.pending = [(path, block) for path, block in self.pending if path != label]
        self.pending.append((label, result.attachment()))
        self.screen.ok(f"Attached this map of {result.where} ({result.files:,} files in {result.folders:,} folders, "
                       f"{len(result.text):,} characters)" + ("; it replaces the map attached before" if replaced
                                                               else "") + ". It goes with your next message.")
        tokens, dropped = self.session.prompt_size("\n\n".join(block for _path, block in self.pending))
        if dropped:
            self.screen.warn(f"With what is attached, the next prompt is longer than the {self.session.context:,}-"
                             "token context, so older messages would be left out: /compact or /new makes room, and "
                             "/map FOLDER makes a smaller map.")
        else:
            self.screen.note(f"With it, the next prompt takes {tokens:,} of the {self.session.context:,} tokens "
                             "before you type.")

    def cmd_run(self, arg: str) -> None:
        from foundation_model.app.workspace_commands import (
            CommandError,
            allowed_commands,
            offered,
            run_command,
            sandbox_plan,
        )
        from foundation_model.services.paths import Home, PlatformError

        if self.workspace is None:
            self.screen.note("/run runs a command you allowed for a coding workspace (asble workspace allow FOLDER "
                             "NAME -- COMMAND, in a terminal); start one with asble code FOLDER.")
            return
        home = Home.of(self.store).root
        try:
            commands = allowed_commands(home, self.workspace.root)
        except PlatformError as exc:  # the file was changed by hand into something that does not parse
            self.screen.error(f"The allowed commands cannot be read, so /run runs nothing: {_one_line(str(exc), 300)}")
            return
        how = (f"Commands are allowed in a terminal, never from the chat: asble workspace allow "
               f"{self.workspace.root} NAME -- COMMAND")
        name = arg.strip()
        if not name:
            if not commands:
                self.screen.note(f"No command is allowed for this folder, so /run runs nothing. {how}.")
                return
            self.screen.table("Allowed commands", ["Name", "Command", "Time limit"],
                              [[c.name, c.text(), f"{c.timeout} s"] for c in commands.values()])
            self.screen.note("/run NAME shows the command and runs it after your yes.")
            return
        command = commands.get(name)
        if command is None:
            known = ", ".join(commands) or "none"
            self.screen.warn(f"{_one_line(name, 60)} is not a command allowed for this folder (allowed: {known}). "
                             f"{how}.")
            return
        try:
            program, dropped = offered(self.workspace, command)
        except CommandError as exc:
            self.screen.error(f"{command.name} cannot run: {exc}")
            self._command_audit(command, "refused", reason="program not found")
            return
        try:
            plan = sandbox_plan(self.workspace, command, program, home=home)
        except CommandError as exc:
            self.screen.error(f"{command.name} cannot run: {exc}")
            self._command_audit(command, "refused", reason="sandbox")
            return
        left_out = (f"; {len(dropped)} environment variable{'s' if len(dropped) != 1 else ''} that look like "
                    "credentials are left out" if dropped else "")
        question = (f"Run {command.text()} in {self.workspace.root} (it starts {program} "
                    f"{plan.describe(self.workspace.root)}; at most {command.timeout} s{left_out})?")
        try:
            yes = self.screen.confirm(question, default=False, stop=True)
        except (KeyboardInterrupt, EOFError):
            self._command_audit(command, "declined", reason="stopped")
            return
        if not yes:
            self.screen.note(f"{command.name} was not run.")
            self._command_audit(command, "declined")
            return
        self.screen.note(f"Running {command.name}... (Ctrl+C stops it)")
        try:
            result = run_command(self.workspace, command, program=program, plan=plan)  # as it was shown
        except CommandError as exc:
            self.screen.error(str(exc))
            self._command_audit(command, "refused", reason="did not start")
            return
        self._command_audit(command, "ran", exit_code=result.code, seconds=round(result.seconds, 1),
                            timed_out=result.timed_out, stopped=result.stopped, cut=result.cut_bytes > 0,
                            sandbox=result.sandboxed)
        if result.output.strip():
            self.screen.line(result.output.rstrip())
        notes = [f"{command.name} {result.ending()}"]
        if result.cut_bytes:
            notes.append(f"{result.cut_bytes} bytes of output in the middle are not shown")
        if result.left_running:
            notes.append("processes it started were still running and were stopped")
        if result.escaped:
            notes.append("a process it started left its process group and still runs: Asble cannot stop it")
        (self.screen.ok if result.ok else self.screen.warn)("; ".join(notes) + ".")
        if result.refused_in_sandbox:
            self.screen.note(f"It ran in a sandbox, and something was refused to it. If it needs a file or folder "
                             f"outside {self.workspace.root}, or the network, allow it again in a terminal with "
                             f"--read PATH, --write PATH or --network (asble workspace allow {self.workspace.root} "
                             f"{command.name} --read PATH -- {command.text()}).")
        if not result.output.strip():
            return
        try:
            attach = self.screen.confirm("Attach this output to your next message, so the model sees it?",
                                         default=False)
        except (KeyboardInterrupt, EOFError):
            attach = False
        if attach:
            self.pending.append((Path(f"output of run {command.name}"), result.attachment(command)))
            self.screen.ok("Attached; it goes with your next message.")

    def _command_audit(self, command: Any, decision: str, **fields: Any) -> None:
        """A ``command_run`` audit entry: the folder, the command's name and what happened, never the output."""
        from foundation_model.services.audit import AuditLog
        from foundation_model.services.paths import Home

        assert self.workspace is not None
        try:
            AuditLog(Home.of(self.store).audit_dir).event("command_run", folder=str(self.workspace.root),
                                                          command=command.name, decision=decision, **fields)
        except OSError as exc:
            if not self._audit_warned:
                self._audit_warned = True
                self.screen.warn(f"The audit log could not be written ({_one_line(str(exc), 160)}).")

    def cmd_git(self, arg: str) -> None:
        from foundation_model.app.git_view import GitError

        if self.workspace is None:
            self.screen.note("/git shows the Git status and changes of a coding workspace: start one with asble code "
                             "FOLDER.")
            return
        what, _, rest = arg.strip().partition(" ")
        what, rest = what.lower(), rest.strip()
        try:
            if what in ("", "status") and not rest:
                self._git_status()
            elif what == "diff":
                self._git_diff(rest)
            else:
                self.screen.warn("Use /git status, or /git diff [PATH] for what changed since the last commit. /git "
                                 "only shows: it changes nothing.")
        except (GitError, WorkspaceError) as exc:
            self.screen.error(str(exc))

    def _git_status(self) -> None:
        from foundation_model.app.git_view import git_status

        assert self.workspace is not None
        status = git_status(self.workspace)
        if not status.total:
            self.screen.note(f"{status.branch} Nothing changed in this folder since the last commit.")
            return
        rows = [[change.path + (f" (from {change.old_path})" if change.old_path else "")
                 + ("  [holds secrets: contents never shown]" if change.secret else ""),
                 change.staged, change.not_staged] for change in status.changes]
        self.screen.table("Git status", ["File", "Staged", "Not staged"], rows)
        more = (f"; {status.total - len(rows)} more not shown (git status in a terminal lists them all)"
                if status.total > len(rows) else "")
        more += "; the list was cut, it is very long" if status.cut else ""
        self.screen.note(f"{status.branch} {status.total} changed file{'s' if status.total != 1 else ''} in this "
                         f"folder{more}. /git diff shows the changes.")

    def _git_diff(self, path: str) -> None:
        from foundation_model.app.git_view import git_diff

        assert self.workspace is not None
        diff = git_diff(self.workspace, path or None)
        where = f" in {path}" if path else ""
        if not diff.files:
            self.screen.note(f"Nothing changed{where} since the last commit. New files that are not added yet are "
                             "not compared: /git status lists them.")
            return
        if diff.text:
            self.screen.line(diff.text)
        notes = [f"{diff.files} changed file{'s' if diff.files != 1 else ''}{where} since the last commit, staged "
                 "or not"]
        if diff.more_lines:
            notes.append(f"{diff.more_lines} more lines not shown (/git diff PATH shows one file)")
        if diff.cut:
            notes.append("the changes were cut, they are very long")
        if diff.secret:
            names = ", ".join(diff.secret[:5]) + (f" and {len(diff.secret) - 5} more" if len(diff.secret) > 5 else "")
            notes.append(f"the contents of {names} are not shown: such files usually hold secrets")
        self.screen.note("; ".join(notes) + ". Nothing was changed; new files that are not added yet are not "
                         "compared.")

    def cmd_copy(self, arg: str) -> None:
        assert self.session is not None
        if arg.strip():
            if not arg.strip().isdigit():
                self.screen.warn("Use /copy for the whole answer or /copy N for code block N.")
                return
            picked = self._pick_block(arg.strip())
            if picked is None:
                return
            text, what = picked[1].code, f"code block {picked[0]}"
        else:
            turn = self.session.last_answer()
            if turn is None:
                self.screen.note("Nothing to copy yet.")
                return
            text, what = turn.answer, "the last answer"
        if len(text) > MAX_COPY_CHARS or not self.screen.rich:
            self.screen.warn("Cannot copy here; use /save or /code instead.")
            return
        payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
        self.screen.console.file.write(f"\x1b]52;c;{payload}\x07")
        self.screen.console.file.flush()
        self.screen.ok(f"Copied {what} (if your terminal lets programs set the clipboard; otherwise use /save).")

    def cmd_retry(self, arg: str) -> None:
        assert self.session is not None
        turn = self.session.undo()
        if turn is None:
            self.screen.note("Nothing to retry yet.")
            return
        self.send_again(turn)

    def send_again(self, turn: Turn) -> None:
        from foundation_model.core.errors import FoundationModelError

        assert self.model is not None and self.session is not None
        try:
            self._converse(turn.user, turn.typed)
        except FoundationModelError as exc:
            self.screen.error(str(exc))
        except KeyboardInterrupt:
            self.screen.note("■ stopped")

    def cmd_undo(self, arg: str) -> None:
        assert self.session is not None
        turn = self.session.undo()
        if turn is None:
            self.screen.note("Nothing to undo.")
        else:
            preview = turn.typed.strip().splitlines()[0][:60] if turn.typed.strip() else ""
            self.screen.ok(f"Forgot the last exchange (\"{preview}\").")

    def cmd_stats(self, arg: str) -> None:
        assert self.session is not None and self.model is not None
        turn = next((t for t in reversed(self.session.turns) if t.stats.prompt_tokens), None)
        pairs = [("model", f"{self.model.label} ({self.model.title}), {self.model.precision}"),
                 ("context", f"{self.session.context_used():,} of {self.session.context:,} tokens used"),
                 ("exchanges", str(len(self.session.exchanges))),
                 ("sampling", _sampling_text(self.session.config))]
        if self.session.summary:
            replaced = len(self.session.compacted)
            pairs.insert(3, ("summary", f"{replaced} earlier exchange{'s' if replaced != 1 else ''} replaced by a "
                                        f"{len(self.session.summary.split())}-word summary (/compact)"))
        if turn is not None:
            stats = turn.stats
            pairs += [("last prompt", f"{stats.prompt_tokens:,} tokens, {stats.reused_tokens:,} reused from the "
                                      f"previous turn, {stats.read_tokens:,} read at {stats.reading_tokens_per_second:,.0f}/s"),
                      ("last answer", f"{stats.completion_tokens:,} tokens at {speed(stats.tokens_per_second)}/s"
                                      + (f", {stats.thinking_seconds:.1f} s of it thinking" if turn.reasoning else ""))]
        self.screen.panel("Statistics", pairs)

    def cmd_theme(self, arg: str) -> None:
        from foundation_model.app.render import (
            DEFAULT_THEME,
            THEME_ENV,
            THEME_HELP,
            THEME_SETTING,
            THEMES,
            resolve_theme,
        )

        current = getattr(self.screen, "theme", DEFAULT_THEME)
        choice = arg.strip().lower()
        if not choice:
            self.screen.note(f"Theme: {current}.  /theme NAME chooses one, now and for later chats: "
                             + "; ".join(f"{name}: {THEME_HELP[name]}" for name in THEMES) + ".  For one run: "
                             f"asble --theme NAME, or {THEME_ENV}=NAME.")
            return
        if choice not in THEMES:
            self.screen.warn(f"No theme {arg.strip()!r}: choose {', '.join(THEMES[:-1])} or {THEMES[-1]}.")
            return
        settings = self.store.load_settings()
        # Saved only when it differs from the one chosen without a setting (on a terminal that reports
        # a light background, that is the light theme).
        automatic, _ = resolve_theme(None, {}, {k: v for k, v in os.environ.items() if k != THEME_ENV})
        if choice == automatic:
            settings.pop(THEME_SETTING, None)
        else:
            settings[THEME_SETTING] = choice
        self.store.save_settings(settings)
        self.screen.set_theme(choice)
        self.screen.ok(f"Theme {choice}, now and in later chats.")
        if not getattr(self.screen, "rich", False):
            self.screen.note("This output is plain text, without colours; the theme is used where Asble draws its "
                             "screen in a terminal.")
        chosen = os.environ.get(THEME_ENV, "").strip().lower()
        if chosen in THEMES and chosen != choice:
            self.screen.note(f"{THEME_ENV}={chosen} is set, and while it is, later chats use that theme instead.")

    def cmd_tools(self, arg: str) -> None:
        assert self.model is not None and self.session is not None
        choice = arg.strip().lower()
        if choice in ("on", "off"):
            if choice == "on" and not self.session.takes_tools:
                self.screen.warn(f"{self.model.label} cannot be given tools: its chat format has no tool-call markers.")
                return
            self.tools_on = choice == "on"
            self._apply_tools()
            if self.tools_on:
                self.screen.ok("Tools on. The model may ask for one; each call is shown and runs only after you say yes."
                               + (" " + _SANDBOXED_FILE_TOOLS if self.workspace is not None and _file_tools_sandboxed()
                                  else ""))
            else:
                self.screen.ok("Tools off: the model is not told about them.")
            return
        if choice:
            self.screen.warn("Use /tools, /tools on or /tools off.")
            return
        tools = self.tools = self.tools or self._make_tools()  # kept, and closed when the chat ends
        state = "on" if self.tools_on else ("off" if self.session.takes_tools else f"off ({self.model.label} cannot take them)")
        notes = ["Local and read-only. The model only asks; each call runs after you say yes."]
        if self.workspace is not None and _file_tools_sandboxed():
            notes.append(_SANDBOXED_FILE_TOOLS)
        self.screen.panel(f"Tools: {state}", [(name, description) for name, description in tools.describe()],
                          notes=notes)

    def cmd_info(self, arg: str) -> None:
        from foundation_model.app.commands import model_pairs

        assert self.model is not None and self.session is not None
        pairs = model_pairs(self.model.entry, path=self.model.path, training=self.model.training,
                            precision=self.model.precision, weights_bytes=self.model.weights_bytes)
        if self.model.adapter:
            pairs.append(("adapter", f"{self.model.adapter.get('name')} ({self.model.adapter.get('path')})"))
        pairs.append(("system prompt", self.session.system or "(none)"))
        self.screen.panel(f"{self.model.label} · {self.model.title}", pairs,
                          notes=["Runs on this computer's CPU with Asble's own engine; nothing is sent anywhere."])


_SANDBOXED_FILE_TOOLS = "The file tools run in a sandbox that can read only this folder."


def _file_tools_sandboxed() -> bool:
    """True when coding mode's file tools run in a sandbox here (Linux with Landlock and seccomp)."""
    from foundation_model.services import sandbox

    return sandbox.support().available


def _one_line(text: str, limit: int) -> str:
    """Model-written text for one line of the screen: whitespace collapsed, control characters shown as ?."""
    text = "".join(ch if ch.isprintable() else "?" for ch in " ".join(str(text).split()))
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _short(tokens: int) -> str:
    return f"{tokens / 1000:.1f}k" if tokens >= 1000 else str(tokens)


def _sampling_text(config: Any) -> str:
    if config is None:
        return "-"
    if config.greedy:
        return "greedy (always the most likely token)"
    return (f"temperature {config.temperature:g}, top-p {config.top_p:g}, top-k {config.top_k}, "
            f"repetition penalty {config.repetition_penalty:g}, up to {config.max_new_tokens:,} tokens")
