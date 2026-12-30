"""One conversation with one loaded model: turns, reasoning, prompt reuse and statistics.

This module knows nothing about the screen.  The terminal interface and the plain-text one both
drive a :class:`ChatSession` and receive the streamed reply through a :class:`TurnSink`.

* **Reasoning.**  "Thinking" models write their reasoning between ``<think>`` and ``</think>``
  before the answer.  :class:`ThinkSplitter` separates the two as the text streams in, so the
  interface can show the reasoning dimmed and the answer as formatted text.
* **History.**  Each exchange keeps the model's raw output.  The chat template removes the
  reasoning of earlier turns when it renders the next prompt, exactly as the publisher's template
  does, so earlier reasoning costs no context.
* **Prompt reuse.**  A :class:`~foundation_model.generation.engine.PromptCache` keeps the keys and
  values of the previous turn, so the model reads only the new part of the conversation.
* **Never executed.**  Code in answers is text.  :func:`code_blocks` finds it so the user can save
  a block to a file they name; nothing here runs it.
* **Tools.**  With tools described (:attr:`ChatSession.tool_definitions`), a reply that asks for
  tools leaves its turn waiting with the calls in ``turn.pending``.  The chat asks the owner about
  each call; :meth:`ChatSession.answer_tools` gives the model the results and streams its next reply.
  Nothing in this module runs a tool.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from foundation_model.conversation.chatml import THINK_END, THINK_START, ToolCallStreamSplitter, parse_tool_calls_text
from foundation_model.conversation.messages import Message, ToolCall

__all__ = ["MAX_ATTACHMENT_BYTES", "ChatSession", "CodeBlock", "ThinkSplitter", "ToolStep", "Turn", "TurnSink",
           "TurnStats", "code_blocks", "read_attachment", "transcript_markdown"]

MAX_ATTACHMENT_BYTES = 256 * 1024
PREFILL_CHUNK = 256  # prompt tokens read per model call (progress is reported between calls)
# /compact: the model is asked for a summary of the exchanges before the last one
COMPACT_INSTRUCTION = ("Summarise the conversation below so that an assistant can continue it without the messages: "
                       "what the user wants, the facts, names and numbers they gave, what was answered or decided, "
                       "and any open question. Write only the summary, in at most 120 words.")
COMPACT_MAX_NEW_TOKENS = 320
COMPACT_THINKING_TOKENS = 1536  # a model that always reasons first needs room for its reasoning too
COMPACT_MESSAGE_CHARS = 4000  # each message is cut to this length in the request for a summary
SUMMARY_NOTE = "Summary of the earlier conversation (written by the assistant; it can leave out details):"


class TurnSink(Protocol):
    """Receives one reply as it is produced."""

    def reading(self, done: int, total: int) -> None: ...  # prompt tokens read so far

    def thinking(self, text: str) -> None: ...  # more reasoning

    def answer(self, text: str) -> None: ...  # more answer


class _NullSink:
    def reading(self, done: int, total: int) -> None:
        pass

    def thinking(self, text: str) -> None:
        pass

    def answer(self, text: str) -> None:
        pass


def _partial_suffix(text: str, marker: str) -> int:
    """Length of the longest end of ``text`` that is a proper beginning of ``marker``."""
    for size in range(min(len(marker) - 1, len(text)), 0, -1):
        if marker.startswith(text[-size:]):
            return size
    return 0


class ThinkSplitter:
    """Splits a streamed reply into reasoning and answer.

    ``mode`` is how the reply starts: ``"answer"`` (no reasoning expected), ``"thinking"`` (the
    prompt already opened the reasoning, as for DeepSeek-R1 and Qwen3-Thinking), or ``"maybe"``
    (a hybrid model with thinking on, whose reply starts with ``<think>`` when it reasons).
    Markers split across stream chunks are handled.
    """

    def __init__(self, mode: str = "answer") -> None:
        if mode not in ("answer", "thinking", "maybe"):
            raise ValueError("mode must be answer, thinking or maybe")
        self.state = mode
        self._pending = ""
        self._answer_started = False
        self.reasoning: list[str] = []
        self.answer_parts: list[str] = []

    def feed(self, text: str) -> list[tuple[str, str]]:
        """``(kind, text)`` pieces, kind ``"thinking"`` or ``"answer"``, for the new ``text``."""
        out: list[tuple[str, str]] = []
        buf = self._pending + text
        self._pending = ""
        while buf:
            if self.state == "maybe":
                stripped = buf.lstrip()
                if not stripped or (len(stripped) < len(THINK_START) and THINK_START.startswith(stripped)):
                    self._pending = buf  # whitespace, or what may still become <think>
                    break
                if stripped.startswith(THINK_START):
                    buf, self.state = stripped[len(THINK_START):], "thinking"
                else:
                    self.state = "answer"
                continue
            if self.state == "thinking":
                index = buf.find(THINK_END)
                if index >= 0:
                    self._emit(out, "thinking", buf[:index])
                    buf, self.state = buf[index + len(THINK_END):], "answer"
                    continue
                keep = _partial_suffix(buf, THINK_END)
                self._emit(out, "thinking", buf[:len(buf) - keep])
                self._pending = buf[len(buf) - keep:]
                break
            if not self._answer_started:
                buf = buf.lstrip()
                if not buf:
                    break
                self._answer_started = True
            self._emit(out, "answer", buf)
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        """Whatever was held back, at the end of the reply."""
        pending, self._pending = self._pending, ""
        out: list[tuple[str, str]] = []
        if pending:
            kind = "thinking" if self.state == "thinking" else "answer"
            self._emit(out, kind, pending if kind == "thinking" else pending.lstrip())
        return out

    def _emit(self, out: list[tuple[str, str]], kind: str, text: str) -> None:
        if text:
            out.append((kind, text))
            (self.reasoning if kind == "thinking" else self.answer_parts).append(text)

    @property
    def reasoning_text(self) -> str:
        return "".join(self.reasoning).strip()

    @property
    def answer_text(self) -> str:
        return "".join(self.answer_parts).rstrip()


@dataclass
class TurnStats:
    prompt_tokens: int = 0  # the whole prompt
    reused_tokens: int = 0  # of which kept from the previous turn (not read again)
    completion_tokens: int = 0
    reading_seconds: float = 0.0  # reading the prompt
    writing_seconds: float = 0.0  # writing the reply
    thinking_seconds: float = 0.0  # of which reasoning
    finish_reason: str | None = None
    dropped_messages: int = 0  # older messages left out to fit the context
    truncated_message: bool = False  # the start of the last message was cut to fit the context
    context_limit: int = 0
    rounds: int = 0  # model replies in this turn: more than one when it asked for tools
    earlier_read_tokens: int = 0  # read in the rounds before the last
    earlier_completion_tokens: int = 0  # written in the rounds before the last

    @property
    def read_tokens(self) -> int:
        return self.earlier_read_tokens + max(0, self.prompt_tokens - self.reused_tokens)

    @property
    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.writing_seconds if self.writing_seconds > 0 else 0.0

    @property
    def reading_tokens_per_second(self) -> float:
        return self.read_tokens / self.reading_seconds if self.reading_seconds > 0 else 0.0

    @property
    def context_used(self) -> int:
        return self.prompt_tokens + self.completion_tokens - self.earlier_completion_tokens


@dataclass
class ToolStep:
    """One reply in which the model asked for tools: its reasoning, the text around the calls, the
    calls, and what came back (one ``ToolResult`` per call; a call that did not run has one too)."""

    reasoning: str
    text: str
    calls: list[ToolCall]
    results: list[Any] = field(default_factory=list)

    @property
    def content(self) -> str:
        """The reply as the conversation keeps it, without the calls (they travel as ``tool_calls``)."""
        return (f"{THINK_START}\n{self.reasoning}\n{THINK_END}\n\n" if self.reasoning else "") + self.text

    def messages(self) -> list[Message]:
        return [Message("assistant", self.content, tool_calls=list(self.calls)),
                *(result.to_message() for result in self.results)]


@dataclass
class Turn:
    user: str  # what was sent to the model (attached files included)
    typed: str = ""  # what the user typed
    raw: str = ""  # the model's output as it was generated (reasoning included)
    reasoning: str = ""
    answer: str = ""
    model: str = ""
    stats: TurnStats = field(default_factory=TurnStats)
    stopped: bool = False  # Ctrl-C
    kept: bool = False  # part of the conversation (a reply with no answer is not kept)
    steps: list[ToolStep] = field(default_factory=list)  # replies that asked for tools, before the answer
    pending: ToolStep | None = None  # the model asked for tools and waits for their results
    tool_errors: list[str] = field(default_factory=list)  # calls in the last reply that could not be read


@dataclass
class CodeBlock:
    language: str
    code: str
    path: str = ""  # the file the answer names for the block, "" for none (see code_blocks)


_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*([^\s`]*)([^\n]*)$")
# A file named without an extension that is still clearly a file name.
_BARE_FILES = frozenset({"makefile", "dockerfile", "containerfile", "procfile", "gemfile", "rakefile", "jenkinsfile",
                         "vagrantfile", "justfile", "brewfile", "podfile", "license", "readme"})
_PATH_WORD = re.compile(r"^(?:\.{1,2}/|/)?[\w@+.\-]+(?:/[\w@+.\-]+)*$")
_INFO_KEY = re.compile(r"""\b(?:title|file|filename|path|name)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s"'{}]+))""", re.I)
_LEAD = re.compile(r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)")
_LABEL = re.compile(r"^(?:file(?:name)?|path)\s*:\s*", re.I)
_TICKED_END = re.compile(r"`([^`\s]+)`\s*:?\s*$")
_COMMENT = re.compile(r"^\s*(?:#|//|--|;|/\*|<!--)\s*(?:(?:file(?:name)?|path)\s*:\s*)?(\S+?)\s*(?:\*/|-->)?\s*$", re.I)
_NOT_FILES = frozenset({"diff", "patch", "udiff"})  # a diff describes a change; it is not the file's new text


def looks_like_path(word: str) -> bool:
    """True for a word that reads as a file's path (``src/app.py``, ``.gitignore``, ``Makefile``)."""
    if not word or len(word) > 200 or "://" in word or word.startswith("-") or not _PATH_WORD.match(word):
        return False
    name = word.rsplit("/", 1)[-1]
    if name in ("", ".", ".."):
        return False
    stem, dot, extension = name.rpartition(".")
    if dot and any(c.isalpha() for c in extension) and (stem or name.startswith(".")):
        return True
    return name.lower() in _BARE_FILES or "/" in word.strip("./")


def _info_path(language: str, rest: str) -> tuple[str, str]:
    """``(language, path)`` from a fence's info string: ``python src/app.py``, ``python:src/app.py``,
    ``python title="src/app.py"`` or just ``src/app.py``."""
    head, colon, tail = language.partition(":")
    if colon and looks_like_path(tail):
        return head, tail
    if looks_like_path(language) and ("/" in language or "." in language):  # not a bare tag such as dockerfile
        return _LANGUAGES.get(Path(language).suffix.lower(), ""), language
    keyed = _INFO_KEY.search(rest)
    if keyed:
        value = next(group for group in keyed.groups() if group)
        return language, value if looks_like_path(value) else ""
    words = rest.split()
    first = words[0].strip("\"'{}").rstrip(":") if words else ""
    return language, first if looks_like_path(first) else ""


def _line_path(line: str) -> str:
    """The path a line names when it is only a path (``**src/app.py**``, ``### app.py``, ``File: `app.py```), or
    ends with one in backticks (``Create `src/app.py`:``); otherwise ""."""
    text = _LEAD.sub("", line.strip())
    plain = _LABEL.sub("", text.strip("*`: \t")).strip("*`: \t")
    if looks_like_path(plain):
        return plain
    match = _TICKED_END.search(text.rstrip("*").rstrip())
    return match.group(1) if match and looks_like_path(match.group(1)) else ""


def _comment_path(first_line: str) -> str:
    """The path a block's first line names when it is a comment holding only a path: ``# app.py``,
    ``// file: src/app.js``, ``<!-- index.html -->``; otherwise ""."""
    match = _COMMENT.match(first_line)
    return match.group(1) if match and looks_like_path(match.group(1)) else ""


def code_blocks(markdown: str) -> list[CodeBlock]:
    """The fenced code blocks of a Markdown text, in order (an unclosed last block counts).

    Each block's ``path`` is the file the answer names for it, if any: the fence's info string
    (``python src/app.py``), else a first-line comment that holds only a path (``# src/app.py``),
    else the line just before the fence (one blank line may come between) when that line is only a
    path (``**src/app.py**``) or ends with one in backticks (``Create `src/app.py`:``).  A ``diff``
    block names no file.  Only a name: whether the file may be written is checked when it is saved.
    """
    blocks: list[CodeBlock] = []
    fence: str | None = None
    language, named, near, lines = "", "", "", list[str]()
    recent: list[str] = []  # the last two lines outside a block
    for line in markdown.splitlines():
        match = _FENCE.match(line)
        if fence is None:
            if match:
                fence, lines = match.group(1), []
                language, named = _info_path(match.group(2), match.group(3))
                before = recent[-1] if recent and recent[-1].strip() else (recent[-2] if len(recent) > 1 else "")
                near = _line_path(before) if before.strip() else ""
            else:
                recent = (recent + [line])[-2:]
            continue
        stripped = line.strip()
        if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
            blocks.append(_block(language, lines, named, near))
            fence, recent = None, []
        else:
            lines.append(line)
    if fence is not None and lines:
        blocks.append(_block(language, lines, named, near))
    return blocks


def _block(language: str, lines: list[str], named: str, near: str) -> CodeBlock:
    """``named``: the path in the fence's info string; ``near``: the one the line before the fence names."""
    path = "" if language.lower() in _NOT_FILES else (named or (_comment_path(lines[0]) if lines else "") or near)
    return CodeBlock(language, "\n".join(lines) + "\n", path)


_LANGUAGES = {".py": "python", ".js": "javascript", ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx", ".rs": "rust",
              ".go": "go", ".java": "java", ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cs": "csharp",
              ".rb": "ruby", ".php": "php", ".sh": "bash", ".ps1": "powershell", ".sql": "sql", ".html": "html",
              ".css": "css", ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".md": "markdown",
              ".kt": "kotlin", ".swift": "swift", ".lua": "lua", ".r": "r", ".txt": ""}


def read_attachment(path: str | Path, *, limit: int = MAX_ATTACHMENT_BYTES,
                    label: str | None = None) -> tuple[Path, str]:
    """A text file to attach to the next message, as ``(path, fenced Markdown)``.

    Only regular files of at most ``limit`` bytes that decode as UTF-8 text are accepted; the
    text stays on this computer (it is read by the local model).  ``label`` names the file in the
    message (coding mode gives its path in the workspace); by default its name.
    """
    file = Path(path).expanduser()
    if not file.is_file():
        raise ValueError(f"{file} is not a file")
    size = file.stat().st_size
    if size > limit:
        raise ValueError(f"{file} is {size / 1024:.0f} KB; files up to {limit // 1024} KB can be attached")
    data = file.read_bytes()
    if b"\x00" in data:
        raise ValueError(f"{file} looks like a binary file, not text")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{file} is not UTF-8 text") from exc
    fence = "````" if "```" in text else "```"
    language = _LANGUAGES.get(file.suffix.lower(), "")
    return file, f"File `{label or file.name}`:\n{fence}{language}\n{text.rstrip()}\n{fence}"


class ChatSession:
    """A conversation with the model a :class:`~foundation_model.runtime.inference.InferenceRuntime` holds."""

    def __init__(self, runtime: Any, *, label: str, config: Any, system: str | None, context: int,
                 prefill_chunk: int = PREFILL_CHUNK) -> None:
        from foundation_model.generation.engine import PromptCache

        self.runtime = runtime
        self.label = label
        self.config = config  # GenerationConfig
        self.system = system  # None: no system message (the publisher's default, if any, applies)
        self.turns: list[Turn] = []
        self.prompt_cache = PromptCache()
        self.prefill_chunk = prefill_chunk
        self.context = context
        self.tool_definitions: list[dict[str, Any]] | None = None  # described to the model when set (/tools on)
        self.summary: str | None = None  # /compact: what the model wrote about the exchanges it replaced
        self.compacted: list[Turn] = []  # those exchanges, kept for /save but no longer sent to the model
        runtime.max_seq_len = context

    # ------------------------------------------------------------------ settings
    @property
    def thinking_mode(self) -> str:
        """``none``, ``hybrid`` (can be switched) or ``always``."""
        return str(getattr(self.runtime.template, "thinking", "none"))

    @property
    def thinking(self) -> bool:
        return bool(getattr(self.runtime.template, "think", False))

    def set_thinking(self, enabled: bool) -> bool:
        """Turn reasoning on or off; only hybrid models can switch (returns whether it applied)."""
        if self.thinking_mode != "hybrid":
            return False
        self.runtime.template.set_thinking(enabled)
        return True

    def _reply_mode(self) -> str:
        prefix = str(getattr(self.runtime.template, "generation_prefix", ""))
        if prefix.rstrip().endswith(THINK_START):
            return "thinking"
        if self.thinking_mode == "hybrid" and self.thinking:
            return "maybe"
        return "answer"

    # ------------------------------------------------------------------ conversation
    @property
    def exchanges(self) -> list[Turn]:
        return [turn for turn in self.turns if turn.kept]

    @property
    def takes_tools(self) -> bool:
        """Whether the model's chat format has tool-call markers (it can be given tools and their results)."""
        return bool(getattr(getattr(self.runtime, "template", None), "supports_tools", False))

    def messages(self, user_text: str) -> list[Message]:
        messages = [Message("system", self.system)] if self.system else []
        steps = self.takes_tools  # a format without tool markers (DeepSeek-R1) gets each answer without its tool steps
        for turn in self.exchanges:
            messages.append(Message("user", turn.user))
            for step in turn.steps if steps else ():
                messages += step.messages()
            messages.append(Message("assistant", turn.raw))
        messages.append(Message("user", user_text))
        if self.summary:  # with the system prompt, or before the first message when there is none
            note = f"{SUMMARY_NOTE}\n{self.summary}"
            if self.system:
                messages[0] = Message("system", f"{self.system}\n\n{note}")
            else:
                index = next(i for i, message in enumerate(messages) if message.role == "user")
                messages[index] = Message("user", f"{note}\n\n{messages[index].content}")
        return messages

    def _conversation(self, turn: Turn) -> list[Message]:
        """The conversation so far, ending with ``turn``'s question and its tool rounds."""
        messages = self.messages(turn.user)
        for step in turn.steps:
            messages += step.messages()
        return messages

    def new(self) -> None:
        self.turns.clear()
        self.summary, self.compacted = None, []
        self.prompt_cache.clear()

    def compact(self, sink: TurnSink | None = None, *, keep_last: int = 1,
                max_new_tokens: int = COMPACT_MAX_NEW_TOKENS) -> Compaction | None:
        """Ask the model for a short summary of every exchange but the last ``keep_last`` and send
        that summary instead of them from now on.  The exchanges are kept in :attr:`compacted` (for
        ``/save``); an earlier summary is summarised again with them.  Returns None when there is
        nothing to summarise.  A stopped or empty summary changes nothing (``changed`` is False), nor
        does one that would make the conversation longer, unless messages were already being left out
        to fit the context (then the summary stands for them)."""
        kept = self.exchanges
        old = kept[:max(0, len(kept) - keep_last)]
        if not old:
            return None
        before, overflowed = self.prompt_size()
        parts = [f"Earlier summary: {self.summary}"] if self.summary else []
        for turn in old:
            parts += [f"User: {_cut(turn.user, COMPACT_MESSAGE_CHARS)}", f"Assistant: {_cut(turn.answer, COMPACT_MESSAGE_CHARS)}"]
        request = Turn(user="\n\n".join(parts), typed="/compact", model=self.label)
        messages = [Message("system", COMPACT_INSTRUCTION), Message("user", request.user)]
        saved = self.tool_definitions, self.config, self.thinking
        self.tool_definitions = None  # no tool calls in a summary
        if self.thinking_mode == "always":
            max_new_tokens = max(max_new_tokens, COMPACT_THINKING_TOKENS)
        if self.config is not None:  # greedy: the most likely summary
            self.config = self.config.updated(do_sample=False, max_new_tokens=max_new_tokens)
        self.set_thinking(False)  # a hybrid model answers straight away (the others are unchanged)
        try:
            self._round(request, messages, sink or _NullSink())
        finally:
            self.tool_definitions, self.config = saved[0], saved[1]
            self.set_thinking(saved[2])
        summary = request.answer.strip()
        outcome = Compaction(summary=summary, replaced=0, turn=request, changed=False, before_tokens=before,
                             after_tokens=before, overflowed=overflowed)
        if request.stopped or not summary or request.pending is not None:
            return outcome
        previous = self.turns, self.compacted, self.summary
        gone = {id(turn) for turn in old}
        self.turns = [turn for turn in self.turns if id(turn) not in gone]
        self.compacted, self.summary = [*self.compacted, *old], summary
        outcome.after_tokens = self.prompt_size()[0]
        if outcome.after_tokens >= before and not overflowed:  # no shorter: keep the messages themselves
            self.turns, self.compacted, self.summary = previous
            outcome.longer = True
            return outcome
        self.prompt_cache.clear()  # the conversation's start has changed
        outcome.replaced, outcome.changed = len(old), True
        return outcome

    def undo(self) -> Turn | None:
        """Forget the last exchange (returns it)."""
        for index in range(len(self.turns) - 1, -1, -1):
            if self.turns[index].kept:
                return self.turns.pop(index)
        return None

    def last_answer(self) -> Turn | None:
        for turn in reversed(self.turns):
            if turn.answer:
                return turn
        return None

    def context_used(self) -> int:
        last = self.exchanges[-1] if self.exchanges else None
        return last.stats.context_used if last else 0

    def prompt_size(self, user_text: str = "") -> tuple[int, bool]:
        """The length in tokens of the prompt the next message ``user_text`` would be sent in, and
        whether older messages (or the start of the message) had to be left out to fit the context."""
        messages = self.messages(user_text)
        if self.tool_definitions:
            ids, report, _config = self.runtime.prepare_chat(messages, self.config, tools=self.tool_definitions)
        else:
            ids, report, _config = self.runtime.prepare_chat(messages, self.config)
        return len(ids), bool(report.dropped_messages or getattr(report, "truncated_last_message", False))

    # ------------------------------------------------------------------ asking
    def ask(self, text: str, sink: TurnSink | None = None, *, typed: str | None = None) -> Turn:
        """Send ``text`` and stream the reply into ``sink``.  Ctrl-C stops the reply and keeps
        what was written; a reply with no answer at all is not added to the conversation.

        When the reply asks for tools, the turn waits: ``turn.pending`` holds the calls, and
        :meth:`answer_tools` or :meth:`drop_tools` continues it."""
        turn = Turn(user=text, typed=typed if typed is not None else text, model=self.label)
        self._round(turn, self.messages(text), sink or _NullSink())
        self.turns.append(turn)
        return turn

    def answer_tools(self, turn: Turn, results: Sequence[Any], sink: TurnSink | None = None) -> Turn:
        """Give the model the results of the calls it asked for (one ``ToolResult`` per call, in
        order; a call that did not run has one saying so) and stream its next reply."""
        step = turn.pending
        if step is None:
            raise ValueError("this turn is not waiting for tool results")
        if [result.call_id for result in results] != [call.id for call in step.calls]:
            raise ValueError("one result is needed for each call, in the order of the calls")
        step.results = list(results)
        turn.steps.append(step)
        turn.pending = None
        turn.raw = turn.reasoning = turn.answer = ""  # the reply with the calls is kept in the step
        self._round(turn, self._conversation(turn), sink or _NullSink())
        return turn

    def drop_tools(self, turn: Turn) -> Turn:
        """End a turn that waits for tool results without them: the text the model wrote around
        its calls becomes its answer, and the calls are forgotten."""
        step, turn.pending = turn.pending, None
        if step is not None:
            turn.raw, turn.reasoning, turn.answer = step.content, step.reasoning, step.text
        turn.kept = bool(turn.answer.strip()) or bool(turn.steps)
        return turn

    def _round(self, turn: Turn, messages: list[Message], sink: TurnSink) -> None:
        """One reply of the model to ``messages``, streamed into ``sink`` and recorded in ``turn``."""
        tools = self.tool_definitions or None
        if tools:
            ids, report, chat_config = self.runtime.prepare_chat(messages, self.config, tools=tools)
        else:
            ids, report, chat_config = self.runtime.prepare_chat(messages, self.config)
        stats = turn.stats
        if stats.rounds:
            stats.earlier_read_tokens, stats.earlier_completion_tokens = stats.read_tokens, stats.completion_tokens
        stats.rounds += 1
        stats.prompt_tokens, stats.dropped_messages = len(ids), report.dropped_messages
        stats.truncated_message = bool(getattr(report, "truncated_last_message", False))
        stats.context_limit = self.context
        splitter = ThinkSplitter(self._reply_mode())
        calls = ToolCallStreamSplitter() if tools else None  # a call is read, never shown as text
        raw: list[str] = []
        written = 0
        started = time.monotonic()
        marks: dict[str, float] = {}

        def on_prefill(done: int, total: int) -> None:
            if done >= total:
                marks.setdefault("read", time.monotonic())
            sink.reading(done, total)

        def deliver(pieces: Sequence[tuple[str, str]]) -> None:
            for kind, piece in pieces:
                if kind == "thinking":
                    sink.thinking(piece)
                    continue
                if splitter.reasoning and "answer" not in marks:
                    marks["answer"] = time.monotonic()
                shown = calls.feed(piece) if calls is not None else piece
                if shown:
                    sink.answer(shown)

        stream = self.runtime.stream_prepared(ids, chat_config, prompt_cache=self.prompt_cache,
                                              prefill_chunk=self.prefill_chunk, on_prefill=on_prefill)
        try:
            with closing(stream):
                for chunk in stream:
                    marks.setdefault("read", time.monotonic())
                    raw.append(chunk.text)
                    deliver(splitter.feed(chunk.text))
                    written = chunk.completion_tokens or written
                    if chunk.finish_reason:
                        stats.finish_reason = chunk.finish_reason
        except KeyboardInterrupt:
            turn.stopped = True
        deliver(splitter.flush())
        found: list[ToolCall] = []
        if calls is not None:
            rest, found, turn.tool_errors = calls.finish()
            if rest:
                sink.answer(rest)
        ended = time.monotonic()
        read_at = marks.get("read", ended)
        stats.reading_seconds += read_at - started
        stats.writing_seconds += max(0.0, ended - read_at)
        if splitter.reasoning:
            stats.thinking_seconds += marks.get("answer", ended) - read_at
        stats.completion_tokens += written
        stats.reused_tokens = min(self.prompt_cache.reused_tokens, stats.prompt_tokens)
        turn.raw, turn.reasoning, turn.answer = "".join(raw), splitter.reasoning_text, splitter.answer_text
        if found:
            turn.pending = ToolStep(reasoning=turn.reasoning, text=parse_tool_calls_text(turn.answer)[0], calls=found)
            turn.answer, turn.kept = turn.pending.text, False
            if turn.stopped:  # stopped by the owner: the calls are not offered
                self.drop_tools(turn)
            return
        turn.kept = bool(turn.answer.strip()) or bool(turn.steps)


@dataclass
class Compaction:
    """What :meth:`ChatSession.compact` did."""

    summary: str
    replaced: int  # exchanges the summary now stands for
    turn: Turn  # the request for the summary (its statistics; ``stopped`` after Ctrl-C)
    changed: bool
    before_tokens: int = 0  # the prompt for the next message, before and after
    after_tokens: int = 0
    overflowed: bool = False  # messages were being left out to fit the context before
    longer: bool = False  # not used: the conversation would have been no shorter with it


def _cut(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " [...]"


def _result_line(result: Any, limit: int = 300) -> str:
    text = " ".join(str(result.content).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def transcript_markdown(session: ChatSession, *, title: str = "Asble conversation") -> str:
    """The conversation as Markdown, for ``/save``."""
    from foundation_model.app.tools import call_text

    lines = [f"# {title}", "", f"Model: {session.label}. Generated on this computer by an open model; "
             "check anything important.", ""]
    if session.system:
        lines += ["**System prompt:** " + session.system, ""]
    turns = [*session.compacted, *session.exchanges]
    for position, turn in enumerate(turns):
        if session.summary and position == len(session.compacted):
            lines += ["> **Summary** written by the model with /compact, sent in place of the messages above "
                      "(it can leave out details):", ">", *[f"> {line}" if line else ">" for line in
                                                           session.summary.splitlines()], ""]
        lines += ["## You", "", turn.typed.strip(), "", f"## {turn.model}", ""]
        for step in turn.steps:
            if step.text.strip():
                lines += [step.text.strip(), ""]
            for call, result in zip(step.calls, step.results, strict=True):  # one result per call (answer_tools)
                lines += [f"> Tool: `{call_text(call)}` → {_result_line(result)}", ""]
        if turn.reasoning:
            lines += ["<details><summary>Reasoning</summary>", "", turn.reasoning, "", "</details>", ""]
        lines += [turn.answer.strip() + (" *(stopped)*" if turn.stopped else ""), ""]
    return "\n".join(lines).rstrip() + "\n"
