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
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from foundation_model.conversation.chatml import THINK_END, THINK_START
from foundation_model.conversation.messages import Message

__all__ = ["MAX_ATTACHMENT_BYTES", "ChatSession", "CodeBlock", "ThinkSplitter", "Turn", "TurnSink", "TurnStats",
           "code_blocks", "read_attachment", "transcript_markdown"]

MAX_ATTACHMENT_BYTES = 256 * 1024
PREFILL_CHUNK = 256  # prompt tokens read per model call (progress is reported between calls)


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
    context_limit: int = 0

    @property
    def read_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.reused_tokens)

    @property
    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.writing_seconds if self.writing_seconds > 0 else 0.0

    @property
    def reading_tokens_per_second(self) -> float:
        return self.read_tokens / self.reading_seconds if self.reading_seconds > 0 else 0.0

    @property
    def context_used(self) -> int:
        return self.prompt_tokens + self.completion_tokens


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


@dataclass
class CodeBlock:
    language: str
    code: str


_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*([^\s`]*)[^\n]*$")


def code_blocks(markdown: str) -> list[CodeBlock]:
    """The fenced code blocks of a Markdown text, in order (an unclosed last block counts)."""
    blocks: list[CodeBlock] = []
    fence: str | None = None
    language, lines = "", list[str]()
    for line in markdown.splitlines():
        match = _FENCE.match(line)
        if fence is None:
            if match:
                fence, language, lines = match.group(1), match.group(2), []
            continue
        stripped = line.strip()
        if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
            blocks.append(CodeBlock(language, "\n".join(lines) + "\n"))
            fence = None
        else:
            lines.append(line)
    if fence is not None and lines:
        blocks.append(CodeBlock(language, "\n".join(lines) + "\n"))
    return blocks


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

    def messages(self, user_text: str) -> list[Message]:
        messages = [Message("system", self.system)] if self.system else []
        for turn in self.exchanges:
            messages += [Message("user", turn.user), Message("assistant", turn.raw)]
        messages.append(Message("user", user_text))
        return messages

    def new(self) -> None:
        self.turns.clear()
        self.prompt_cache.clear()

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

    # ------------------------------------------------------------------ asking
    def ask(self, text: str, sink: TurnSink | None = None, *, typed: str | None = None) -> Turn:
        """Send ``text`` and stream the reply into ``sink``.  Ctrl-C stops the reply and keeps
        what was written; a reply with no answer at all is not added to the conversation."""
        sink = sink or _NullSink()
        turn = Turn(user=text, typed=typed if typed is not None else text, model=self.label)
        ids, report, chat_config = self.runtime.prepare_chat(self.messages(text), self.config)
        stats = turn.stats
        stats.prompt_tokens, stats.dropped_messages = len(ids), report.dropped_messages
        stats.context_limit = self.context
        splitter = ThinkSplitter(self._reply_mode())
        raw: list[str] = []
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
                else:
                    if splitter.reasoning and "answer" not in marks:
                        marks["answer"] = time.monotonic()
                    sink.answer(piece)

        stream = self.runtime.stream_prepared(ids, chat_config, prompt_cache=self.prompt_cache,
                                              prefill_chunk=self.prefill_chunk, on_prefill=on_prefill)
        try:
            with closing(stream):
                for chunk in stream:
                    marks.setdefault("read", time.monotonic())
                    raw.append(chunk.text)
                    deliver(splitter.feed(chunk.text))
                    stats.completion_tokens = chunk.completion_tokens or stats.completion_tokens
                    if chunk.finish_reason:
                        stats.finish_reason = chunk.finish_reason
        except KeyboardInterrupt:
            turn.stopped = True
        deliver(splitter.flush())
        ended = time.monotonic()
        read_at = marks.get("read", ended)
        stats.reading_seconds = read_at - started
        stats.writing_seconds = max(0.0, ended - read_at)
        if splitter.reasoning:
            stats.thinking_seconds = marks.get("answer", ended) - read_at
        stats.reused_tokens = min(self.prompt_cache.reused_tokens, stats.prompt_tokens)
        turn.raw, turn.reasoning, turn.answer = "".join(raw), splitter.reasoning_text, splitter.answer_text
        turn.kept = bool(turn.answer.strip())
        self.turns.append(turn)
        return turn


def transcript_markdown(session: ChatSession, *, title: str = "Asble conversation") -> str:
    """The conversation as Markdown, for ``/save``."""
    lines = [f"# {title}", "", f"Model: {session.label}. Generated on this computer by an open model; "
             "check anything important.", ""]
    if session.system:
        lines += ["**System prompt:** " + session.system, ""]
    for turn in session.exchanges:
        lines += ["## You", "", turn.typed.strip(), "", f"## {turn.model}", ""]
        if turn.reasoning:
            lines += ["<details><summary>Reasoning</summary>", "", turn.reasoning, "", "</details>", ""]
        lines += [turn.answer.strip() + (" *(stopped)*" if turn.stopped else ""), ""]
    return "\n".join(lines).rstrip() + "\n"
