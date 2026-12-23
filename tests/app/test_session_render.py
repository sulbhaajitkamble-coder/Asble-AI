"""The conversation engine and the answer view: reasoning, prompt reuse, stopping, code blocks, files."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Any

import pytest

from foundation_model.app.session import ChatSession, ThinkSplitter, code_blocks, read_attachment, transcript_markdown
from foundation_model.conversation.context_manager import FitReport
from foundation_model.generation.streaming import StreamChunk


# ---------------------------------------------------------------------------------- a scripted runtime
class FakeTemplate:
    format_name = "chatml"

    def __init__(self, thinking: str = "none") -> None:
        self.thinking = thinking
        self.think = thinking != "none"

    @property
    def generation_prefix(self) -> str:
        if self.thinking == "always":
            return "<|im_start|>assistant\n<think>\n"
        if self.thinking == "hybrid" and not self.think:
            return "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return "<|im_start|>assistant\n"

    def set_thinking(self, enabled: bool) -> None:
        self.think = enabled


class FakeRuntime:
    """Replies with scripted text, in small pieces, like a model would stream it."""

    def __init__(self, replies: list[Any], thinking: str = "none") -> None:
        self.replies = list(replies)
        self.template = FakeTemplate(thinking)
        self.max_seq_len = 4096
        self.chat_settings: dict[str, Any] = {"thinking": thinking, "kind": "chat",
                                              "sampling": {"temperature": 0.6, "top_p": 0.95}}
        self.conversations: list[list[Any]] = []

    def prepare_chat(self, messages: list[Any], config: Any) -> tuple[list[int], FitReport, Any]:
        self.conversations.append(messages)
        ids = list(range(sum(len(m.content) for m in messages)))
        return ids, FitReport(prompt_tokens=len(ids)), config

    def stream_prepared(self, ids: list[int], config: Any, *, prompt_cache: Any = None, prefill_chunk: int = 256,
                        on_prefill: Any = None) -> Any:
        reply = self.replies.pop(0)
        pieces = reply if isinstance(reply, list) else [reply[i:i + 3] for i in range(0, len(reply), 3)]

        def stream() -> Any:
            if on_prefill is not None:
                on_prefill(len(ids), len(ids))
            for count, piece in enumerate(pieces, 1):
                if piece is KeyboardInterrupt:
                    raise KeyboardInterrupt
                yield StreamChunk(text=piece, completion_tokens=count)
            yield StreamChunk(text="", finish_reason="stop", completion_tokens=len(pieces))

        return stream()

    def status(self) -> Any:
        return type("Status", (), {"weights_trained": True, "warning": None})()


class Collect:
    def __init__(self) -> None:
        self.reads: list[tuple[int, int]] = []
        self.thoughts: list[str] = []
        self.answers: list[str] = []

    def reading(self, done: int, total: int) -> None:
        self.reads.append((done, total))

    def thinking(self, text: str) -> None:
        self.thoughts.append(text)

    def answer(self, text: str) -> None:
        self.answers.append(text)


# ---------------------------------------------------------------------------------- reasoning
def _split(mode: str, pieces: list[str]) -> tuple[str, str]:
    splitter = ThinkSplitter(mode)
    out = [p for piece in pieces for p in splitter.feed(piece)] + splitter.flush()
    return ("".join(t for k, t in out if k == "thinking"), "".join(t for k, t in out if k == "answer"))


def test_reasoning_and_answer_are_separated_even_when_markers_are_split_across_pieces() -> None:
    assert _split("thinking", ["Let me", " see.</th", "ink>\n\nThe answer", " is 4."]) == (
        "Let me see.", "The answer is 4.")
    assert _split("maybe", ["\n<th", "ink>\nhmm</think>", "\n\nFour."]) == ("\nhmm", "Four.")
    assert _split("maybe", ["  Four", " is right."]) == ("", "Four is right.")  # it chose not to think
    assert _split("answer", ["\n\n", "Hello <think> stays text"]) == ("", "Hello <think> stays text")
    assert _split("thinking", ["never finished </thi"]) == ("never finished </thi", "")
    with pytest.raises(ValueError):
        ThinkSplitter("sometimes")


# ---------------------------------------------------------------------------------- the conversation
def test_a_conversation_keeps_raw_replies_shows_reasoning_and_counts_time() -> None:
    runtime = FakeRuntime(["Two plus two.</think>\n\nIt is **4**.", "Quick.</think>Sure: 5."], thinking="always")
    session = ChatSession(runtime, label="r1", config=None, system="Be brief.", context=2048)
    assert runtime.max_seq_len == 2048 and session.thinking_mode == "always"
    sink = Collect()
    turn = session.ask("What is 2+2?", sink)
    assert "".join(sink.thoughts) == "Two plus two." and "".join(sink.answers) == "It is **4**."
    assert turn.kept and not turn.stopped and turn.reasoning == "Two plus two." and turn.answer == "It is **4**."
    assert turn.stats.finish_reason == "stop" and turn.stats.completion_tokens > 0 and sink.reads
    session.ask("And 2+3?", typed="And 2+3?")
    history = runtime.conversations[-1]
    assert [m.role for m in history] == ["system", "user", "assistant", "user"]
    assert history[2].content == "Two plus two.</think>\n\nIt is **4**."  # the template drops the reasoning
    assert session.last_answer().answer == "Sure: 5."
    markdown = transcript_markdown(session)
    assert "## You" in markdown and "What is 2+2?" in markdown and "<summary>Reasoning</summary>" in markdown
    assert session.undo().typed == "And 2+3?" and len(session.exchanges) == 1
    session.new()
    assert session.exchanges == [] and session.context_used() == 0


def test_hybrid_models_switch_thinking_and_others_refuse() -> None:
    hybrid = ChatSession(FakeRuntime(["<think>a</think>b", "plain"], thinking="hybrid"), label="t", config=None,
                         system=None, context=1024)
    assert hybrid.thinking and hybrid.ask("x").reasoning == "a"
    assert hybrid.set_thinking(False) and not hybrid.thinking and hybrid.ask("y").answer == "plain"
    plain = ChatSession(FakeRuntime([]), label="p", config=None, system=None, context=1024)
    assert not plain.set_thinking(True) and plain.thinking_mode == "none"


def test_ctrl_c_keeps_what_was_written_and_a_reply_with_no_answer_is_not_kept() -> None:
    runtime = FakeRuntime([["Half an ", "answer", KeyboardInterrupt], ["thinking only", KeyboardInterrupt]],
                          thinking="always")
    session = ChatSession(runtime, label="m", config=None, system=None, context=1024)
    runtime.template.thinking = "none"
    first = session.ask("one")
    assert first.stopped and first.kept and first.answer == "Half an answer"
    runtime.template.thinking = "always"
    second = session.ask("two")
    assert second.stopped and not second.kept and second.reasoning == "thinking only"
    assert [t.answer for t in session.exchanges] == ["Half an answer"]


# ---------------------------------------------------------------------------------- code and files
def test_code_blocks_are_found_in_order_with_their_language() -> None:
    text = ("Run this:\n\n```python\nprint('hi')\n```\n\nthen\n\n~~~bash\nls -l\n~~~\n\n"
            "````md\n```js\nnested()\n```\n````\n\n```\nunclosed = True")
    blocks = code_blocks(text)
    assert [(b.language, b.code) for b in blocks] == [
        ("python", "print('hi')\n"), ("bash", "ls -l\n"), ("md", "```js\nnested()\n```\n"), ("", "unclosed = True\n")]
    assert code_blocks("no code here") == []


def test_attachments_must_be_small_utf8_text_files(tmp_path: Path) -> None:
    source = tmp_path / "app.py"
    source.write_text("def f():\n    return '```'\n")
    path, block = read_attachment(source)
    assert path == source and block.startswith("File `app.py`:\n````python\n") and block.endswith("\n````")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02")
    (tmp_path / "latin.txt").write_bytes("caf\xe9".encode("latin-1"))
    (tmp_path / "big.txt").write_text("x" * 2000)
    for name, message in (("blob.bin", "binary"), ("latin.txt", "UTF-8"), ("missing.txt", "not a file"), (".", "not a file")):
        with pytest.raises(ValueError, match=message):
            read_attachment(tmp_path / name)
    with pytest.raises(ValueError, match="up to 1 KB"):
        read_attachment(tmp_path / "big.txt", limit=1024)


# ---------------------------------------------------------------------------------- the answer view
def test_markdown_blocks_split_at_blank_lines_but_never_inside_code() -> None:
    from foundation_model.app.render import MarkdownBlocks

    blocks = MarkdownBlocks()
    done = []
    for piece in ["# Title\n\nFirst para", "graph.\n\n```py\nx = 1\n\ny = 2\n", "```\n\nLast"]:
        done += blocks.feed(piece)
    assert done == ["# Title", "First paragraph.", "```py\nx = 1\n\ny = 2\n```"]
    assert blocks.tail == "Last" and not blocks.in_code
    assert blocks.finish() == "Last"


def test_reply_view_prints_reasoning_summary_header_formatted_answer_and_footer() -> None:
    from foundation_model.app.render import ReplyView, make_console

    console = make_console(record=True, force_terminal=False, color_system="truecolor", width=80, file=io.StringIO())
    with ReplyView(console, title="think") as view:
        view.reading(100, 400)
        view.thinking("Check the sum first.")
        for piece in ["The sum:\n\n", "```python\nprint(2 + 2)\n```", "\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nDone."]:
            view.answer(piece)
        view.finish("  wrote 9 tokens")
    text = console.export_text()
    for expected in ("▸ Thought for", "/think show", "◆ think", "The sum:", "print(2 + 2)", "Done.", "wrote 9 tokens"):
        assert expected in text, expected
    assert "```" not in text and text.index("◆ think") < text.index("The sum:") < text.index("print(2 + 2)")


def test_welcome_panel_lists_the_model_and_the_honest_notes() -> None:
    from foundation_model.app.render import make_console, welcome_panel

    console = make_console(record=True, force_terminal=False, width=100, file=io.StringIO())
    console.print(welcome_panel("big", "Qwen3-4B-Instruct-2507", "by the Qwen team", "Apache-2.0", ["bf16 · 8.0 GB"],
                                ["WARNING: random weights", "Runs on this computer."], "/help commands", warn=True))
    text = console.export_text()
    assert "◆ Asble" in text and "Qwen3-4B-Instruct-2507" in text and "WARNING: random weights" in text


# ---------------------------------------------------------------------------------- a real (tiny) model
def test_tiny_model_reuses_the_prompt_and_recovers_from_ctrl_c(tiny_store: Any) -> None:
    from foundation_model.app.chat import ChatOptions, generation_config, load_model
    from foundation_model.app.screen import PlainScreen

    screen = PlainScreen(out=io.StringIO(), err=io.StringIO(), stdin=io.StringIO(), interactive=False)
    options = ChatOptions(greedy=True, max_new_tokens=4, threads=1)
    loaded = load_model(tiny_store, tiny_store.get("think"), options, screen)
    session = ChatSession(loaded.runtime, label="think", config=generation_config(loaded, options, thinking=True),
                          system="You are a test.", context=1024, prefill_chunk=8)
    first = session.ask("hello")
    assert first.stats.prompt_tokens > 8 and first.stats.reused_tokens == 0

    class StopWhileReading(Collect):
        def reading(self, done: int, total: int) -> None:
            raise KeyboardInterrupt

    stopped = session.ask("stop me", StopWhileReading())
    assert stopped.stopped and not stopped.kept
    result: dict[str, Any] = {}
    worker = threading.Thread(target=lambda: result.setdefault("turn", session.ask("hello again")))
    worker.start()
    worker.join(120)  # the model lock was released, so another thread can use the model
    assert "turn" in result, "the model stayed locked after Ctrl+C"
    assert result["turn"].stats.reused_tokens > 0  # the system prompt and template were not read again
