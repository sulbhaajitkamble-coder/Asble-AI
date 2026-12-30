"""/compact: the model summarises the earlier exchanges, and the summary is sent in their place.

The model's words are scripted: these tests check what is sent, kept, saved and said, never how
good a summary a real model writes.  The scripted runtime counts one token per character."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from test_session_render import Collect, FakeRuntime

import foundation_model.app.chat as chat_module
from foundation_model.app.catalog import resolve
from foundation_model.app.chat import ChatApp, ChatOptions, LoadedModel
from foundation_model.app.screen import PlainScreen
from foundation_model.app.session import (
    COMPACT_INSTRUCTION,
    COMPACT_MAX_NEW_TOKENS,
    COMPACT_THINKING_TOKENS,
    SUMMARY_NOTE,
    ChatSession,
    transcript_markdown,
)
from foundation_model.conversation.context_manager import FitReport
from foundation_model.generation.config import GenerationConfig

SUMMARY = "The user is planning a trip to Lyon in May and asked about trains from Paris (about two hours)."
MORE = (" In May the markets, the old town and the banks of the Rhône and the Saône are at their best, and the "
        "evenings are long and warm enough to eat outside; book a table at a bouchon for the local dishes.")


def long(text: str) -> str:
    """An answer long enough that a summary of it is shorter."""
    return text + MORE


class RecordingRuntime(FakeRuntime):
    """Also records how each prompt was prepared, and can report a cut or overflowing prompt."""

    def __init__(self, replies: list[Any], thinking: str = "none") -> None:
        super().__init__(replies, thinking)
        self.prepared: list[dict[str, Any]] = []
        self.cut_summary_request = False
        self.conversation_overflows = False

    def prepare_chat(self, messages: list[Any], config: Any, *, tools: Any = None) -> tuple[list[int], FitReport, Any]:  # type: ignore[override]
        request = messages[0].content == COMPACT_INSTRUCTION
        self.prepared.append({"think": self.template.think, "tools": tools, "config": config, "summary_request": request})
        ids, report, config = super().prepare_chat(messages, config)
        report.truncated_last_message = self.cut_summary_request and request
        report.dropped_messages = 3 if self.conversation_overflows and not request else 0
        return ids, report, config


def _requests(runtime: RecordingRuntime) -> list[list[Any]]:
    """The requests for a summary that were sent (the conversation is also measured, before and after)."""
    return [c for c in runtime.conversations if c[0].content == COMPACT_INSTRUCTION]


def _talk(session: ChatSession, *questions: str) -> None:
    for question in questions:
        assert session.ask(question).kept


# ------------------------------------------------------------------------------------------- the session
def test_the_summary_is_sent_in_place_of_the_earlier_exchanges_and_they_are_kept_for_save() -> None:
    a1, a2 = long("Lyon is lovely in May."), long("The train takes about two hours.")
    runtime = RecordingRuntime([a1, a2, "Book ahead.", SUMMARY, "Yes: the TGV from Gare de Lyon."])
    session = ChatSession(runtime, label="medium", config=None, system="Be brief.", context=4096)
    _talk(session, "I am going to Lyon in May.", "How long is the train from Paris?", "Any tips?")
    first, second, third = session.exchanges
    shown = Collect()
    result = session.compact(shown)
    assert result is not None and result.changed and result.replaced == 2 and result.summary == SUMMARY
    assert result.after_tokens < result.before_tokens and not result.overflowed and not result.longer
    assert "".join(shown.answers) == SUMMARY  # the summary is shown as the model writes it
    (request,) = _requests(runtime)
    assert [m.role for m in request] == ["system", "user"]
    assert request[1].content == (f"User: I am going to Lyon in May.\n\nAssistant: {a1}\n\n"
                                  f"User: How long is the train from Paris?\n\nAssistant: {a2}")
    assert session.exchanges == [third] and session.compacted == [first, second] and session.summary == SUMMARY
    session.ask("Is there a direct train?")
    sent = runtime.conversations[-1]
    assert [m.role for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[0].content == f"Be brief.\n\n{SUMMARY_NOTE}\n{SUMMARY}"
    assert [m.content for m in sent[1:]] == ["Any tips?", "Book ahead.", "Is there a direct train?"]
    saved = transcript_markdown(session)  # every exchange, with the summary where it took their place
    positions = [saved.index(text) for text in ("I am going to Lyon", "How long is the train", "**Summary**",
                                                SUMMARY, "Any tips?", "Is there a direct train?")]
    assert positions == sorted(positions) and "it can leave out details" in saved


def test_a_second_compact_summarises_the_first_summary_with_the_next_exchanges() -> None:
    runtime = RecordingRuntime([long("A1"), long("A2"), "S1", long("A3"), "S2", "A4"])
    session = ChatSession(runtime, label="medium", config=None, system="Be brief.", context=4096)
    _talk(session, "Q1", "Q2")
    assert session.compact() is not None and session.summary == "S1"
    _talk(session, "Q3")
    result = session.compact()
    assert result is not None and result.changed and result.replaced == 1 and session.summary == "S2"
    assert _requests(runtime)[-1][1].content == f"Earlier summary: S1\n\nUser: Q2\n\nAssistant: {long('A2')}"
    assert [t.typed for t in session.compacted] == ["Q1", "Q2"] and [t.typed for t in session.exchanges] == ["Q3"]
    session.ask("Q4")
    assert runtime.conversations[-1][0].content.endswith(f"{SUMMARY_NOTE}\nS2")
    session.new()  # a new conversation forgets the summary too
    assert session.summary is None and session.compacted == [] and session.exchanges == []


def test_without_a_system_prompt_the_summary_goes_before_the_first_message() -> None:
    runtime = RecordingRuntime([long("A1"), long("A2"), SUMMARY, "A3"])
    session = ChatSession(runtime, label="r1", config=None, system=None, context=4096)  # e.g. DeepSeek-R1
    _talk(session, "Q1", "Q2")
    assert session.compact() is not None
    session.ask("Q3")
    sent = runtime.conversations[-1]
    assert [m.role for m in sent] == ["user", "assistant", "user"]
    assert sent[0].content == f"{SUMMARY_NOTE}\n{SUMMARY}\n\nQ2" and session.exchanges[0].user == "Q2"


def test_keep_last_zero_summarises_everything_and_nothing_to_summarise_returns_none() -> None:
    runtime = RecordingRuntime([long("A1"), SUMMARY, "A2"])
    session = ChatSession(runtime, label="medium", config=None, system="Be brief.", context=4096)
    assert session.compact() is None  # no conversation yet
    _talk(session, "Q1")
    assert session.compact() is None  # the last exchange stays as it is: nothing earlier
    result = session.compact(keep_last=0)
    assert result is not None and result.replaced == 1 and session.exchanges == []
    session.ask("Q2")
    assert [m.role for m in runtime.conversations[-1]] == ["system", "user"]
    assert runtime.conversations[-1][0].content.endswith(SUMMARY)


@pytest.mark.parametrize("reply", [["A sum", KeyboardInterrupt], "   \n"])
def test_a_stopped_or_empty_summary_changes_nothing(reply: Any) -> None:
    runtime = RecordingRuntime([long("A1"), long("A2"), reply, "A3"])
    session = ChatSession(runtime, label="medium", config=None, system="Be brief.", context=4096)
    _talk(session, "Q1", "Q2")
    before = list(session.exchanges)
    result = session.compact()
    assert result is not None and not result.changed and result.replaced == 0 and not result.longer
    assert result.turn.stopped == isinstance(reply, list)
    assert session.exchanges == before and session.summary is None and session.compacted == []
    session.ask("Q3")
    assert [m.content for m in runtime.conversations[-1]] == ["Be brief.", "Q1", long("A1"), "Q2", long("A2"), "Q3"]


def test_a_summary_no_shorter_than_the_messages_is_not_used_unless_messages_were_being_left_out() -> None:
    wordy = "To sum up, the user said yes and then said no, which is to say the answers were short. " * 3
    runtime = RecordingRuntime(["Yes.", "No.", wordy, "Fine."])
    session = ChatSession(runtime, label="medium", config=None, system="Be brief.", context=4096)
    _talk(session, "Q1", "Q2")
    result = session.compact()
    assert result is not None and result.longer and not result.changed and result.replaced == 0
    assert result.after_tokens >= result.before_tokens
    assert session.summary is None and session.compacted == [] and [t.typed for t in session.exchanges] == ["Q1", "Q2"]
    session.ask("Q3")
    assert [m.content for m in runtime.conversations[-1]] == ["Be brief.", "Q1", "Yes.", "Q2", "No.", "Q3"]
    runtime.replies = [wordy]
    runtime.conversation_overflows = True  # older messages no longer fit: the summary stands for them
    result = session.compact()
    assert result is not None and result.changed and result.overflowed and session.summary == wordy.strip()


def test_the_summary_is_greedy_short_without_tools_or_reasoning_and_the_settings_come_back() -> None:
    config = GenerationConfig(max_new_tokens=900, do_sample=True, temperature=0.7)
    runtime = RecordingRuntime(["<think>\nok\n</think>\n\n" + long("A1"), "<think>\nok\n</think>\n\n" + long("A2"),
                                SUMMARY, "A3"], thinking="hybrid")
    session = ChatSession(runtime, label="think", config=config, system="Be brief.", context=4096)
    _talk(session, "Q1", "Q2")
    tools = [{"type": "function", "function": {"name": "calculator"}}]
    session.tool_definitions = tools
    result = session.compact()
    assert result is not None and result.changed and result.summary == SUMMARY
    index = next(i for i, p in enumerate(runtime.prepared) if p["summary_request"])
    request = runtime.prepared[index]
    assert request["tools"] is None and request["think"] is False
    assert request["config"].max_new_tokens == COMPACT_MAX_NEW_TOKENS and request["config"].greedy
    sizes = [runtime.prepared[index - 1], runtime.prepared[index + 1]]  # measured as it is sent: with the tools
    assert all(p["tools"] is tools and p["config"] is config and p["think"] is True for p in sizes)
    assert session.config is config and session.thinking and session.tool_definitions is tools
    session.tool_definitions = None
    session.ask("Q3")
    assert runtime.prepared[-1]["think"] is True and runtime.prepared[-1]["config"] is config


def test_a_model_that_always_reasons_gets_room_for_it_and_only_its_answer_is_the_summary() -> None:
    config = GenerationConfig(max_new_tokens=900)
    runtime = RecordingRuntime(["Fine.</think>" + long("A1"), "Fine.</think>" + long("A2"),
                                "Let me sum up.</think>\n\n" + SUMMARY], thinking="always")
    session = ChatSession(runtime, label="r1", config=config, system=None, context=4096)
    _talk(session, "Q1", "Q2")
    result = session.compact()
    assert result is not None and result.changed and result.summary == SUMMARY
    assert result.turn.reasoning == "Let me sum up."
    request = next(p for p in runtime.prepared if p["summary_request"])
    assert request["config"].max_new_tokens == COMPACT_THINKING_TOKENS
    assert "Fine." not in _requests(runtime)[0][1].content  # the request has the answers, not the reasoning


def test_long_messages_are_cut_in_the_request_and_a_cut_request_is_reported() -> None:
    runtime = RecordingRuntime(["A1", "A2", SUMMARY])
    runtime.cut_summary_request = True
    session = ChatSession(runtime, label="medium", config=None, system="Be brief.", context=4096)
    _talk(session, "x" * 9000, "Q2")
    result = session.compact()
    assert result is not None and result.changed and result.turn.stats.truncated_message
    request = _requests(runtime)[0][1].content
    assert request.startswith("User: " + "x" * 4000 + " [...]\n\nAssistant: A1") and len(request) < 4100


# ------------------------------------------------------------------------------------------- the chat
@pytest.fixture()
def model(monkeypatch: pytest.MonkeyPatch) -> RecordingRuntime:
    runtime = RecordingRuntime([])
    runtime.chat_settings = resolve("qwen2.5-1.5b").chat_settings()

    def load(store: Any, installed: Any, options: Any, screen: Any) -> LoadedModel:
        entry = installed.catalog
        return LoadedModel(name=installed.name, label=entry.aliases[0], path=installed.path, entry=entry,
                           runtime=runtime, precision="bf16", weights_bytes=10**6, load_seconds=0.1, training={})

    monkeypatch.setattr(chat_module, "load_model", load)
    return runtime


def _chat(store: Any, lines: list[str]) -> tuple[ChatApp, str]:
    screen = PlainScreen(out=io.StringIO(), err=io.StringIO(), stdin=io.StringIO("\n".join(lines) + "\n"),
                         interactive=True)
    app = ChatApp(store, screen, ChatOptions(threads=1))
    app.open(store.get("medium"))
    assert app.run() == 0
    return app, screen.out.getvalue() + screen.err.getvalue()  # type: ignore[attr-defined]


def test_compact_in_the_chat(tiny_store: Any, model: RecordingRuntime, tmp_path: Path) -> None:
    model.replies = [long("Lyon is lovely in May."), long("About two hours by TGV."), SUMMARY, "Yes, several a day."]
    saved = tmp_path / "trip.md"
    app, out = _chat(tiny_store, ["/compact", "/compact two", "I am going to Lyon in May.",
                                  "How long is the train from Paris?", "/compact", "/stats",
                                  "Is there a direct train?", f"/save {saved}", "/exit"])
    assert "Nothing to summarise yet" in out and "Give the number of recent exchanges to keep" in out
    assert "Asking medium to summarise 1 earlier exchange (the last exchange stays as it is)." in out
    assert SUMMARY in out
    assert "1 exchange replaced by this summary, written by the model: it can leave out details" in out
    assert "/save still saves them all" in out and "The conversation now takes" in out
    assert f"1 earlier exchange replaced by a {len(SUMMARY.split())}-word summary (/compact)" in out
    sent = model.conversations[-1]
    assert sent[0].role == "system" and sent[0].content.endswith(f"{SUMMARY_NOTE}\n{SUMMARY}")
    assert [m.content for m in sent[1:]] == ["How long is the train from Paris?", long("About two hours by TGV."),
                                             "Is there a direct train?"]
    text = saved.read_text(encoding="utf-8")
    assert "I am going to Lyon in May." in text and SUMMARY in text and "Is there a direct train?" in text
    assert app.session is not None and app.session.summary == SUMMARY
    app.open(tiny_store.get("think"))  # /model: the conversation goes on with its summary
    assert app.session.summary == SUMMARY and [t.typed for t in app.session.compacted] == ["I am going to Lyon in May."]
    assert [t.typed for t in app.session.exchanges] == ["How long is the train from Paris?", "Is there a direct train?"]


def test_the_chat_says_when_a_summary_is_not_used_or_did_not_fit(tiny_store: Any, model: RecordingRuntime) -> None:
    model.replies = ["Yes.", "No.", "To sum up, the user said yes and then no. " * 4, long("A3"), SUMMARY]
    _app, out = _chat(tiny_store, ["Q1", "Q2", "/compact", "Q3", "/compact 2"])
    assert "The summary is no shorter than the 1 earlier exchange it would replace" in out
    assert "so the conversation is unchanged; /compact helps once a conversation is long." in out
    assert "Asking medium to summarise 1 earlier exchange (the last 2 stay as they are)." in out
    model.replies = [long("A1"), long("A2"), SUMMARY]
    model.cut_summary_request = True
    _app, out = _chat(tiny_store, ["Q1", "Q2", "/compact", "/exit"])
    assert "The oldest part did not fit in the request, so it is not in the summary." in out


def test_the_footer_suggests_compact_when_messages_are_left_out(tiny_store: Any, model: RecordingRuntime) -> None:
    model.conversation_overflows = True
    model.replies = ["A1", long("A2"), SUMMARY]
    _app, out = _chat(tiny_store, ["Q1", "Q2", "/compact", "/exit"])
    assert "3 older messages were left out to fit the" in out and "/compact replaces earlier messages" in out
    assert "Older messages were being left out to fit the context; the summary now stands for them." in out
