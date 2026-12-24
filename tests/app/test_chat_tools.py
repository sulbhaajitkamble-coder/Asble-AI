"""Tool use in the local chat: a model's call to a built-in tool runs only after the owner says yes.

The model's words are scripted (no model can be trusted to call a tool in a test); the tools are
the real built-in ones."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest
from test_session_render import Collect, FakeRuntime, FakeTemplate

import foundation_model.app.chat as chat_module
from foundation_model.app.catalog import resolve
from foundation_model.app.chat import ChatApp, ChatOptions, LoadedModel
from foundation_model.app.cli import build_parsers, chat_options
from foundation_model.app.screen import PlainScreen
from foundation_model.app.session import ChatSession, transcript_markdown
from foundation_model.app.tools import DECLINED, MAX_TOOL_ROUNDS, ChatTools, call_text
from foundation_model.conversation.messages import ToolCall
from foundation_model.tools.dispatcher import ToolDispatcher


def call(name: str, **arguments: Any) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


class ToolTemplate(FakeTemplate):
    supports_tools = True


class ToolRuntime(FakeRuntime):
    def __init__(self, replies: list[Any], thinking: str = "none") -> None:
        super().__init__(replies, thinking)
        self.template = ToolTemplate(thinking)
        self.tools_seen: list[Any] = []

    def prepare_chat(self, messages: list[Any], config: Any, *, tools: Any = None) -> Any:  # type: ignore[override]
        self.tools_seen.append(tools)
        return super().prepare_chat(messages, config)


@pytest.fixture()
def model(monkeypatch: pytest.MonkeyPatch) -> ToolRuntime:
    runtime = ToolRuntime([])
    runtime.chat_settings = resolve("qwen2.5-1.5b").chat_settings()

    def load(store: Any, installed: Any, options: Any, screen: Any) -> LoadedModel:
        entry = installed.catalog
        return LoadedModel(name=installed.name, label=entry.aliases[0], path=installed.path, entry=entry,
                           runtime=runtime, precision="bf16", weights_bytes=10**6, load_seconds=0.1, training={})

    monkeypatch.setattr(chat_module, "load_model", load)
    return runtime


@pytest.fixture()
def ran(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The tools that actually ran."""
    names: list[str] = []
    execute = ToolDispatcher.execute

    def recording(self: ToolDispatcher, tool_call: ToolCall) -> Any:
        names.append(tool_call.name)
        return execute(self, tool_call)

    monkeypatch.setattr(ToolDispatcher, "execute", recording)
    return names


def _chat(store: Any, stdin: io.StringIO | list[str], *, interactive: bool = True, **options: Any) -> tuple[ChatApp, str]:
    lines = stdin if isinstance(stdin, io.StringIO) else io.StringIO("\n".join(stdin) + "\n")
    screen = PlainScreen(out=io.StringIO(), err=io.StringIO(), stdin=lines, interactive=interactive)
    app = ChatApp(store, screen, ChatOptions(threads=1, **options))
    app.open(store.get("medium"))
    assert app.run() == 0
    return app, screen.out.getvalue() + screen.err.getvalue()  # type: ignore[attr-defined]


# ------------------------------------------------------------------------------------------- the session
@pytest.mark.parametrize("thinking", ["none", "hybrid"])
def test_a_turn_waits_for_the_results_and_keeps_its_rounds(thinking: str) -> None:
    reasoning = "<think>\nA tool would be exact.\n</think>\n\n" if thinking == "hybrid" else ""
    runtime = ToolRuntime([reasoning + "Let me compute.\n" + call("calculator", expression="17*23"), "It is 391.",
                           "Yes."], thinking=thinking)
    session = ChatSession(runtime, label="medium", config=None, system="Be brief.", context=4096)
    session.tool_definitions = ChatTools().definitions()
    shown = Collect()
    turn = session.ask("What is 17*23?", shown)
    assert "".join(shown.answers) == "Let me compute."  # the call itself is never shown as text
    assert turn.pending is not None and [c.name for c in turn.pending.calls] == ["calculator"] and not turn.kept
    assert [d["function"]["name"] for d in runtime.tools_seen[0]] == ["calculator", "current_time", "text_statistics"]
    result = ChatTools().run(turn.pending.calls[0])
    assert result.ok and result.content == "391"
    with pytest.raises(ValueError, match="one result is needed for each call"):
        session.answer_tools(turn, [], shown)
    session.answer_tools(turn, [result], shown)
    assert turn.kept and turn.answer == "It is 391." and turn.pending is None and len(turn.steps) == 1
    assert turn.stats.rounds == 2 and turn.stats.context_used < turn.stats.prompt_tokens + turn.stats.completion_tokens
    second = runtime.conversations[1]
    assert [m.role for m in second] == ["system", "user", "assistant", "tool"]
    assistant, tool = second[2], second[3]
    assert assistant.content == ("<think>\nA tool would be exact.\n</think>\n\n" if reasoning else "") + "Let me compute."
    assert assistant.tool_calls[0].arguments == {"expression": "17*23"}
    assert tool.content == "391" and tool.untrusted and tool.tool_call_id == assistant.tool_calls[0].id
    session.ask("Sure?", shown)
    assert [m.role for m in runtime.conversations[2]] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert '> Tool: `calculator(expression="17*23")` → 391' in transcript_markdown(session)


def test_a_model_without_tool_markers_gets_the_answers_without_the_tool_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = ToolRuntime([call("calculator", expression="6*7"), "It is 42.", "Yes."])
    session = ChatSession(runtime, label="medium", config=None, system=None, context=4096)
    session.tool_definitions = ChatTools().definitions()
    turn = session.ask("6*7?")
    assert turn.pending is not None
    session.answer_tools(turn, [ChatTools().run(turn.pending.calls[0])])
    monkeypatch.setattr(ToolTemplate, "supports_tools", False)  # /model to a format that refuses tool messages
    session.tool_definitions = None
    session.ask("Sure?")
    assert [(m.role, m.content) for m in runtime.conversations[-1]] == [
        ("user", "6*7?"), ("assistant", "It is 42."), ("user", "Sure?")]


def test_a_reply_stopped_while_it_asks_offers_nothing() -> None:
    runtime = ToolRuntime([["Checking.\n", call("calculator", expression="1+1"), KeyboardInterrupt]])
    session = ChatSession(runtime, label="medium", config=None, system=None, context=4096)
    session.tool_definitions = ChatTools().definitions()
    turn = session.ask("1+1?")
    assert turn.stopped and turn.pending is None and turn.kept and turn.raw == turn.answer == "Checking."


# ------------------------------------------------------------------------------------------- the chat
def test_a_call_runs_only_after_a_yes(tiny_store: Any, model: ToolRuntime, ran: list[str]) -> None:
    model.replies = ["Let me compute.\n" + call("calculator", expression="17*23"), "17 × 23 = 391.",
                     call("current_time"), "I did not check the clock."]
    app, out = _chat(tiny_store, ["/tools on", "What is 17*23?", "y", "What time is it?", "n", "/exit"])
    assert 'The model asks to run calculator(expression="17*23"). Run it? [y/N]' in out
    assert "calculator → 391" in out and "current_time was not run." in out
    assert ran == ["calculator"]  # the clock was never run
    assert "<tool_call>" not in out and "17 × 23 = 391." in out
    assert "1 tool call, 1 run" in out and "1 tool call, 0 run" in out
    assert model.conversations[3][-1].content == DECLINED
    assert app.session is not None and len(app.session.exchanges) == 2


def test_piped_input_never_runs_a_tool(tiny_store: Any, model: ToolRuntime, ran: list[str]) -> None:
    model.replies = [call("calculator", expression="2+2"), "Four, I think."]
    _app, out = _chat(tiny_store, ["What is 2+2?", "/exit"], interactive=False, tools=True)
    assert "Tools are on" in out and "calculator was not run." in out and ran == []
    assert model.conversations[1][-1].content == DECLINED


def test_calls_that_cannot_run_are_not_offered(tiny_store: Any, model: ToolRuntime, ran: list[str]) -> None:
    model.replies = [call("weather", city="Oslo") + "\n" + call("calculator", expr="1"), "Sorry."]
    _app, out = _chat(tiny_store, ["/tools on", "Weather?", "/exit"])
    assert "Run it?" not in out and ran == []
    assert "which cannot run: there is no tool named 'weather'" in out
    weather, calculator = model.conversations[1][-2:]
    assert weather.content == "error: there is no tool named 'weather'"
    assert calculator.content.startswith("error: invalid arguments for calculator")


def test_the_chat_stops_a_model_that_keeps_asking(tiny_store: Any, model: ToolRuntime, ran: list[str]) -> None:
    model.replies = [call("calculator", expression=f"{n}+1") for n in range(MAX_TOOL_ROUNDS + 1)]
    _app, out = _chat(tiny_store, ["/tools on", "Count", *["y"] * MAX_TOOL_ROUNDS, "/exit"])
    assert out.count("Run it?") == MAX_TOOL_ROUNDS and len(ran) == MAX_TOOL_ROUNDS
    assert "stopped there, and nothing more was run" in out


def test_ctrl_c_at_the_question_runs_nothing(tiny_store: Any, model: ToolRuntime, ran: list[str]) -> None:
    class Interrupting(io.StringIO):
        reads = 0

        def readline(self, *args: Any) -> str:  # type: ignore[override]
            self.reads += 1
            if self.reads == 3:  # the question about the call
                raise KeyboardInterrupt
            return super().readline(*args)

    model.replies = ["Checking.\n" + call("calculator", expression="2+2")]
    app, out = _chat(tiny_store, Interrupting("/tools on\nWhat is 2+2?\n/exit\n"))
    assert "■ stopped: nothing more was run" in out and ran == []
    assert app.session is not None and [t.raw for t in app.session.exchanges] == ["Checking."]


def test_ctrl_c_after_a_tool_ran_keeps_the_step_without_the_markup(tiny_store: Any, model: ToolRuntime,
                                                                    ran: list[str]) -> None:
    model.replies = ["Checking.\n" + call("calculator", expression="2+2")]
    prepare, prepared = model.prepare_chat, []

    def interrupting(messages: list[Any], config: Any, *, tools: Any = None) -> Any:
        prepared.append(tools)
        if len(prepared) == 2:  # Ctrl-C before the model's next reply starts
            raise KeyboardInterrupt
        return prepare(messages, config, tools=tools)

    model.prepare_chat = interrupting  # type: ignore[method-assign]
    app, out = _chat(tiny_store, ["/tools on", "What is 2+2?", "y", "/exit"])
    assert ran == ["calculator"] and "■ stopped" in out
    assert app.session is not None
    turn = app.session.exchanges[-1]
    assert turn.raw == "" and turn.pending is None and turn.steps[0].results[0].content == "4"


def test_models_without_tool_markers_keep_tools_off(tiny_store: Any, model: ToolRuntime,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ToolTemplate, "supports_tools", False)
    model.replies = ["Hello."]
    app, out = _chat(tiny_store, ["/tools on", "Hi", "/tools", "/exit"], tools=True)
    assert out.count("cannot be given tools") == 2 and model.tools_seen == [None] and not app.tools_on
    assert "Tools: off (medium cannot take them)" in out and "calculator" in out


def test_tools_turn_off_and_the_flag_is_only_on_the_chats() -> None:
    parsers = build_parsers()
    assert chat_options(parsers["chat"].parse_args(["--tools"])).tools
    assert chat_options(parsers["code"].parse_args(["--tools"])).tools
    assert not chat_options(parsers["chat"].parse_args([])).tools
    with pytest.raises(SystemExit):  # one question, answered for scripts: never offers tools
        parsers["run"].parse_args(["--tools", "question"])


def test_what_is_shown_of_a_call_cannot_hold_control_characters() -> None:
    text = call_text(ToolCall("calc\x1b[2J", {"x\x07": "\x1b[31mred", "n": [1, 2]}))
    assert all(ch.isprintable() for ch in text) and "\x1b" not in text
    assert text.startswith('"calc\\u001b[2J"(') and 'n=[1, 2]' in text
    assert call_text(ToolCall("calculator", {"expression": "9" * 500})).endswith("…")


def test_rich_questions_are_plain_text_and_ctrl_c_can_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.console import Console
    from rich.text import Text

    from foundation_model.app.screen import RichScreen

    asked: list[Any] = []
    monkeypatch.setattr("rich.prompt.Confirm.ask", lambda prompt, **kwargs: asked.append(prompt) or True)
    screen = RichScreen(console=Console(file=io.StringIO()), interactive=True)
    assert screen.confirm('Run calculator(expression="[1]")?')
    assert isinstance(asked[0], Text) and asked[0].plain == 'Run calculator(expression="[1]")?'

    def interrupted(prompt: Any, **kwargs: Any) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr("rich.prompt.Confirm.ask", interrupted)
    assert screen.confirm("Replace it?") is False  # elsewhere Ctrl-C answers no
    with pytest.raises(KeyboardInterrupt):  # at a tool's question it stops the turn
        screen.confirm("Run it?", stop=True)
