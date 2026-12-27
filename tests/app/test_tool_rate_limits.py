"""Per-tool rate limits: each tool runs at most 10 times in any minute, so a model that calls a tool over and
over is stopped; the eleventh call is refused before anyone is asked about it."""

from __future__ import annotations

from typing import Any

import pytest
from test_chat_tools import _chat, audited, call, model, ran  # noqa: F401 - the fixtures, shared

from foundation_model.app.tools import ChatTools, result_decision
from foundation_model.conversation.messages import ToolCall
from foundation_model.tools.builtin import default_registry
from foundation_model.tools.dispatcher import ToolDispatcher
from foundation_model.tools.permissions import DEFAULT_CALLS_PER_MINUTE, ToolPolicy, ToolRateLimitError
from foundation_model.tools.schemas import SENSITIVE, ToolSpec

PARAMETERS = {"type": "object", "properties": {}, "additionalProperties": False}


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def spec(name: str = "ping", **fields: Any) -> ToolSpec:
    return ToolSpec(name, "answers pong", PARAMETERS, lambda: "pong", **fields)


def a_call(name: str = "ping", n: int = 0) -> ToolCall:
    return ToolCall(id=f"call-{n}", name=name, arguments={})


def test_the_eleventh_call_in_a_minute_is_refused() -> None:
    clock = Clock()
    policy = ToolPolicy.allow(["ping"])
    policy.clock = clock
    tool = spec()
    assert DEFAULT_CALLS_PER_MINUTE == 10
    for n in range(10):
        policy.check(a_call(n=n), tool)
        clock.now += 1
    with pytest.raises(ToolRateLimitError, match=r"called 10 times in the last minute, its limit; it can run again in 50 s"):
        policy.check(a_call(n=10), tool)
    clock.now = 1000.0 + 60  # the first call is a minute old: one more may run
    policy.check(a_call(n=11), tool)
    assert policy.over_limit(tool) is not None


def test_each_tool_has_its_own_window_and_refused_calls_do_not_count() -> None:
    clock = Clock()
    answers = iter([False] * 5 + [True] * 20)
    policy = ToolPolicy.allow(["ping", "pong", "secret"], approver=lambda c, s: next(answers), calls_per_minute=3)
    policy.clock = clock
    ping, pong, secret = spec("ping"), spec("pong"), spec("secret", permission=SENSITIVE)
    for n in range(3):
        policy.check(a_call("ping", n), ping)
    assert policy.over_limit(ping) is not None and policy.over_limit(pong) is None
    for n in range(5):  # the owner said no: those calls did not run and do not count
        with pytest.raises(Exception, match="was denied"):
            policy.check(a_call("secret", n), secret)
    for n in range(3):
        policy.check(a_call("secret", n), secret)
    with pytest.raises(ToolRateLimitError):
        policy.check(a_call("secret", 9), secret)
    with pytest.raises(Exception, match="not on the allowlist"):  # not counted either
        policy.check(a_call("other"), spec("other"))


def test_a_call_over_the_limit_is_refused_before_the_approver_is_asked() -> None:
    asked: list[str] = []

    def approver(tool_call: ToolCall, tool: ToolSpec) -> bool:
        asked.append(tool_call.id)
        return True

    policy = ToolPolicy.allow(["secret"], approver=approver, calls_per_minute=1)
    tool = spec("secret", permission=SENSITIVE)
    policy.check(a_call("secret", 1), tool)
    with pytest.raises(ToolRateLimitError):
        policy.check(a_call("secret", 2), tool)
    assert asked == ["call-1"]


def test_a_tool_can_set_its_own_limit_and_a_policy_can_have_none() -> None:
    clock = Clock()
    policy = ToolPolicy.allow(["ping", "pong"], calls_per_minute=None)
    policy.clock = clock
    for n in range(50):
        policy.check(a_call("ping", n), spec("ping"))
    two = spec("pong", max_calls_per_minute=2)
    policy.check(a_call("pong", 1), two)
    policy.check(a_call("pong", 2), two)
    with pytest.raises(ToolRateLimitError):
        policy.check(a_call("pong", 3), two)
    for wrong in (0, 10_001):
        with pytest.raises(ValueError, match="max_calls_per_minute"):
            spec(max_calls_per_minute=wrong)


def test_without_a_limit_nothing_is_kept_and_threads_cannot_pass_the_limit() -> None:
    import threading

    unlimited = ToolPolicy.allow(["ping"], calls_per_minute=None)
    for n in range(100):
        unlimited.check(a_call(n=n), spec())
    assert unlimited._calls == {}  # a long chat with no limit does not grow a list of times

    policy = ToolPolicy.allow(["ping"], calls_per_minute=5)
    passed: list[int] = []
    start = threading.Barrier(20)

    def caller(n: int) -> None:
        start.wait()
        try:
            policy.check(a_call(n=n), spec())
            passed.append(n)
        except ToolRateLimitError:
            pass

    threads = [threading.Thread(target=caller, args=(n,)) for n in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(passed) == 5


def test_the_dispatcher_returns_the_refusal_as_a_result() -> None:
    registry = default_registry()
    dispatcher = ToolDispatcher(registry, ToolPolicy.allow(registry.names()))
    try:
        results = [dispatcher.execute(ToolCall(id=str(n), name="calculator", arguments={"expression": "2+2"}))
                   for n in range(11)]
    finally:
        dispatcher.close()
    assert [r.ok for r in results] == [True] * 10 + [False]
    assert results[-1].error_type == "ToolRateLimitError" and "its limit" in results[-1].content
    assert result_decision(results[-1]) == ("refused", "rate limit")


def test_the_chat_does_not_ask_about_a_call_over_the_limit() -> None:
    tools = ChatTools()
    try:
        for n in range(10):
            assert tools.run(ToolCall(id=str(n), name="current_time", arguments={})).ok
        refusal = tools.refusal(ToolCall(id="11", name="current_time", arguments={}))
        assert refusal is not None and refusal[0] == "rate limit" and "its limit" in refusal[1]
        assert tools.refusal(ToolCall(id="12", name="calculator", arguments={"expression": "1"})) is None
    finally:
        tools.close()


def test_a_model_that_keeps_calling_a_tool_is_stopped_at_the_eleventh_call(
        tiny_store: Any, model: Any, ran: list[str]) -> None:  # noqa: F811 - the shared fixtures
    model.replies = ["\n".join([call("calculator", expression=f"{n}+1") for n in range(8)]),
                     "\n".join([call("calculator", expression=f"{n}*2") for n in range(3)]), "Done."]
    _app, out = _chat(tiny_store, ["/tools on", "Count for me", *["y"] * 10, "/exit"])
    assert out.count("Run it?") == 10 and ran == ["calculator"] * 10
    assert "which cannot run: tool 'calculator' was called 10 times in the last minute, its limit" in out
    assert audited(tiny_store)[-1] == ("calculator", "refused", "rate limit", None)
    assert [entry[1] for entry in audited(tiny_store)].count("ran") == 10
    refused = model.conversations[2][-1]
    assert refused.role == "tool" and refused.content.startswith("error: tool 'calculator' was called 10 times")
