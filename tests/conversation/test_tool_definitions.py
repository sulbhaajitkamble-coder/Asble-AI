"""Tool definitions a client sends, the light check of a model's arguments, and the stream splitter."""

from __future__ import annotations

import time
from types import MappingProxyType
from typing import Any

import pytest

from foundation_model.conversation.chatml import ToolCallStreamSplitter, parse_tool_calls_text
from foundation_model.conversation.messages import ToolCall
from foundation_model.core.errors import ToolValidationError
from foundation_model.tools.definitions import MAX_DEPTH, tool_call_warnings, validate_tool_definitions

WEATHER = {"type": "function", "function": {
    "name": "weather", "description": "Weather for a city.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["city"],
                   "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                  "unit": {"enum": ["celsius", "fahrenheit"]},
                                  "detail": {"type": ["boolean", "null"]}}}}}


# ------------------------------------------------------------------------------------------ definitions
def test_definitions_come_back_as_sent_as_plain_dicts() -> None:
    frozen = MappingProxyType({"type": "function", "function": MappingProxyType({"name": "now", "strict": False})})
    checked = validate_tool_definitions([WEATHER, frozen])
    assert checked == [WEATHER, {"type": "function", "function": {"name": "now", "strict": False}}]
    assert all(type(tool) is dict and type(tool["function"]) is dict for tool in checked)
    assert validate_tool_definitions([]) == []
    assert validate_tool_definitions([{"type": "function", "function": {"name": "f", "description": None}}])


@pytest.mark.parametrize(("tools", "text"), [
    ("calculator", "must be a list"),
    ([{"type": "function", "function": {"name": "f"}, "extra": 1}], "tools[0] has unknown field(s): extra"),
    ([{"type": "function", "function": {"name": "f", "examples": []}}], "tools[0].function has unknown field(s)"),
    ([{"type": "function", "function": {"name": "f", "description": 3}}], "description must be text"),
    ([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"a": {"type": "string", "pattern": "("}}}}}], "not a valid JSON schema"),
    ([{"type": "function", "function": {"name": "f", "parameters": {"type": "string"}}}], "type 'object'"),
])
def test_malformed_definitions_are_refused(tools: Any, text: str) -> None:
    with pytest.raises(ToolValidationError) as raised:
        validate_tool_definitions(tools)
    assert text in str(raised.value)


def _nested_lists(levels: int) -> list[Any]:
    value: list[Any] = []
    for _ in range(levels):
        value = [value]
    return value


def test_deep_definitions_are_refused_before_their_schema_is_checked() -> None:
    nested: dict[str, Any] = {"type": "string"}
    for _ in range(40):
        nested = {"type": "object", "properties": {"a": nested}}
    deep_lists = {"type": "object", "properties": {"a": {"enum": [_nested_lists(1000)]}}}  # 2,000 characters
    for parameters in (nested, deep_lists):
        with pytest.raises(ToolValidationError, match=f"nested more than {MAX_DEPTH} levels deep"):
            validate_tool_definitions([{"type": "function", "function": {"name": "deep", "parameters": parameters}}])
    endless = {"type": "object", "properties": {"a": {"enum": [_nested_lists(50_000)]}}}
    with pytest.raises(ToolValidationError, match=r"levels deep|the limit is"):  # refused, whichever comes first
        validate_tool_definitions([{"type": "function", "function": {"name": "deep", "parameters": endless}}])


# -------------------------------------------------------------------------------------- argument check
@pytest.mark.parametrize(("arguments", "problems"), [
    ({"city": "Oslo"}, []),
    ({"city": "Oslo", "days": 3.0, "unit": "celsius", "detail": None}, []),  # 3.0 is an integer in JSON
    ({}, ["'city' is missing"]),
    ({"city": "Oslo", "town": "x"}, ["'town' is not one of its parameters"]),
    ({"city": 5}, ["'city' should be string, not integer"]),
    ({"city": "Oslo", "days": True}, ["'days' should be integer, not boolean"]),
    ({"city": "Oslo", "days": 2.5}, ["'days' should be integer, not number"]),
    ({"city": "Oslo", "unit": "kelvin"}, ['\'unit\' should be one of "celsius", "fahrenheit"']),
    ({"city": "Oslo", "detail": "yes"}, ["'detail' should be boolean or null, not string"]),
    ({"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}, ["'city' is missing", "'a' is not one of its parameters",
                                                "'b' is not one of its parameters", "'c' is not one of its parameters",
                                                "2 more"]),
])
def test_arguments_get_a_light_check(arguments: dict[str, Any], problems: list[str]) -> None:
    warnings = tool_call_warnings([ToolCall("weather", arguments)], [WEATHER])
    assert warnings == ([f"the arguments of 'weather' do not match its parameters: {'; '.join(problems)}"]
                        if problems else [])


def test_names_and_open_parameters() -> None:
    assert tool_call_warnings([ToolCall("rain", {})], [WEATHER]) == ["the model called 'rain', which is not one of the tools"]
    open_ended = {"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "additionalProperties": False, "patternProperties": {"^x_": {}}, "properties": {
            "flag": {"enum": [1]}}}}}
    # patternProperties decide which other names are allowed, and patterns are never run: not reported
    assert tool_call_warnings([ToolCall("f", {"x_extra": 1})], [open_ended]) == []
    [warning] = tool_call_warnings([ToolCall("f", {"flag": True})], [open_ended])  # true is not 1
    assert "'flag' should be one of 1" in warning
    assert tool_call_warnings([ToolCall("now", {"anything": 1})], [{"type": "function", "function": {"name": "now"}}]) == []


def test_a_schema_that_would_take_forever_is_never_run() -> None:
    definitions = {"d0": {"type": "string", "pattern": "^(a+)+$"}}  # backtracks without end on "aaa...!"
    for level in range(1, 60):  # and each level doubles the work of a full check
        definitions[f"d{level}"] = {"anyOf": [{"$ref": f"#/$defs/d{level - 1}"}, {"$ref": f"#/$defs/d{level - 1}"}]}
    slow = {"type": "function", "function": {"name": "slow", "parameters": {
        "type": "object", "$defs": definitions, "required": ["text"], "properties": {"text": {"$ref": "#/$defs/d59"}}}}}
    [checked] = validate_tool_definitions([slow])
    started = time.perf_counter()
    assert tool_call_warnings([ToolCall("slow", {"text": "a" * 40 + "!"})], [checked]) == []
    assert tool_call_warnings([ToolCall("slow", {})], [checked]) == [
        "the arguments of 'slow' do not match its parameters: 'text' is missing"]
    assert time.perf_counter() - started < 1.0


# ---------------------------------------------------------------------------------------- the splitter
CALL = '<tool_call>\n{"name": "weather", "arguments": {"city": "Oslo"}}\n</tool_call>'
ANSWERS = [
    "Plain answer, no tools.",
    "Ends with a partial marker <tool_c",
    "Talks about <tool> and <tool_cal but calls nothing.\n\n",
    CALL,
    "\n\n" + CALL,
    "Let me look.\n" + CALL,
    "Let me look." + CALL + "Done.",
    "Two calls:\n" + CALL + "\n" + CALL + "\n\nThen text.",
    'Broken:\n<tool_call>\n{"name": "weather", "arguments": \n</tool_call>',
    'Never closed:\n<tool_call>\n{"name": "weather"',
    "Good then broken:\n" + CALL + "\n<tool_call>{oops}</tool_call>",
]


def _streamed(pieces: list[str]) -> tuple[str, list[Any], list[str]]:
    splitter = ToolCallStreamSplitter()
    shown = "".join(splitter.feed(piece) for piece in pieces)
    tail, calls, errors = splitter.finish()
    return (shown + tail).strip("\n"), [(call.name, call.arguments) for call in calls], errors


@pytest.mark.parametrize("answer", ANSWERS)
def test_the_stream_gives_the_whole_answer_s_result_however_it_is_cut(answer: str) -> None:
    content, calls, errors = parse_tool_calls_text(answer)
    expected = ((content if calls else answer).strip("\n"), [(call.name, call.arguments) for call in calls], errors)
    cuts = [[answer], list(answer)] + [[answer[:i], answer[i:]] for i in range(1, len(answer))]
    for pieces in cuts:
        assert _streamed(pieces) == expected, pieces


def test_text_is_shown_at_once_and_a_call_never_is() -> None:
    splitter = ToolCallStreamSplitter()
    assert splitter.feed("Let me look") == "Let me look"
    assert splitter.feed(".\n") == "."  # the newline waits: a call may follow
    assert splitter.feed("<tool") == ""  # this may be the marker
    assert splitter.feed('_call>\n{"name": "weather", ') == ""
    assert splitter.feed('"arguments": {}}\n</tool_call>') == ""
    tail, calls, errors = splitter.finish()
    assert tail == "" and [(c.name, c.arguments) for c in calls] == [("weather", {})] and errors == []
    plain = ToolCallStreamSplitter()
    assert plain.feed("a <tool") == "a " and plain.feed("box>") == "<toolbox>"
    assert plain.finish() == ("", [], [])
