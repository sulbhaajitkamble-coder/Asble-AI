"""Tool definitions that a client sends with a chat request (OpenAI's ``tools`` field).

The server describes them to the model and returns the calls the model writes; it never runs
one.  The client that sent the definitions decides what to run, so these checks keep the
definitions well-formed and bounded, and report (never hide) calls that do not fit them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

import jsonschema

from foundation_model.conversation.messages import ToolCall
from foundation_model.core.errors import ToolValidationError

__all__ = ["FUNCTION_NAME", "MAX_DEPTH", "MAX_TOOLS", "MAX_TOOLS_CHARS", "tool_call_warnings",
           "validate_tool_definitions"]

FUNCTION_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # OpenAI's rule for function names
MAX_TOOLS = 64
MAX_TOOLS_CHARS = 64_000  # all definitions together, as JSON: they are part of every prompt
MAX_DEPTH = 64  # objects and lists inside one definition
_FUNCTION_FIELDS = frozenset({"name", "description", "parameters", "strict"})
_PROBLEMS_SHOWN = 4


def validate_tool_definitions(tools: Sequence[Any]) -> list[dict[str, Any]]:
    """Check ``[{"type": "function", "function": {"name", "description", "parameters"}}, ...]``.

    Returns the definitions as plain dicts, in order and as sent (they are shown to the model as they
    are).  Raises :class:`ToolValidationError` with the first problem found.  The size and depth are
    checked before the schemas, so checking a schema stays cheap.  ``strict: true`` is refused: this
    server cannot hold a model's output to a schema, so it cannot promise what strict mode promises.
    """
    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes)):
        raise ToolValidationError("tools must be a list of tool definitions")
    if len(tools) > MAX_TOOLS:
        raise ToolValidationError(f"at most {MAX_TOOLS} tools per request")
    checked: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, tool in enumerate(tools):
        where = f"tools[{index}]"
        if not isinstance(tool, Mapping) or tool.get("type") != "function" or not isinstance(tool.get("function"), Mapping):
            raise ToolValidationError(f'{where} must be {{"type": "function", "function": {{"name": ...}}}}')
        unknown = set(tool) - {"type", "function"}
        if unknown:
            raise ToolValidationError(f"{where} has unknown field(s): {', '.join(sorted(map(str, unknown)))}")
        function = dict(tool["function"])
        unknown = set(function) - _FUNCTION_FIELDS
        if unknown:
            raise ToolValidationError(f"{where}.function has unknown field(s): {', '.join(sorted(map(str, unknown)))}")
        name = function.get("name")
        if not isinstance(name, str) or not FUNCTION_NAME.match(name):
            raise ToolValidationError(f"{where}.function.name must be 1 to 64 letters, digits, '_' or '-'")
        if name in names:
            raise ToolValidationError(f"two tools are named {name!r}")
        names.add(name)
        if function.get("description") is not None and not isinstance(function["description"], str):
            raise ToolValidationError(f"{where}.function.description must be text")
        if function.get("strict") not in (None, False):
            raise ToolValidationError(f"{where}: strict mode is not supported: this server cannot hold a model's output "
                                      "to a schema (leave strict out, or set it to false)")
        checked.append({"type": "function", "function": function})
    try:
        size = len(json.dumps(checked, ensure_ascii=False))
    except RecursionError:
        raise ToolValidationError(f"a tool definition is nested more than {MAX_DEPTH} levels deep") from None
    except (TypeError, ValueError) as exc:
        raise ToolValidationError(f"a tool definition cannot be written as JSON: {exc}") from None
    if size > MAX_TOOLS_CHARS:
        raise ToolValidationError(f"the tool definitions take {size} characters; the limit is {MAX_TOOLS_CHARS}")
    for index, tool in enumerate(checked):
        where = f"tools[{index}].function.parameters"
        parameters = tool["function"].get("parameters")
        if parameters is None:
            continue
        if not isinstance(parameters, Mapping) or parameters.get("type", "object") != "object":
            raise ToolValidationError(f"{where} must be a JSON schema of type 'object'")
        if _depth(parameters) > MAX_DEPTH:
            raise ToolValidationError(f"{where} is nested more than {MAX_DEPTH} levels deep")
        try:
            jsonschema.Draft202012Validator.check_schema(parameters)
        except jsonschema.SchemaError as exc:
            raise ToolValidationError(f"{where} is not a valid JSON schema: {exc.message}") from None
    return checked


def _depth(value: Any) -> int:
    """How many objects and lists are nested in ``value``, counted without recursion."""
    deepest, stack = 0, [(value, 1)]
    while stack:
        item, level = stack.pop()
        children = item.values() if isinstance(item, Mapping) else item if isinstance(item, list) else None
        if children is None:
            continue
        deepest = max(deepest, level)
        if deepest > MAX_DEPTH:
            break
        stack.extend((child, level + 1) for child in children)
    return deepest


def tool_call_warnings(calls: Sequence[ToolCall], tools: Sequence[Mapping[str, Any]]) -> list[str]:
    """What is wrong with the calls a model wrote: a name that is not one of ``tools``, or arguments that
    do not fit the tool's parameters.  The calls are still returned to the client, which decides what to
    run; the warnings tell it why one may fail.

    The check is light, and its cost grows only with what the model wrote: the required arguments, names
    the tool does not take (when its parameters allow no others), and the type and allowed values of each
    argument at the top level.  The client's schema is never run as a whole: shared references can make
    that take exponential time, and a regular expression can backtrack without end.  So the client
    checks the arguments in full before it runs anything.
    """
    parameters = {tool["function"]["name"]: tool["function"].get("parameters") for tool in tools}
    warnings = []
    for call in calls:
        if call.name not in parameters:
            warnings.append(f"the model called {call.name!r}, which is not one of the tools")
            continue
        schema = parameters[call.name]
        problems = _argument_problems(call.arguments, schema) if isinstance(schema, Mapping) else []
        if problems:
            more = len(problems) - _PROBLEMS_SHOWN
            shown = "; ".join(problems[:_PROBLEMS_SHOWN]) + (f"; {more} more" if more > 0 else "")
            warnings.append(f"the arguments of {call.name!r} do not match its parameters: {shown}")
    return warnings


def _argument_problems(arguments: Mapping[str, Any], schema: Mapping[str, Any]) -> list[str]:
    properties = schema.get("properties")
    properties = properties if isinstance(properties, Mapping) else {}
    required = schema.get("required")
    problems = [f"{name!r} is missing" for name in (required if isinstance(required, list) else [])
                if isinstance(name, str) and name not in arguments]
    closed = schema.get("additionalProperties") is False and "patternProperties" not in schema
    for name, value in arguments.items():
        rule = properties.get(name)
        if not isinstance(rule, Mapping):
            if closed and rule is None:
                problems.append(f"{name!r} is not one of its parameters")
            continue
        expected = rule.get("type")
        kinds = [expected] if isinstance(expected, str) else [k for k in expected if isinstance(k, str)] \
            if isinstance(expected, list) else []
        if kinds and not any(_is_type(value, kind) for kind in kinds):
            problems.append(f"{name!r} should be {' or '.join(kinds)}, not {_json_type(value)}")
            continue
        options = rule.get("enum")
        if isinstance(options, list) and options and not any(_same(value, option) for option in options):
            listed = ", ".join(json.dumps(option, ensure_ascii=False)[:40] for option in options[:5])
            problems.append(f"{name!r} should be one of {listed}{', ...' if len(options) > 5 else ''}")
    return problems


def _is_type(value: Any, kind: str) -> bool:
    if kind == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or (isinstance(value, float) and value.is_integer())
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    python = {"string": str, "boolean": bool, "object": dict, "array": list, "null": type(None)}.get(kind)
    return python is None or isinstance(value, python)


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    for kind, python in (("boolean", bool), ("integer", int), ("number", float), ("string", str), ("array", list),
                         ("object", dict)):
        if isinstance(value, python):
            return kind
    return type(value).__name__


def _same(value: Any, option: Any) -> bool:
    """JSON equality at the top level: ``true`` is not ``1``."""
    if isinstance(value, bool) or isinstance(option, bool):
        return isinstance(value, bool) and isinstance(option, bool) and value == option
    return bool(value == option)
