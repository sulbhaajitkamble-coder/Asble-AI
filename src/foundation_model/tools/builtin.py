"""Built-in tools.  All are local, read-only and bounded in time and memory.

There is intentionally **no** shell, code-execution, file-write or network tool.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from foundation_model.core.errors import ToolValidationError
from foundation_model.tools.registry import ToolRegistry
from foundation_model.tools.schemas import ToolSpec

# --------------------------------------------------------------------------------------
# Calculator: a whitelist-based arithmetic evaluator (never eval()).
# --------------------------------------------------------------------------------------

MAX_EXPRESSION_CHARS = 500
MAX_INT_DIGITS = 4000
MAX_EXPONENT = 10_000

_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "log10": math.log10, "log2": math.log2,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial,
    "min": min, "max": max, "gcd": math.gcd,
}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _check_number(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolValidationError("only numeric values are supported")
    if isinstance(value, int) and value.bit_length() > MAX_INT_DIGITS * 3.33:
        raise ToolValidationError("integer result is too large")
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolValidationError("result is not a finite number")
    return value


def _power_too_large(base: float | int, exponent: float | int) -> bool:
    """Refuse powers whose result would be enormous before computing them."""
    if abs(exponent) > MAX_EXPONENT:
        return True
    return (isinstance(base, int) and isinstance(exponent, int) and abs(base) > 1
            and exponent * math.log2(abs(base)) > MAX_INT_DIGITS * 3.33)


def _eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        return _check_number(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and _power_too_large(left, right):
            raise ToolValidationError("exponent is too large")
        try:
            return _check_number(_BINARY[type(node.op)](left, right))
        except ZeroDivisionError:
            raise ToolValidationError("division by zero") from None
        except OverflowError:
            raise ToolValidationError("numeric overflow") from None
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _check_number(_UNARY[type(node.op)](_eval(node.operand)))
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
        args = [_eval(a) for a in node.args]
        if node.func.id == "factorial" and (not args or not isinstance(args[0], int) or args[0] > 1000):
            raise ToolValidationError("factorial needs an integer <= 1000")
        try:
            return _check_number(_FUNCTIONS[node.func.id](*args))
        except (ValueError, TypeError) as exc:
            raise ToolValidationError(f"{node.func.id}: {exc}") from None
    raise ToolValidationError(f"unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression safely."""
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ToolValidationError(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ToolValidationError(f"not a valid expression: {exc.msg}") from None
    result = _eval(tree)
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        return str(int(result))
    return repr(result) if isinstance(result, float) else str(result)


CALCULATOR = ToolSpec(
    name="calculator",
    description="Evaluate an arithmetic expression (+ - * / // % **, parentheses, sqrt, log, sin, ..., pi, e).",
    parameters={
        "type": "object",
        "properties": {"expression": {"type": "string", "minLength": 1, "maxLength": MAX_EXPRESSION_CHARS}},
        "required": ["expression"],
        "additionalProperties": False,
    },
    handler=calculate,
    timeout_seconds=2.0,
)


def current_time() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


CURRENT_TIME = ToolSpec(
    name="current_time",
    description="Return the current UTC date and time in ISO-8601 format.",
    parameters={"type": "object", "properties": {}, "additionalProperties": False},
    handler=current_time,
    timeout_seconds=1.0,
)


def text_statistics(text: str) -> dict[str, int]:
    return {"characters": len(text), "words": len(text.split()), "lines": text.count("\n") + 1 if text else 0}


TEXT_STATS = ToolSpec(
    name="text_statistics",
    description="Count characters, words and lines of a text.",
    parameters={
        "type": "object",
        "properties": {"text": {"type": "string", "maxLength": 200_000}},
        "required": ["text"],
        "additionalProperties": False,
    },
    handler=text_statistics,
    timeout_seconds=2.0,
)


def make_document_search_tool(retriever: Any, *, top_k: int = 4) -> ToolSpec:
    """A tool that searches a local retrieval index and returns cited passages."""

    def search_documents(query: str, k: int = top_k) -> list[dict[str, Any]]:
        return [hit.to_dict() for hit in retriever.search(query, top_k=min(k, 10))]

    return ToolSpec(
        name="search_documents",
        description="Search the local document index; returns passages with citation ids and sources.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 2000},
                "k": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=search_documents,
        timeout_seconds=5.0,
    )


def default_registry() -> ToolRegistry:
    """Registry with the built-in safe tools (still subject to the allowlist policy)."""
    registry = ToolRegistry()
    for spec in (CALCULATOR, CURRENT_TIME, TEXT_STATS):
        registry.register(spec)
    return registry
