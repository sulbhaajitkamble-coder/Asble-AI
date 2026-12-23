"""Executing tool calls: lookup -> permission -> argument validation -> timed execution.

Failures never propagate as exceptions into the conversation loop; every call yields a
:class:`ToolResult` whose ``content`` becomes an *untrusted* ``tool`` message.

Timeouts: handlers run in a worker thread and the caller stops waiting after
``timeout_seconds``.  Python cannot forcibly kill a thread, so handlers must themselves be
bounded (the built-in tools are); tools that could run unbounded belong in a separate
process and are out of scope here.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any

from foundation_model.conversation.messages import Message, ToolCall
from foundation_model.core.errors import ToolError, ToolPermissionError, ToolTimeoutError
from foundation_model.tools.permissions import ToolPolicy
from foundation_model.tools.registry import ToolRegistry


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    content: str
    error_type: str | None = None
    elapsed_seconds: float = 0.0

    def to_message(self) -> Message:
        return Message(role="tool", content=self.content, tool_call_id=self.call_id, name=self.name, untrusted=True)


def _serialize(value: Any, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) > limit:
        text = text[:limit] + f"... [truncated {len(text) - limit} characters]"
    return text


class ToolDispatcher:
    def __init__(self, registry: ToolRegistry, policy: ToolPolicy | None = None, *, max_workers: int = 4) -> None:
        self.registry = registry
        self.policy = policy or ToolPolicy()  # default: deny everything
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fm-tool")

    def execute(self, call: ToolCall) -> ToolResult:
        started = time.monotonic()
        try:
            spec = self.registry.get(call.name)
            self.policy.check(call, spec)
            arguments = spec.validate_arguments(call.arguments)
            future = self._pool.submit(spec.handler, **arguments)
            try:
                value = future.result(timeout=spec.timeout_seconds)
            except FutureTimeout:
                future.cancel()
                raise ToolTimeoutError(f"tool {spec.name!r} exceeded its {spec.timeout_seconds}s timeout") from None
            return ToolResult(call.id, call.name, True, _serialize(value, spec.max_result_chars), None, time.monotonic() - started)
        except ToolError as exc:
            return ToolResult(call.id, call.name, False, f"error: {exc}", type(exc).__name__, time.monotonic() - started)
        except Exception as exc:  # noqa: BLE001 - a buggy handler must not crash the conversation
            return ToolResult(call.id, call.name, False, f"error: tool failed: {exc}", "ToolExecutionError", time.monotonic() - started)

    def execute_all(self, calls: Sequence[ToolCall]) -> list[ToolResult]:
        if len(calls) > self.policy.max_calls_per_turn:
            refused = ToolPermissionError(f"too many tool calls in one turn (limit {self.policy.max_calls_per_turn})")
            return [ToolResult(c.id, c.name, False, f"error: {refused}", "ToolPermissionError") for c in calls]
        return [self.execute(call) for call in calls]

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
