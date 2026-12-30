"""Tools a model can ask for in the chat: the built-in ones, each call run only after the owner says yes.

``/tools on`` (or ``asble --tools``) describes the tools to models whose chat format has tool-call
markers.  When the model asks for one, the chat shows the exact call and asks; only a yes runs it,
through the :class:`~foundation_model.tools.dispatcher.ToolDispatcher` (allowlist, argument check,
time limit, and at most 10 calls of each tool in any minute: a call over that is refused before the
owner is asked).  The result goes back to the model as untrusted data, and the model answers.  The tools
are local and read-only: a calculator, the clock and text statistics, and in coding mode the file
tools of :mod:`foundation_model.app.workspace_tools` (list, read and search the workspace).  Nothing
runs without a yes, and a chat that cannot ask (piped input) answers no.

Each call the chat decides on, and each ``asble tools run``, writes a ``tool_call`` entry to the
audit log (:func:`audit_fields`): the tool, what was decided, whether it worked and how long it took.
Never the arguments or the result, and never a tool name the model made up (``tool: null``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from foundation_model.conversation.messages import ToolCall
from foundation_model.core.errors import ToolError
from foundation_model.tools.builtin import default_registry
from foundation_model.tools.dispatcher import ToolDispatcher, ToolResult
from foundation_model.tools.permissions import DEFAULT_CALLS_PER_MINUTE, ToolPolicy
from foundation_model.tools.registry import ToolRegistry
from foundation_model.tools.schemas import ToolSpec

__all__ = ["DECISIONS", "DECLINED", "MAX_CALLS_PER_REPLY", "MAX_TOOL_ROUNDS", "ChatTools", "audit_fields",
           "call_text", "result_decision"]

_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MAX_TOOL_ROUNDS = 4  # replies with calls in one answer; after that the chat stops asking
MAX_CALLS_PER_REPLY = 8
DECLINED = "not run: the user said no"
# ran: after a yes (or named by hand); declined: the owner said no; refused: it could not run;
# not_offered: over a limit, or the owner stopped the turn first
DECISIONS = ("ran", "declined", "refused", "not_offered")
_REFUSED_BEFORE_RUNNING = {"ToolNotFoundError": "unknown tool", "ToolValidationError": "invalid arguments",
                           "ToolPermissionError": "not allowed", "ToolRateLimitError": "rate limit"}


def audit_fields(tool: str | None, decision: str, *, source: str, result: ToolResult | None = None,
                 reason: str | None = None, model: str | None = None) -> dict[str, Any]:
    """The fields of one ``tool_call`` audit entry.  ``reason`` is one of this module's fixed words,
    never text the model wrote; the arguments and the result are never part of it."""
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}, got {decision!r}")
    fields: dict[str, Any] = {"tool": tool, "decision": decision, "source": source}
    if model:
        fields["model"] = model
    if reason:
        fields["reason"] = reason
    if result is not None:
        fields["ok"] = result.ok
        fields["elapsed_ms"] = round(result.elapsed_seconds * 1000, 1)
        if result.error_type:
            fields["error_type"] = result.error_type
    return fields


def result_decision(result: ToolResult) -> tuple[str, str | None]:
    """``("ran", None)``, or ``("refused", reason)`` when the dispatcher refused the call before its tool ran."""
    reason = _REFUSED_BEFORE_RUNNING.get(result.error_type or "")
    return ("refused", reason) if reason else ("ran", None)


def call_text(call: ToolCall, limit: int = 240) -> str:
    """``calculator(expression="17*23")``: the call as the owner is asked about it.  The model wrote
    the name and the arguments, so neither can put control characters on the screen."""
    name = call.name if _NAME.fullmatch(call.name) else json.dumps(call.name)
    arguments = ", ".join(f"{_printable(json.dumps(key, ensure_ascii=False)[1:-1])}={json.dumps(value, ensure_ascii=False)}"
                          for key, value in call.arguments.items())
    text = _printable(f"{name}({arguments})")
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _printable(text: str) -> str:
    return "".join(ch if ch.isprintable() else "?" for ch in text)


class ChatTools:
    """The tools the chat offers a model, and how one of its calls is run."""

    def __init__(self, registry: ToolRegistry | None = None, *, audit: Callable[..., None] | None = None,
                 calls_per_minute: int | None = DEFAULT_CALLS_PER_MINUTE) -> None:
        self.registry = registry or default_registry()
        self.audit = audit  # AuditLog.event, or None to record nothing
        self._approved: set[str] = set()
        # The allowlist is the offered tools; a sensitive tool also needs this exact call approved; each tool
        # runs at most calls_per_minute times in any minute (None: no limit).
        policy = ToolPolicy.allow(self.registry.names(), approver=self._was_approved,
                                  calls_per_minute=calls_per_minute)
        self.dispatcher = ToolDispatcher(self.registry, policy, max_workers=1)

    @property
    def names(self) -> list[str]:
        return self.registry.names()

    def definitions(self) -> list[dict[str, Any]]:
        """The tools as the model is told about them (OpenAI-style function definitions)."""
        return self.registry.schemas()

    def describe(self) -> list[tuple[str, str]]:
        return [(spec.name, spec.description) for spec in self.registry]

    def record(self, call: ToolCall, decision: str, *, result: ToolResult | None = None, reason: str | None = None,
               model: str | None = None) -> None:
        """Write the audit entry for one call (OSError when the log cannot be written)."""
        if self.audit is not None:
            tool = call.name if call.name in self.registry else None  # a made-up name is model text: not written
            self.audit("tool_call", **audit_fields(tool, decision, source="chat", result=result, reason=reason,
                                                   model=model))

    def refusal(self, call: ToolCall) -> tuple[str, str] | None:
        """Why ``call`` cannot run, as ``(reason, message)``, or ``None``: no such tool, arguments that
        do not fit, or a tool's own check (a file tool refuses a path outside the workspace).  The
        reason is one of the audit's fixed words; the message may repeat what the model wrote."""
        if call.name not in self.registry:
            return "unknown tool", f"there is no tool named {call.name!r}"
        spec = self.registry.get(call.name)
        over = self.dispatcher.policy.over_limit(spec)
        if over is not None:  # a model calling a tool over and over: refused before the owner is asked
            return "rate limit", over
        try:
            arguments = spec.validate_arguments(call.arguments)
            if spec.check is not None:
                spec.check(**arguments)
        except ToolError as exc:
            return _REFUSED_BEFORE_RUNNING.get(type(exc).__name__, "invalid arguments"), str(exc)
        return None

    def problem(self, call: ToolCall) -> str | None:
        """Why ``call`` cannot run (see :meth:`refusal`), or ``None``."""
        found = self.refusal(call)
        return found[1] if found else None

    @staticmethod
    def not_run(call: ToolCall, reason: str) -> ToolResult:
        """The result the model gets for a call that did not run."""
        return ToolResult(call.id, call.name, False, f"error: {reason}" if reason != DECLINED else DECLINED,
                          "Declined" if reason == DECLINED else "NotRun")

    def run(self, call: ToolCall) -> ToolResult:
        """Run ``call``.  The chat calls this only after the owner said yes to this call."""
        self._approved.add(call.id)
        try:
            return self.dispatcher.execute(call)
        finally:
            self._approved.discard(call.id)

    def _was_approved(self, call: ToolCall, spec: ToolSpec) -> bool:
        return call.id in self._approved

    def close(self) -> None:
        self.dispatcher.close()
