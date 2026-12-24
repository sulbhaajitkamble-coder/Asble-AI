"""Tools a model can ask for in the chat: the built-in ones, each call run only after the owner says yes.

``/tools on`` (or ``asble --tools``) describes the tools to models whose chat format has tool-call
markers.  When the model asks for one, the chat shows the exact call and asks; only a yes runs it,
through the :class:`~foundation_model.tools.dispatcher.ToolDispatcher` (allowlist, argument check,
time limit).  The result goes back to the model as untrusted data, and the model answers.  The tools
are local and read-only: a calculator, the clock and text statistics.  Nothing runs without a yes,
and a chat that cannot ask (piped input) answers no.
"""

from __future__ import annotations

import json
import re
from typing import Any

from foundation_model.conversation.messages import ToolCall
from foundation_model.core.errors import ToolError
from foundation_model.tools.builtin import default_registry
from foundation_model.tools.dispatcher import ToolDispatcher, ToolResult
from foundation_model.tools.permissions import ToolPolicy
from foundation_model.tools.registry import ToolRegistry
from foundation_model.tools.schemas import ToolSpec

__all__ = ["DECLINED", "MAX_CALLS_PER_REPLY", "MAX_TOOL_ROUNDS", "ChatTools", "call_text"]

_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MAX_TOOL_ROUNDS = 4  # replies with calls in one answer; after that the chat stops asking
MAX_CALLS_PER_REPLY = 8
DECLINED = "not run: the user said no"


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

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry or default_registry()
        self._approved: set[str] = set()
        # The allowlist is the offered tools; a sensitive tool also needs this exact call approved.
        policy = ToolPolicy.allow(self.registry.names(), approver=self._was_approved)
        self.dispatcher = ToolDispatcher(self.registry, policy, max_workers=1)

    @property
    def names(self) -> list[str]:
        return self.registry.names()

    def definitions(self) -> list[dict[str, Any]]:
        """The tools as the model is told about them (OpenAI-style function definitions)."""
        return self.registry.schemas()

    def describe(self) -> list[tuple[str, str]]:
        return [(spec.name, spec.description) for spec in self.registry]

    def problem(self, call: ToolCall) -> str | None:
        """Why ``call`` cannot run (no such tool, arguments that do not fit), or ``None``."""
        if call.name not in self.registry:
            return f"there is no tool named {call.name!r}"
        try:
            self.registry.get(call.name).validate_arguments(call.arguments)
        except ToolError as exc:
            return str(exc)
        return None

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
