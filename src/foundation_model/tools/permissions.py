"""Tool permission policy: explicit allowlist + per-call approval for sensitive tools.

Default policy: **nothing** may run.  A tool runs only if it is on the allowlist; a
``sensitive`` tool additionally needs an approver callback that returns ``True`` for
that specific call (e.g. a human confirmation prompt).  Without an approver, sensitive
calls are denied.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from foundation_model.conversation.messages import ToolCall
from foundation_model.core.errors import ToolPermissionError
from foundation_model.tools.schemas import SENSITIVE, ToolSpec

Approver = Callable[[ToolCall, ToolSpec], bool]


@dataclass
class ToolPolicy:
    allowlist: frozenset[str] = field(default_factory=frozenset)
    denylist: frozenset[str] = field(default_factory=frozenset)
    approver: Approver | None = None
    max_calls_per_turn: int = 8

    @classmethod
    def allow(cls, names: Iterable[str], *, approver: Approver | None = None, max_calls_per_turn: int = 8) -> ToolPolicy:
        return cls(allowlist=frozenset(names), approver=approver, max_calls_per_turn=max_calls_per_turn)

    def check(self, call: ToolCall, spec: ToolSpec) -> None:
        if spec.name in self.denylist:
            raise ToolPermissionError(f"tool {spec.name!r} is blocked by policy")
        if spec.name not in self.allowlist:
            raise ToolPermissionError(f"tool {spec.name!r} is not on the allowlist")
        if spec.permission == SENSITIVE:
            if self.approver is None:
                raise ToolPermissionError(f"tool {spec.name!r} is sensitive and needs explicit approval (no approver configured)")
            if not self.approver(call, spec):
                raise ToolPermissionError(f"approval for {spec.name!r} was denied")
