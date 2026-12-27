"""Tool specifications and JSON-schema argument validation."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from foundation_model.core.errors import ToolValidationError

TOOL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
SAFE = "safe"  # read-only, local, bounded: may run without per-call approval if allow-listed
SENSITIVE = "sensitive"  # side effects or external access: requires explicit approval per call


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: Callable[..., Any]
    permission: str = SAFE
    timeout_seconds: float = 5.0
    max_result_chars: int = 20_000
    tags: tuple[str, ...] = field(default_factory=tuple)
    # Optional quick check of valid arguments before anyone is asked to approve the call (a path
    # outside the allowed folder, say): raises a ToolError saying why it cannot run.  The handler
    # must still enforce the same rules: this only saves asking about a call that would be refused.
    check: Callable[..., Any] | None = None
    # Calls allowed in any 60 seconds; None: the policy's limit (10 by default)
    max_calls_per_minute: int | None = None

    def __post_init__(self) -> None:
        if not TOOL_NAME.match(self.name):
            raise ValueError(f"invalid tool name {self.name!r}")
        if self.permission not in (SAFE, SENSITIVE):
            raise ValueError("permission must be 'safe' or 'sensitive'")
        if not 0 < self.timeout_seconds <= 300:
            raise ValueError("timeout_seconds must be in (0, 300]")
        if self.max_calls_per_minute is not None and not 1 <= self.max_calls_per_minute <= 10_000:
            raise ValueError("max_calls_per_minute must be from 1 to 10000, or None")
        if self.parameters.get("type") != "object":
            raise ValueError("tool parameters must be a JSON schema of type 'object'")
        jsonschema.Draft202012Validator.check_schema(self.parameters)

    def validate_arguments(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validator = jsonschema.Draft202012Validator(self.parameters)
        errors = sorted(validator.iter_errors(dict(arguments)), key=lambda e: list(e.path))
        if errors:
            details = "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors[:5])
            raise ToolValidationError(f"invalid arguments for {self.name}: {details}")
        return dict(arguments)

    def to_openai_schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": dict(self.parameters)}}
