"""Chat message data model (OpenAI-compatible where practical)."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from foundation_model.core.errors import ConfigError

ROLES = ("system", "user", "assistant", "tool")
MAX_MESSAGE_CHARS = 1_000_000


@dataclass
class ToolCall:
    """A structured request from the assistant to run a tool."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:16]}")

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": json.dumps(self.arguments)}}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCall:
        fn = data.get("function", data)
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                raise ConfigError(f"tool call arguments are not valid JSON: {exc}") from exc
        if not isinstance(raw_args, dict):
            raise ConfigError("tool call arguments must be a JSON object")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ConfigError("tool call needs a function name")
        return cls(name=name, arguments=raw_args, id=str(data.get("id") or f"call_{uuid.uuid4().hex[:16]}"))


@dataclass
class Message:
    """One conversation turn.

    ``untrusted`` marks content that did not come from the user or the system prompt
    (tool output, retrieved documents, web text).  The chat template wraps it in
    untrusted-content markers so the model can be trained to treat it as data, and the
    safety layer scans it for injection attempts.
    """

    role: str
    content: str = ""
    name: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    untrusted: bool = False

    def validate(self) -> Message:
        if self.role not in ROLES:
            raise ConfigError(f"unknown role {self.role!r}; expected one of {ROLES}")
        if not isinstance(self.content, str):
            raise ConfigError("message content must be a string (multimodal content is not supported yet)")
        if len(self.content) > MAX_MESSAGE_CHARS:
            raise ConfigError(f"message content exceeds {MAX_MESSAGE_CHARS} characters")
        if self.tool_calls and self.role != "assistant":
            raise ConfigError("only assistant messages can contain tool calls")
        if self.role == "tool" and not self.tool_call_id:
            raise ConfigError("tool messages must reference the tool_call_id they answer")
        return self

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            data["name"] = self.name
        if self.tool_calls:
            data["tool_calls"] = [call.to_dict() for call in self.tool_calls]
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Message:
        content = data.get("content") or ""
        if isinstance(content, list):  # OpenAI content parts: accept text parts only
            parts = []
            for part in content:
                if not isinstance(part, Mapping) or part.get("type") != "text":
                    raise ConfigError("only text content parts are supported (no image/audio input yet)")
                parts.append(str(part.get("text", "")))
            content = "".join(parts)
        role = str(data.get("role", ""))
        return cls(
            role=role,
            content=str(content),
            name=data.get("name"),
            tool_calls=[ToolCall.from_dict(c) for c in data.get("tool_calls") or []],
            tool_call_id=data.get("tool_call_id"),
            untrusted=role == "tool" or bool(data.get("untrusted", False)),  # a tool's output is never trusted
        ).validate()


def validate_conversation(messages: Iterable[Message]) -> list[Message]:
    """Structural checks for a whole conversation."""
    items = [m.validate() for m in messages]
    if not items:
        raise ConfigError("a conversation needs at least one message")
    for i, message in enumerate(items):
        if message.role == "system" and i != 0:
            raise ConfigError("a system message may only appear first")
    open_calls: set[str] = set()
    for message in items:
        if message.role == "assistant":
            open_calls.update(call.id for call in message.tool_calls)
        elif message.role == "tool" and message.tool_call_id not in open_calls:
            raise ConfigError(f"tool message answers unknown tool_call_id {message.tool_call_id!r}")
    return items
