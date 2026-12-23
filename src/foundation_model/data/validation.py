"""Schema validation for structured training records (conversations, preferences)."""

from __future__ import annotations

from typing import Any

from foundation_model.conversation.messages import Message, validate_conversation
from foundation_model.core.errors import ConfigError


def validate_conversation_record(record: dict[str, Any]) -> list[str]:
    """``{"messages": [{"role": ..., "content": ...}, ...]}`` with at least one assistant turn."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return ["'messages' must be a non-empty list"]
    try:
        parsed = validate_conversation([Message.from_dict(m) for m in messages])
    except (ConfigError, TypeError, AttributeError) as exc:
        return [str(exc)]
    if not any(m.role == "assistant" for m in parsed):
        return ["conversation has no assistant message to learn from"]
    return []


def validate_preference_record(record: dict[str, Any]) -> list[str]:
    """``{"prompt": [...messages...] | str, "chosen": str, "rejected": str}``."""
    issues = []
    prompt = record.get("prompt")
    if isinstance(prompt, list):
        try:
            validate_conversation([Message.from_dict(m) for m in prompt])
        except (ConfigError, TypeError, AttributeError) as exc:
            issues.append(f"prompt: {exc}")
    elif not isinstance(prompt, str) or not prompt.strip():
        issues.append("'prompt' must be a non-empty string or a list of messages")
    for key in ("chosen", "rejected"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            issues.append(f"'{key}' must be a non-empty string")
    if not issues and record["chosen"] == record["rejected"]:
        issues.append("'chosen' and 'rejected' are identical")
    return issues
