"""Request schemas for the OpenAI-compatible endpoints (pydantic v2).

A request field this server does not implement is rejected with HTTP 400
(``unsupported_parameter``), never silently ignored: an ignored ``tools``, ``stream_options``
or misspelt ``max_new_tokens`` would change what the client gets without telling it.  That
covers known OpenAI options (``n > 1``, ``logprobs``, ``logit_bias``, ``echo``, ``tools``,
structured ``response_format`` ...) and unknown field names alike.  Two exceptions: the
fields in ``NO_EFFECT_FIELDS``, which only label, store or route requests on hosted services,
are accepted and have no effect here; and a field sent as ``null`` counts as not sent.

Message objects keep ignoring unknown keys (``refusal``, ``annotations`` ...), so that
assistant messages returned by other OpenAI-style servers can be sent back as history.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_STOP = 16

# Accepted for client compatibility.  On hosted services they label, store or route requests,
# or (``parallel_tool_calls``) apply only to tool calling, which is rejected anyway; none of
# them changes what this server generates.
NO_EFFECT_FIELDS = frozenset({"user", "metadata", "store", "service_tier", "parallel_tool_calls"})

_MAX_NAMES_SHOWN = 8


def _names(names: list[str]) -> str:
    shown = [name if len(name) <= 64 else name[:61] + "..." for name in names[:_MAX_NAMES_SHOWN]]
    more = len(names) - len(shown)
    return ", ".join(shown) + (f" (and {more} more)" if more else "")


class _Request(BaseModel):
    model_config = ConfigDict(extra="allow")  # kept, then rejected in unsupported()

    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=0)
    temperature: float = Field(default=1.0, ge=0.0, le=10.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)  # extension
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)  # extension
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=10.0)  # extension
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    n: int = 1
    logprobs: Any = None
    logit_bias: dict[str, float] | None = None

    def stop_list(self) -> list[str]:
        if self.stop is None:
            return []
        return [self.stop] if isinstance(self.stop, str) else list(self.stop)

    def unknown_fields(self) -> list[str]:
        """Names of fields this server does not implement, sent with a non-null value."""
        extra = self.model_extra or {}
        return sorted(name for name, value in extra.items() if value is not None and name not in NO_EFFECT_FIELDS)

    def unsupported(self) -> list[str]:
        problems = []
        unknown = self.unknown_fields()
        if unknown:
            problems.append(f"unsupported or unknown field(s): {_names(unknown)}")
        if self.n != 1:
            problems.append("n must be 1")
        if self.logprobs not in (None, False, 0):
            problems.append("logprobs is not supported")
        if self.logit_bias:
            problems.append("logit_bias is not supported")
        if len(self.stop_list()) > MAX_STOP:
            problems.append(f"at most {MAX_STOP} stop sequences")
        return problems


class CompletionRequest(_Request):
    prompt: str | list[str]
    echo: bool = False
    best_of: int | None = None
    suffix: str | None = None

    def prompts(self) -> list[str]:
        return [self.prompt] if isinstance(self.prompt, str) else list(self.prompt)

    def unsupported(self) -> list[str]:
        problems = super().unsupported()
        if self.echo:
            problems.append("echo is not supported")
        if self.best_of not in (None, 1):
            problems.append("best_of is not supported")
        if self.suffix:
            problems.append("suffix is not supported")
        return problems


class ChatMessageIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    # Asble extension: true marks a system or user message as untrusted text (a document, a web
    # page): the chat template writes it as data.  It can only lower trust: a tool's output is
    # always untrusted.
    untrusted: bool | None = None


class ChatCompletionRequest(_Request):
    messages: list[ChatMessageIn]
    max_completion_tokens: int | None = Field(default=None, ge=0)
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    response_format: dict[str, Any] | None = None

    def unsupported(self) -> list[str]:
        problems = super().unsupported()
        if self.tools:
            problems.append("tool definitions are not supported by this endpoint yet (see docs/INFERENCE.md)")
        if self.tool_choice not in (None, "none", "auto"):
            problems.append("tool_choice other than 'none' or 'auto' is not supported (no tool calling through the API)")
        if self.response_format and self.response_format.get("type") not in (None, "text"):
            problems.append("only response_format type 'text' is supported")
        return problems


class TokenizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    add_special_tokens: bool = True


class DetokenizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tokens: list[int]
    skip_special_tokens: bool = False
