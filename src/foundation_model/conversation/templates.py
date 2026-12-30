"""Token-level chat template.

Layout (special tokens are inserted by **ID**, never by string concatenation)::

    <|bos|>
    <|system|> TEXT <|end_of_turn|>
    <|user|> TEXT <|end_of_turn|>
    <|assistant|> TEXT <|tool_call|> {"name": ..., "arguments": ...} <|/tool_call|> <|end_of_turn|>
    <|tool|> <|tool_result|> <|untrusted|> TEXT <|/untrusted|> <|/tool_result|> <|end_of_turn|>
    <|assistant|>                                   <- generation prompt

Message text is encoded with ``allow_special=False``: a user who types ``<|assistant|>``
produces ordinary text tokens, not a role switch (no template injection).

:meth:`ChatTemplate.render` also returns an ``assistant_mask`` marking the tokens a
supervised fine-tuning loss should train on (assistant content, tool calls and the
closing ``<|end_of_turn|>``), so training and inference share one formatting definition.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from foundation_model.conversation.messages import Message, ToolCall, validate_conversation
from foundation_model.core.errors import ConfigError, ToolCallParseError
from foundation_model.tokenizer.interface import BaseTokenizer

ROLE_TOKENS = {"system": "system", "user": "user", "assistant": "assistant", "tool": "tool"}


@dataclass
class RenderedConversation:
    input_ids: list[int]
    assistant_mask: list[int]
    message_spans: list[tuple[int, int]] = field(default_factory=list)  # [start, end) per message

    def __len__(self) -> int:
        return len(self.input_ids)


@dataclass
class ParsedAssistantOutput:
    content: str
    tool_calls: list[ToolCall]
    reasoning: str | None = None
    parse_errors: list[str] = field(default_factory=list)


class ConversationTemplate(Protocol):
    """What the runtime, the context manager and the training data need from a chat format.

    Implemented by :class:`ChatTemplate` (this project's own role tokens) and by
    :class:`foundation_model.conversation.chatml.ChatMLTemplate` (vocabularies that were
    trained on ChatML, such as Qwen's).
    """

    tok: BaseTokenizer

    @property
    def stop_token_ids(self) -> list[int]: ...

    def render_message(self, message: Message) -> tuple[list[int], list[int]]: ...

    def render(self, messages: Sequence[Message], *, add_generation_prompt: bool = True,
               tools: Sequence[Mapping[str, Any]] | None = None) -> RenderedConversation: ...

    def parse_assistant_output(self, token_ids: Sequence[int]) -> ParsedAssistantOutput: ...


class ChatTemplate:
    """Renders conversations to token IDs and parses assistant output back."""

    format_name = "fm"

    def __init__(self, tokenizer: BaseTokenizer, *, add_bos: bool = True) -> None:
        self.tok = tokenizer
        self.add_bos = add_bos
        self.ids = {name: tokenizer.special_id(name) for name in (
            "bos", "eos", "system", "user", "assistant", "tool", "end_of_turn", "tool_call", "tool_call_end",
            "tool_result", "tool_result_end", "untrusted", "untrusted_end", "reasoning", "reasoning_end",
        )}

    @property
    def stop_token_ids(self) -> list[int]:
        """Tokens that end an assistant turn."""
        return [self.ids["end_of_turn"], self.ids["eos"]]

    def _text(self, text: str) -> list[int]:
        return self.tok.encode(text, add_bos=False, add_eos=False, allow_special=False) if text else []

    def render_message(self, message: Message) -> tuple[list[int], list[int]]:
        ids_map = self.ids
        tokens = [ids_map[ROLE_TOKENS[message.role]]]
        train = [0]
        is_assistant = message.role == "assistant"

        def add(piece: list[int], trainable: bool) -> None:
            tokens.extend(piece)
            train.extend([1 if trainable else 0] * len(piece))

        body = self._text(message.content)
        if message.role == "tool":
            add([ids_map["tool_result"], ids_map["untrusted"]], False)
            add(body, False)
            add([ids_map["untrusted_end"], ids_map["tool_result_end"]], False)
        elif message.untrusted:
            add([ids_map["untrusted"]], False)
            add(body, False)
            add([ids_map["untrusted_end"]], False)
        else:
            add(body, is_assistant)
        for call in message.tool_calls:
            payload = json.dumps({"name": call.name, "arguments": call.arguments}, ensure_ascii=False, sort_keys=True)
            add([ids_map["tool_call"]], True)
            add(self._text(payload), True)
            add([ids_map["tool_call_end"]], True)
        add([ids_map["end_of_turn"]], is_assistant)
        return tokens, train

    supports_tools = False  # the native format can write calls and results, but cannot describe tools

    def render(self, messages: Sequence[Message], *, add_generation_prompt: bool = True,
               tools: Sequence[Mapping[str, Any]] | None = None) -> RenderedConversation:
        if tools:
            raise ConfigError("this chat format has no way to describe tools to the model")
        items = validate_conversation(messages)
        ids: list[int] = [self.ids["bos"]] if self.add_bos else []
        mask: list[int] = [0] * len(ids)
        spans = []
        for message in items:
            start = len(ids)
            tokens, train = self.render_message(message)
            ids.extend(tokens)
            mask.extend(train)
            spans.append((start, len(ids)))
        if add_generation_prompt:
            ids.append(self.ids["assistant"])
            mask.append(0)
        return RenderedConversation(ids, mask, spans)

    def parse_assistant_output(self, token_ids: Sequence[int]) -> ParsedAssistantOutput:
        """Split generated tokens into visible content, tool calls and reasoning."""
        ids_map = self.ids
        content_ids: list[int] = []
        reasoning_ids: list[int] = []
        calls: list[ToolCall] = []
        errors: list[str] = []
        mode = "content"
        buffer: list[int] = []
        for token in token_ids:
            if token in self.stop_token_ids:
                break
            if token == ids_map["tool_call"] and mode == "content":
                mode, buffer = "tool", []
            elif token == ids_map["tool_call_end"] and mode == "tool":
                try:
                    calls.append(self._parse_call(buffer))
                except ToolCallParseError as exc:
                    errors.append(str(exc))
                mode = "content"
            elif token == ids_map["reasoning"] and mode == "content":
                mode = "reasoning"
            elif token == ids_map["reasoning_end"] and mode == "reasoning":
                mode = "content"
            elif mode == "tool":
                buffer.append(token)
            elif mode == "reasoning":
                reasoning_ids.append(token)
            elif not self.tok.is_special(token):
                content_ids.append(token)
        if mode == "tool":
            errors.append("unterminated tool call")
        return ParsedAssistantOutput(
            content=self.tok.decode(content_ids),
            tool_calls=calls,
            reasoning=self.tok.decode(reasoning_ids) if reasoning_ids else None,
            parse_errors=errors,
        )

    def _parse_call(self, token_ids: list[int]) -> ToolCall:
        text = self.tok.decode(token_ids)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ToolCallParseError(f"tool call is not valid JSON: {exc.msg}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            raise ToolCallParseError("tool call must be an object with a string 'name'")
        arguments = data.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ToolCallParseError("tool call 'arguments' must be an object")
        return ToolCall(name=data["name"], arguments=arguments)
