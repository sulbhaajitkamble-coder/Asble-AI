"""ChatML, the chat format of the Qwen2 family, and the template factory.

Layout (``<|im_start|>`` / ``<|im_end|>`` are inserted by **ID**)::

    <|im_start|>system\\n TEXT <|im_end|>\\n
    <|im_start|>user\\n TEXT <|im_end|>\\n
    <|im_start|>assistant\\n TEXT [<tool_call>\\n{"name": ..., "arguments": ...}\\n</tool_call>] <|im_end|>\\n
    <|im_start|>user\\n<tool_response>\\n TEXT \\n</tool_response><|im_end|>\\n      (a tool result)
    <|im_start|>assistant\\n                                                  <- generation prompt

This reproduces the token sequence of the model's published chat template: the role line
and the message text are encoded as one piece, exactly as a tokenizer encoding the
rendered string between special tokens would.  Message text is encoded with the
tokenizer's plain pipeline, so a user who types ``<|im_start|>`` gets ordinary text tokens.

The assistant mask marks what supervised fine-tuning trains on: the assistant's text,
its tool calls and the closing ``<|im_end|>`` (not the role line, not the newline after).
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from foundation_model.conversation.messages import Message, ToolCall, validate_conversation
from foundation_model.conversation.templates import (
    ChatTemplate,
    ConversationTemplate,
    ParsedAssistantOutput,
    RenderedConversation,
)
from foundation_model.core.errors import ToolCallParseError
from foundation_model.tokenizer.interface import BaseTokenizer

__all__ = ["ChatMLTemplate", "chat_template_for"]


class ChatMLTemplate:
    """Renders conversations in ChatML and parses assistant output (Qwen2 / Qwen2.5 layout)."""

    format_name = "chatml"

    def __init__(self, tokenizer: BaseTokenizer, *, default_system: str | None = None) -> None:
        self.tok = tokenizer
        self.add_bos = False
        self.default_system = default_system
        self.im_start = tokenizer.special_id("<|im_start|>")
        self.im_end = tokenizer.special_id("<|im_end|>")
        self.end_of_text = tokenizer.eos_id
        self.tool_call_start = tokenizer.token_to_id("<tool_call>")
        self.tool_call_end = tokenizer.token_to_id("</tool_call>")
        self._newline = self._text("\n")

    @property
    def stop_token_ids(self) -> list[int]:
        return sorted({self.im_end, self.end_of_text})

    def _text(self, text: str) -> list[int]:
        return self.tok.encode(text, add_bos=False, add_eos=False, allow_special=False) if text else []

    def _header_length(self, header_text: str, joint: list[int]) -> int:
        """How many leading tokens of ``joint`` belong to the role line alone.

        Usually the role line encodes on its own (``assistant``, ``\n``); when the message
        starts with whitespace, the newline merges into the message's first token, which
        then counts as message text.
        """
        header = self._text(header_text)
        if joint[:len(header)] == header:
            return len(header)
        count, text = 0, ""
        while count < len(joint):
            piece = text + self.tok.decode([joint[count]])
            if not (header_text.startswith(piece) and len(piece) < len(header_text)):
                break
            text, count = piece, count + 1
        return count

    def render_message(self, message: Message) -> tuple[list[int], list[int]]:
        role = message.role
        body = message.content
        if role == "tool":
            role, body = "user", f"<tool_response>\n{message.content}\n</tool_response>"
        is_assistant = message.role == "assistant"
        if message.tool_calls:
            # Tool-call markers are added tokens: insert them by ID around plain-encoded JSON.
            header = self._text(f"{role}\n")
            joint, mask_body = self._render_with_calls(message, header)
            head = len(header)
        else:
            joint = self._text(f"{role}\n{body}")  # one piece, as the published template is tokenized
            head = self._header_length(f"{role}\n", joint)
            mask_body = [1 if is_assistant else 0] * (len(joint) - head)
        tokens = [self.im_start, *joint, self.im_end, *self._newline]
        train = [0] + [0] * head + mask_body + [1 if is_assistant else 0] + [0] * len(self._newline)
        return tokens, train

    def _render_with_calls(self, message: Message, header: list[int]) -> tuple[list[int], list[int]]:
        if self.tool_call_start is None or self.tool_call_end is None:
            raise ToolCallParseError("this vocabulary has no <tool_call> tokens")
        ids = list(header)
        if message.content:
            ids += self._text(message.content + "\n")
        for i, call in enumerate(message.tool_calls):
            payload = json.dumps({"name": call.name, "arguments": call.arguments}, ensure_ascii=False)
            ids += [self.tool_call_start, *self._text(f"\n{payload}\n"), self.tool_call_end]
            if i + 1 < len(message.tool_calls):
                ids += self._newline
        trainable = 1 if message.role == "assistant" else 0
        return ids, [trainable] * (len(ids) - len(header))

    def render(self, messages: Sequence[Message], *, add_generation_prompt: bool = True) -> RenderedConversation:
        items = list(validate_conversation(messages))
        if self.default_system is not None and items[0].role != "system":
            items.insert(0, Message("system", self.default_system))
        ids: list[int] = []
        mask: list[int] = []
        spans = []
        for message in items:
            start = len(ids)
            tokens, train = self.render_message(message)
            ids.extend(tokens)
            mask.extend(train)
            spans.append((start, len(ids)))
        if add_generation_prompt:
            prompt = [self.im_start, *self._text("assistant\n")]
            ids.extend(prompt)
            mask.extend([0] * len(prompt))
        return RenderedConversation(ids, mask, spans)

    def parse_assistant_output(self, token_ids: Sequence[int]) -> ParsedAssistantOutput:
        content_ids: list[int] = []
        calls: list[ToolCall] = []
        errors: list[str] = []
        buffer: list[int] | None = None
        for token in token_ids:
            if token in (self.im_end, self.end_of_text):
                break
            if token == self.tool_call_start and buffer is None:
                buffer = []
            elif token == self.tool_call_end and buffer is not None:
                try:
                    calls.append(self._parse_call(buffer))
                except ToolCallParseError as exc:
                    errors.append(str(exc))
                buffer = None
            elif buffer is not None:
                buffer.append(token)
            elif not self.tok.is_special(token):
                content_ids.append(token)
        if buffer is not None:
            errors.append("unterminated tool call")
        return ParsedAssistantOutput(content=self.tok.decode(content_ids).strip("\n"), tool_calls=calls, parse_errors=errors)

    def _parse_call(self, token_ids: list[int]) -> ToolCall:
        text = self.tok.decode(token_ids).strip()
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


def chat_template_for(tokenizer: BaseTokenizer, *, default_system: str | None = None) -> ConversationTemplate:
    """The chat template a tokenizer's vocabulary was trained with."""
    if getattr(tokenizer, "chat_format", None) == "chatml":
        return ChatMLTemplate(tokenizer, default_system=default_system)
    return ChatTemplate(tokenizer)
