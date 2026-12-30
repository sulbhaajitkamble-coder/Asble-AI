"""The chat format of the DeepSeek-R1 distilled models (``DeepSeek-R1-Distill-Qwen-*``).

Layout (every marker is an added token, inserted by **ID**)::

    <｜begin▁of▁sentence｜> SYSTEM TEXT
    <｜User｜> TEXT
    <｜Assistant｜> ANSWER <｜end▁of▁sentence｜>
    <｜User｜> TEXT
    <｜Assistant｜><think>\\n                       <- generation prompt

as the published template writes it: the system text follows the begin-of-sentence token
directly, earlier answers are kept without their reasoning (the text after ``</think>``), and
the generation prompt opens the reasoning block, so output starts inside it.  The publisher
recommends no system prompt ("all instructions should be contained within the user
prompt"); one given is still rendered where the template puts it.  Message text is encoded
with the tokenizer's plain pipeline, so typed markers stay ordinary text.  A system or user message
marked ``untrusted`` (a retrieved document) is written as an untrusted region, as the ChatML
template does (:func:`~foundation_model.conversation.chatml.untrusted_region`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from foundation_model.conversation.chatml import THINK_START, strip_reasoning, untrusted_region
from foundation_model.conversation.messages import Message, validate_conversation
from foundation_model.conversation.templates import ParsedAssistantOutput, RenderedConversation
from foundation_model.core.errors import ConfigError, ToolCallParseError
from foundation_model.tokenizer.interface import BaseTokenizer

__all__ = ["DeepSeekR1Template"]

BOS, USER, ASSISTANT, EOS = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>"


class DeepSeekR1Template:
    format_name = "deepseek-r1"
    thinking = "always"
    think = True

    def __init__(self, tokenizer: BaseTokenizer, *, default_system: str | None = None) -> None:
        self.tok = tokenizer
        self.add_bos = False  # rendered explicitly
        self.default_system = default_system
        ids = {name: tokenizer.token_to_id(name) for name in (BOS, USER, ASSISTANT, EOS, THINK_START)}
        missing = [name for name, value in ids.items() if value is None]
        if missing:
            raise ValueError(f"this vocabulary lacks the DeepSeek-R1 chat tokens {missing}")
        self.bos, self.user, self.assistant, self.eos, self.think_start = (
            int(ids[BOS]), int(ids[USER]), int(ids[ASSISTANT]), int(ids[EOS]), int(ids[THINK_START]))  # type: ignore[arg-type]
        self._newline = self._text("\n")

    def set_thinking(self, enabled: bool) -> None:  # always reasons
        return None

    @property
    def generation_prefix(self) -> str:
        return f"{THINK_START}\n"

    @property
    def stop_token_ids(self) -> list[int]:
        return [self.eos]

    def _text(self, text: str) -> list[int]:
        return self.tok.encode(text, add_bos=False, add_eos=False, allow_special=False) if text else []

    def render_message(self, message: Message) -> tuple[list[int], list[int]]:
        """One message's tokens and training mask (a system message's text follows the BOS token)."""
        if message.tool_calls or message.role == "tool":
            raise ToolCallParseError("the DeepSeek-R1 chat format is used here without tools")
        content = untrusted_region(message.content) if message.untrusted else message.content
        if message.role == "system":
            text = self._text(content)
            return text, [0] * len(text)
        if message.role == "user":
            piece = [self.user, *self._text(content)]
            return piece, [0] * len(piece)
        answer = self._text(strip_reasoning(message.content, lstrip=False))
        return [self.assistant, *answer, self.eos], [0] + [1] * len(answer) + [1]

    supports_tools = False

    def render(self, messages: Sequence[Message], *, add_generation_prompt: bool = True,
               tools: Sequence[Mapping[str, Any]] | None = None) -> RenderedConversation:
        if tools:
            raise ConfigError("the DeepSeek-R1 chat format has no way to describe tools to the model")
        items = list(validate_conversation(messages))
        if self.default_system is not None and items[0].role != "system":
            items.insert(0, Message("system", self.default_system))
        ids: list[int] = [self.bos]  # a system message (only ever first) continues right after it
        mask: list[int] = [0]
        spans: list[tuple[int, int]] = []
        for message in items:
            start = 0 if message.role == "system" else len(ids)
            tokens, train = self.render_message(message)
            ids += tokens
            mask += train
            spans.append((start, len(ids)))
        if add_generation_prompt:
            prompt = [self.assistant, self.think_start, *self._newline]
            ids += prompt
            mask += [0] * len(prompt)
        return RenderedConversation(ids, mask, spans)

    def parse_assistant_output(self, token_ids: Sequence[int]) -> ParsedAssistantOutput:
        content: list[int] = []
        for token in token_ids:
            if token == self.eos:
                break
            if not self.tok.is_special(token):
                content.append(token)
        return ParsedAssistantOutput(content=self.tok.decode(content).strip("\n"), tool_calls=[], parse_errors=[])
