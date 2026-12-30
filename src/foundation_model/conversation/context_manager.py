"""Fitting conversations into the context window.

Policy: keep the system message and the most recent turns; drop whole messages from the
oldest end until the rendered prompt plus the generation budget fits.  If the newest
message alone does not fit, it is truncated from the left (keeping its end) and the
report says so.  Nothing is summarized or "remembered": dropped turns are simply gone
from the prompt (this is context management, not learned memory).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from foundation_model.conversation.messages import Message
from foundation_model.conversation.templates import ConversationTemplate, RenderedConversation
from foundation_model.core.errors import ContextLengthError


@dataclass
class FitReport:
    dropped_messages: int = 0
    truncated_last_message: bool = False
    prompt_tokens: int = 0
    budget: int = 0
    notes: list[str] = field(default_factory=list)


class ContextManager:
    """Fits conversations to ``max_context_tokens``; ``tools`` (definitions described in the system turn)
    count against it like the system message, and are never dropped."""

    def __init__(self, template: ConversationTemplate, max_context_tokens: int, *,
                 tools: Sequence[Mapping[str, Any]] | None = None) -> None:
        if max_context_tokens < 8:
            raise ValueError("max_context_tokens is too small")
        self.template = template
        self.max_context_tokens = max_context_tokens
        self.tools = list(tools) if tools else None

    def _render(self, messages: list[Message]) -> RenderedConversation:
        if self.tools:
            return self.template.render(messages, tools=self.tools)
        return self.template.render(messages)

    def fit(
        self, messages: Sequence[Message], *, reserve_for_generation: int
    ) -> tuple[list[Message], RenderedConversation, FitReport]:
        budget = self.max_context_tokens - reserve_for_generation
        if budget < 4:
            raise ContextLengthError(
                f"reserving {reserve_for_generation} tokens for generation leaves no room for the prompt "
                f"(context window {self.max_context_tokens})"
            )
        report = FitReport(budget=budget)
        items = list(messages)
        system = items[:1] if items and items[0].role == "system" else []
        turns = items[len(system) :]
        rendered = self._render(system + turns)
        while len(rendered) > budget and len(turns) > 1:
            turns = turns[1:]
            # never start the kept history with orphaned tool results
            while len(turns) > 1 and turns[0].role == "tool":
                turns = turns[1:]
                report.dropped_messages += 1
            report.dropped_messages += 1
            rendered = self._render(system + turns)
        if len(rendered) > budget:
            turns = [self._truncate_left(turns[-1], system, budget)] if turns else []
            report.truncated_last_message = True
            rendered = self._render(system + turns)
            if len(rendered) > budget:
                raise ContextLengthError("the system message alone does not fit in the context window")
        if report.dropped_messages:
            report.notes.append(f"dropped {report.dropped_messages} oldest message(s) to fit the context window")
        report.prompt_tokens = len(rendered)
        return system + turns, rendered, report

    def _truncate_left(self, message: Message, system: list[Message], budget: int) -> Message:
        overhead = len(self._render(system + [replace(message, content="", tool_calls=[])]))
        room = budget - overhead
        if room <= 0:
            raise ContextLengthError("the system message alone does not fit in the context window")
        tok = self.template.tok
        ids = tok.encode(message.content, add_bos=False, add_eos=False)
        kept = tok.decode(ids[-room:]) if room < len(ids) else message.content
        candidate = replace(message, content=kept, tool_calls=[])
        # decoding a byte-level cut can merge/split characters; shrink until it fits
        while len(self._render(system + [candidate])) > budget and candidate.content:
            candidate = replace(candidate, content=candidate.content[max(1, len(candidate.content) // 20) :])
        return candidate
