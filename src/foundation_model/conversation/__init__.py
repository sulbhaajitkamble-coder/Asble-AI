"""Conversations: messages, the token-level chat template, context fitting and history."""

from foundation_model.conversation.context_manager import ContextManager, FitReport
from foundation_model.conversation.history import ConversationStore
from foundation_model.conversation.messages import ROLES, Message, ToolCall, validate_conversation
from foundation_model.conversation.templates import ChatTemplate, ParsedAssistantOutput, RenderedConversation

__all__ = [
    "ROLES",
    "ChatTemplate",
    "ContextManager",
    "ConversationStore",
    "FitReport",
    "Message",
    "ParsedAssistantOutput",
    "RenderedConversation",
    "ToolCall",
    "validate_conversation",
]
