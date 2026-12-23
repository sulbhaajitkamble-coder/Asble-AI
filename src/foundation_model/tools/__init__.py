"""Tool use: specifications, registry, permission policy and a timed dispatcher.

Registration never implies permission: the default :class:`ToolPolicy` denies every call.
"""

from foundation_model.tools.builtin import (
    CALCULATOR,
    CURRENT_TIME,
    TEXT_STATS,
    calculate,
    default_registry,
    make_document_search_tool,
)
from foundation_model.tools.dispatcher import ToolDispatcher, ToolResult
from foundation_model.tools.permissions import ToolPolicy
from foundation_model.tools.registry import ToolRegistry
from foundation_model.tools.schemas import SAFE, SENSITIVE, ToolSpec

__all__ = [
    "CALCULATOR",
    "CURRENT_TIME",
    "SAFE",
    "SENSITIVE",
    "TEXT_STATS",
    "ToolDispatcher",
    "ToolPolicy",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "calculate",
    "default_registry",
    "make_document_search_tool",
]
