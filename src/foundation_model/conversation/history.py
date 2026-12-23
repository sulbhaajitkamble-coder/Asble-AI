"""Conversation history storage (plain context storage, not learned memory).

:class:`ConversationStore` keeps conversations in memory with size limits and can
optionally append them to a local JSONL file.  The model does not learn from this store;
it only receives whatever messages are placed in its prompt.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from foundation_model.conversation.messages import Message
from foundation_model.core.errors import ResourceLimitError


class ConversationStore:
    def __init__(
        self,
        *,
        max_conversations: int = 1000,
        max_messages_per_conversation: int = 500,
        persist_path: str | Path | None = None,
    ) -> None:
        self.max_conversations = max_conversations
        self.max_messages = max_messages_per_conversation
        self.persist_path = Path(persist_path) if persist_path else None
        self._data: OrderedDict[str, list[Message]] = OrderedDict()
        self._lock = threading.Lock()

    def create(self) -> str:
        conversation_id = uuid.uuid4().hex
        with self._lock:
            self._data[conversation_id] = []
            while len(self._data) > self.max_conversations:
                self._data.popitem(last=False)  # evict least recently used
        return conversation_id

    def append(self, conversation_id: str, message: Message) -> None:
        message.validate()
        with self._lock:
            if conversation_id not in self._data:
                raise KeyError(f"unknown conversation {conversation_id!r}")
            history = self._data[conversation_id]
            if len(history) >= self.max_messages:
                raise ResourceLimitError(f"conversation {conversation_id} reached {self.max_messages} messages")
            history.append(message)
            self._data.move_to_end(conversation_id)
            if self.persist_path is not None:
                self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                record = {"conversation_id": conversation_id, "time": time.time(), "message": message.to_dict()}
                with self.persist_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def get(self, conversation_id: str) -> list[Message]:
        with self._lock:
            if conversation_id not in self._data:
                raise KeyError(f"unknown conversation {conversation_id!r}")
            return list(self._data[conversation_id])

    def delete(self, conversation_id: str) -> bool:
        with self._lock:
            return self._data.pop(conversation_id, None) is not None

    def __len__(self) -> int:
        return len(self._data)
