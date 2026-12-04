"""In-memory conversation store (history for follow-up questions).

Conversations live in process memory and are dropped on restart or when the store
is full (least recently used first). Persistent history is an extension point.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from app.llm.base import Message


@dataclass
class Conversation:
    id: str
    source_id: str
    provider: str
    messages: list[Message] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    updated: float = field(default_factory=time.time)


class ConversationStore:
    def __init__(self, max_items: int = 200) -> None:
        self.max_items = max_items
        self._items: OrderedDict[str, Conversation] = OrderedDict()

    def get_or_create(
        self, conversation_id: str | None, source_id: str, provider: str
    ) -> Conversation:
        conv = self._items.get(conversation_id) if conversation_id else None
        # History is only meaningful for the same data source and provider.
        if conv is None or conv.source_id != source_id or conv.provider != provider:
            conv = Conversation(id=uuid.uuid4().hex, source_id=source_id, provider=provider)
            self._items[conv.id] = conv
        conv.updated = time.time()
        self._items.move_to_end(conv.id)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)
        return conv

    def drop_source(self, source_id: str) -> None:
        for key in [k for k, c in self._items.items() if c.source_id == source_id]:
            del self._items[key]
