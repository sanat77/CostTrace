"""Internal trace model — the validated shape the brains will analyze.

Hierarchy:
    ConversationTrace          one conversation (session)
      └── CallTrace            one billed model call (one response_id)
            └── Message        one classified prompt/response item

A CallTrace carries the provider's real token usage; per-message dollar
allocation is derived later by the analyzer, never stored here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional

from .schema import Usage


class MessageKind(str, Enum):
    """What a message *is*, independent of its transport role."""

    SYSTEM = "system"        # static instructions / persona
    HISTORY = "history"      # prior turns re-sent on every call
    RETRIEVED = "retrieved"  # tool results / RAG chunks injected into the prompt
    USER = "user"            # the current user query
    OUTPUT = "output"        # the model completion

    def __str__(self) -> str:
        return self.value


@dataclass
class Message:
    """A single classified item within a call's prompt or its output."""

    role: str            # transport role: system / user / assistant / tool
    kind: MessageKind    # semantic kind (see MessageKind)
    content: str
    position: int        # order within the call (0-based)


@dataclass
class CallTrace:
    """One billed model call == one response_id."""

    response_id: str
    model: str
    usage: Usage
    messages: List[Message] = field(default_factory=list)
    conversation_id: Optional[str] = None
    previous_response_id: Optional[str] = None
    created_at: Optional[datetime] = None

    @property
    def input_messages(self) -> List[Message]:
        return [m for m in self.messages if m.kind is not MessageKind.OUTPUT]

    @property
    def output_message(self) -> Optional[Message]:
        for m in self.messages:
            if m.kind is MessageKind.OUTPUT:
                return m
        return None


@dataclass
class ConversationTrace:
    """One conversation (session) == an ordered list of billed calls."""

    conversation_id: str
    provider: str
    calls: List[CallTrace] = field(default_factory=list)

    @property
    def input_tokens(self) -> int:
        return sum(c.usage.input_tokens or 0 for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.usage.output_tokens or 0 for c in self.calls)

    @property
    def cached_tokens(self) -> int:
        return sum(c.usage.cache_read_tokens or 0 for c in self.calls)
