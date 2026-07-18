"""Normalized data model.

Two orthogonal layers feed this schema:

  * the *trace envelope* (platform: Langfuse / Helicone) carries model, usage,
    cost, timestamps and the session/parent identifiers;
  * the *messages* (framework: OpenAI / Anthropic / LangChain) are normalized
    into tagged :class:`Message` objects.

Detectors only ever see :class:`NormalizedTrace` — never raw provider JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class MessageKind(str, Enum):
    """What a message *is*, independent of its transport role."""

    SYSTEM = "system"        # static instructions / persona
    HISTORY = "history"      # prior turns re-sent on every call
    RETRIEVED = "retrieved"  # RAG chunks / tool results injected into the prompt
    USER = "user"            # the current user query
    OUTPUT = "output"        # the model completion
    CARRIED = "carried"      # server-managed context billed but not visible locally

    def __str__(self) -> str:  # nicer rendering
        return self.value


class StateStrategy(str, Enum):
    """How a conversation carries state between turns (OpenAI Agents SDK).

    App-managed strategies keep the full input list on the client, so every
    segment is visible and attributable. Server-managed strategies send only
    the new turn; the carried context is still billed (it shows up in
    ``usage.input_tokens``) but must be fetched from OpenAI to be itemized.
    """

    HISTORY = "history"                        # result.history — app-managed
    SESSION = "session"                        # SQLiteSession   — app-managed
    CONVERSATION_ID = "conversation"           # Conversations API — server-managed
    PREVIOUS_RESPONSE_ID = "previous_response" # Responses API     — server-managed
    UNKNOWN = "unknown"

    @property
    def is_app_managed(self) -> bool:
        return self in (StateStrategy.HISTORY, StateStrategy.SESSION)

    def __str__(self) -> str:
        return self.value


@dataclass
class Message:
    """A single normalized message within a trace."""

    role: str            # transport role: system / user / assistant / tool
    kind: MessageKind    # semantic kind (see MessageKind)
    content: str
    position: int        # order within the request (0-based)


@dataclass
class Usage:
    """Provider-reported token usage. Any field may be ``None`` if absent."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache_read_tokens: Optional[int] = None   # prompt-cache hits (billed cheap)
    cache_write_tokens: Optional[int] = None  # prompt-cache writes

    @property
    def has_input(self) -> bool:
        return self.input_tokens is not None

    @property
    def total(self) -> Optional[int]:
        if self.input_tokens is None and self.output_tokens is None:
            return None
        return (self.input_tokens or 0) + (self.output_tokens or 0)


@dataclass
class NormalizedTrace:
    """The single shape every detector operates on.

    One :class:`NormalizedTrace` == one model generation (one billed call).
    """

    trace_id: str
    model: str
    messages: List[Message]
    usage: Usage
    cost: Optional[float] = None            # provider-reported total $, if any
    timestamp: Optional[datetime] = None
    session_id: Optional[str] = None
    parent_id: Optional[str] = None
    state_strategy: StateStrategy = StateStrategy.UNKNOWN
    # True when the full prompt is visible locally (app-managed state). When
    # False, usage.input_tokens still reflects the whole billed context but the
    # carried portion isn't itemized in ``messages``.
    context_complete: bool = True
    raw_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def input_messages(self) -> List[Message]:
        return [m for m in self.messages if m.kind is not MessageKind.OUTPUT]

    @property
    def output_message(self) -> Optional[Message]:
        for m in self.messages:
            if m.kind is MessageKind.OUTPUT:
                return m
        return None
