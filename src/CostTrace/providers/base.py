"""Provider layer contracts.

A provider turns a validated ``CaptureRecord`` (provider tag + ids) into a
``ConversationTrace`` by fetching from the backend. Fetching is *resilient*:
any id that is malformed, missing, or expired is rejected and recorded, and
processing continues — so the caller ends with (a) only valid traces and (b) a
full account of what was dropped and why.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..capture_schema import CaptureRecord
from ..trace import ConversationTrace


@dataclass
class Rejection:
    """A record of one dropped input and the reason."""

    scope: str                         # "conversation" | "response" | "provider"
    identifier: str                    # the offending conv/resp id (or provider tag)
    reason: str
    conversation_id: Optional[str] = None

    def __str__(self) -> str:
        loc = f" in {self.conversation_id}" if self.conversation_id else ""
        return f"[{self.scope}] {self.identifier}{loc}: {self.reason}"


@dataclass
class FetchReport:
    """Result of fetching a whole capture file: valid traces + rejections."""

    conversations: List[ConversationTrace] = field(default_factory=list)
    rejections: List[Rejection] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.rejections

    @property
    def fetched_calls(self) -> int:
        return sum(len(c.calls) for c in self.conversations)

    def rejections_by_scope(self, scope: str) -> List[Rejection]:
        return [r for r in self.rejections if r.scope == scope]


class BaseProvider(ABC):
    """Fetches one record's ids into a ConversationTrace, resiliently."""

    #: registry tag; must match capture_schema.Provider values
    tag: str = ""

    @abstractmethod
    def fetch_record(
        self, record: CaptureRecord
    ) -> Tuple[Optional[ConversationTrace], List[Rejection]]:
        """Return (trace, rejections).

        ``trace`` is None if the whole record is unusable (e.g. no valid
        responses). ``rejections`` lists every dropped id with a reason.
        """
        raise NotImplementedError
