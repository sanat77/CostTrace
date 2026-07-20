"""Shared value types.

Kept intentionally small. The richer analysis model (per-message
classification, per-call traces) will be defined when we build the brains,
against the concrete OpenAI Responses data we now fetch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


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
