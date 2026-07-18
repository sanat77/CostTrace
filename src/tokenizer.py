"""Token counting.

Uses real provider tokenizers via ``tiktoken`` when installed; otherwise falls
back to a deterministic character-based estimate so the tool always runs.
"""

from __future__ import annotations

from typing import Optional

try:  # optional dependency
    import tiktoken

    _HAS_TIKTOKEN = True
except Exception:  # pragma: no cover - import guard
    _HAS_TIKTOKEN = False


# Rough bytes-per-token used by the fallback estimator. ~4 chars/token is the
# widely cited average for English text with BPE tokenizers.
_FALLBACK_CHARS_PER_TOKEN = 4


class Tokenizer:
    """Counts tokens for a given model, with a graceful fallback."""

    def __init__(self, model: str):
        self.model = model
        self._enc = None
        self.exact = False
        if _HAS_TIKTOKEN:
            self._enc = self._load_encoding(model)
            self.exact = self._enc is not None

    @staticmethod
    def _load_encoding(model: str):
        try:
            return tiktoken.encoding_for_model(model)
        except Exception:
            try:
                # Reasonable default for modern OpenAI-style models.
                return tiktoken.get_encoding("cl100k_base")
            except Exception:
                return None

    def count(self, text: Optional[str]) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text))
        return max(1, round(len(text) / _FALLBACK_CHARS_PER_TOKEN))
