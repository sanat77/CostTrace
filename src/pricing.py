"""Pricing: resolve per-model rates and turn token usage into dollars."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

import yaml

from .schema import Usage

_DEFAULT_PRICING = os.path.join(os.path.dirname(__file__), "pricing.yaml")

# When a model has no explicit cache_read rate we assume prompt-cache hits are
# billed at 10% of the input rate (a typical ~90% discount). Used only to
# estimate cache-related savings, never to compute the headline cost.
_ASSUMED_CACHE_DISCOUNT = 0.10


@dataclass
class ModelRate:
    """Dollars per 1,000,000 tokens for one model."""

    input: float
    output: float
    cache_read: Optional[float] = None
    cache_write: Optional[float] = None

    @property
    def effective_cache_read(self) -> float:
        if self.cache_read is not None:
            return self.cache_read
        return self.input * _ASSUMED_CACHE_DISCOUNT


class Pricer:
    """Loads a versioned pricing table and computes costs from token usage."""

    _PER = 1_000_000

    def __init__(self, path: Optional[str] = None):
        self.path = path or _DEFAULT_PRICING
        with open(self.path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        self.version: str = str(data.get("version", "unknown"))
        self._aliases: Dict[str, str] = data.get("aliases", {}) or {}
        self._models: Dict[str, ModelRate] = {}
        for name, rate in (data.get("models", {}) or {}).items():
            self._models[name] = ModelRate(
                input=float(rate["input"]),
                output=float(rate["output"]),
                cache_read=_opt_float(rate.get("cache_read")),
                cache_write=_opt_float(rate.get("cache_write")),
            )

    # -- rate resolution ----------------------------------------------------
    def rate(self, model: str) -> Optional[ModelRate]:
        if model in self._models:
            return self._models[model]
        # alias prefixes
        for prefix, target in self._aliases.items():
            if model.startswith(prefix) and target in self._models:
                return self._models[target]
        # longest matching model-name prefix (e.g. "gpt-4o-2024-08-06")
        best = None
        for name, rate in self._models.items():
            if model.startswith(name):
                if best is None or len(name) > len(best[0]):
                    best = (name, rate)
        return best[1] if best else None

    # -- cost helpers -------------------------------------------------------
    def input_cost(
        self, model: str, input_tokens: int, cache_read_tokens: int = 0
    ) -> float:
        rate = self.rate(model)
        if rate is None:
            return 0.0
        cache_read_tokens = min(cache_read_tokens or 0, input_tokens)
        full = input_tokens - cache_read_tokens
        return (
            full * rate.input + cache_read_tokens * rate.effective_cache_read
        ) / self._PER

    def output_cost(self, model: str, output_tokens: int) -> float:
        rate = self.rate(model)
        if rate is None:
            return 0.0
        return (output_tokens or 0) * rate.output / self._PER

    def cost(self, model: str, usage: Usage) -> float:
        return self.input_cost(
            model, usage.input_tokens or 0, usage.cache_read_tokens or 0
        ) + self.output_cost(model, usage.output_tokens or 0)

    def cache_savings_rate(self, model: str) -> float:
        """Dollars saved per token when a token is a cache hit vs. full price."""
        rate = self.rate(model)
        if rate is None:
            return 0.0
        return max(0.0, rate.input - rate.effective_cache_read) / self._PER


def _opt_float(v) -> Optional[float]:
    return None if v is None else float(v)
