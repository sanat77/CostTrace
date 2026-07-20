"""Pricing: resolve per-model rates and turn token usage into dollars.

Two sources of rates, same ``ModelRate`` shape:
  * the bundled ``pricing.yaml`` — small, offline, always available;
  * LiteLLM's community pricing JSON — ~3k models, kept current upstream.

LiteLLM is the recommended source (avoids hand-maintaining rates); the bundled
yaml is the offline fallback.
"""

from __future__ import annotations

import datetime
import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional, Union

import yaml

from .schema import Usage

_DEFAULT_PRICING = os.path.join(os.path.dirname(__file__), "pricing.yaml")

# Community-maintained pricing table (per-token USD, ~3000 models).
LITELLM_PRICING_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)

# When a model has no explicit cache_read rate we assume prompt-cache hits are
# billed at 10% of the input rate (a typical ~90% discount).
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
    """Resolves per-model rates and computes costs from token usage."""

    _PER = 1_000_000

    def __init__(
        self,
        path: Optional[str] = None,
        *,
        models: Optional[Dict[str, ModelRate]] = None,
        version: Optional[str] = None,
        aliases: Optional[Dict[str, str]] = None,
    ):
        # pre-built table (e.g. from LiteLLM)
        if models is not None:
            self.path = None
            self.version = version or "custom"
            self._aliases = aliases or {}
            self._models = models
            return

        # else load the bundled/versioned YAML table
        self.path = path or _DEFAULT_PRICING
        with open(self.path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        self.version = str(data.get("version", "unknown"))
        self._aliases = data.get("aliases", {}) or {}
        self._models = {}
        for name, rate in (data.get("models", {}) or {}).items():
            self._models[name] = ModelRate(
                input=float(rate["input"]),
                output=float(rate["output"]),
                cache_read=_opt_float(rate.get("cache_read")),
                cache_write=_opt_float(rate.get("cache_write")),
            )

    # -- alternate constructors --------------------------------------------
    @classmethod
    def from_litellm(cls, source: Optional[Union[str, os.PathLike]] = None) -> "Pricer":
        """Build a Pricer from LiteLLM's pricing JSON (a URL or local file).

        Defaults to fetching the upstream URL. Pass a local path to use a cached
        snapshot (recommended for reproducibility and offline use).
        """
        src = str(source) if source is not None else LITELLM_PRICING_URL
        raw = _load_litellm_json(src)
        models = _parse_litellm(raw)
        if not models:
            raise ValueError(f"no usable model rates parsed from LiteLLM source: {src}")
        return cls(models=models, version=f"litellm@{datetime.date.today().isoformat()}")

    @classmethod
    def default(cls, cache_path: Optional[Union[str, os.PathLike]] = None) -> "Pricer":
        """Best-effort current pricing: cached LiteLLM -> live LiteLLM -> yaml.

        Never raises on pricing-source problems; falls back to the bundled table.
        """
        if cache_path and os.path.exists(cache_path):
            try:
                return cls.from_litellm(cache_path)
            except Exception:
                pass
        try:
            pricer = cls.from_litellm(LITELLM_PRICING_URL)
            if cache_path:  # cache the fetched table for next time
                try:
                    fetch_litellm_pricing(cache_path)
                except Exception:
                    pass
            return pricer
        except Exception:
            return cls()  # offline fallback: bundled yaml

    # -- rate resolution ----------------------------------------------------
    def rate(self, model: str) -> Optional[ModelRate]:
        if model in self._models:
            return self._models[model]
        for prefix, target in self._aliases.items():
            if model.startswith(prefix) and target in self._models:
                return self._models[target]
        # longest matching model-name prefix (e.g. "gpt-4o-mini-2024-07-18")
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


# ---------------------------------------------------------------------------
# LiteLLM helpers
# ---------------------------------------------------------------------------
def _load_litellm_json(source: str) -> dict:
    if source.startswith("http://") or source.startswith("https://"):
        with urllib.request.urlopen(source, timeout=30) as r:
            return json.load(r)
    with open(source, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _parse_litellm(raw: dict) -> Dict[str, ModelRate]:
    """Convert LiteLLM per-token costs into our per-1M ModelRate table."""
    per = 1_000_000
    models: Dict[str, ModelRate] = {}
    for name, d in raw.items():
        if name == "sample_spec" or not isinstance(d, dict):
            continue
        ipt = d.get("input_cost_per_token")
        opt = d.get("output_cost_per_token")
        if ipt is None or opt is None:
            continue
        cache_read = d.get("cache_read_input_token_cost")
        cache_write = d.get("cache_creation_input_token_cost")
        models[name] = ModelRate(
            input=float(ipt) * per,
            output=float(opt) * per,
            cache_read=(float(cache_read) * per) if cache_read is not None else None,
            cache_write=(float(cache_write) * per) if cache_write is not None else None,
        )
    return models


def fetch_litellm_pricing(dest_path: Union[str, os.PathLike]) -> str:
    """Download the LiteLLM pricing JSON to ``dest_path`` and return the path."""
    raw = _load_litellm_json(LITELLM_PRICING_URL)
    with open(dest_path, "w", encoding="utf-8") as fh:
        json.dump(raw, fh)
    return str(dest_path)


def _opt_float(v) -> Optional[float]:
    return None if v is None else float(v)
