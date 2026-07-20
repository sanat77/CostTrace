"""Provider registry — dispatch a capture record to the right backend fetcher.

The ``provider`` tag on each record ("search the right place") selects the
implementation. New backends register here.
"""

from __future__ import annotations

from typing import Dict, Optional, Type

from .base import BaseProvider, FetchReport, Rejection
from .openai_agents import OpenAIAgentsProvider, ProviderAuthError

_REGISTRY: Dict[str, Type[BaseProvider]] = {
    OpenAIAgentsProvider.tag: OpenAIAgentsProvider,
}


def supported_providers() -> list:
    return sorted(_REGISTRY.keys())


def get_provider(tag: str, **kwargs) -> Optional[BaseProvider]:
    """Instantiate the provider for ``tag`` or return None if unknown."""
    cls = _REGISTRY.get(tag)
    if cls is None:
        return None
    return cls(**kwargs)


__all__ = [
    "BaseProvider",
    "FetchReport",
    "Rejection",
    "OpenAIAgentsProvider",
    "ProviderAuthError",
    "get_provider",
    "supported_providers",
]
