"""Fetch orchestration — capture file -> validated ConversationTraces.

Ties ingestion to the provider layer. Each record is routed by its provider tag
and fetched resiliently: unknown providers and unusable conversations are
rejected and recorded, valid data is collected. The returned FetchReport is the
clean, all-valid input the analyzer (brains) consumes.
"""

from __future__ import annotations

from typing import Dict, Optional

from .capture_schema import CaptureFile
from .providers import (
    BaseProvider,
    FetchReport,
    Rejection,
    get_provider,
)
from .providers.openai_agents import ProviderAuthError


def fetch_captures(
    capture_file: CaptureFile,
    api_key: Optional[str] = None,
) -> FetchReport:
    """Fetch every record in a validated CaptureFile into ConversationTraces.

    Args:
        capture_file: a validated CaptureFile (from ``load_captures``).
        api_key: credential passed to providers that need it (OpenAI). If None,
            providers fall back to their own env lookup.

    Returns:
        FetchReport with the valid ConversationTraces and every rejection.

    Raises:
        ProviderAuthError: if a provider's credentials are invalid (fatal — it
            would fail every id, so we surface it rather than reject silently).
    """
    report = FetchReport()

    # cache provider instances so we only construct/validate creds once
    providers: Dict[str, Optional[BaseProvider]] = {}

    for record in capture_file.records:
        tag = record.provider
        if tag not in providers:
            kwargs = {"api_key": api_key} if api_key is not None else {}
            providers[tag] = get_provider(tag, **kwargs)

        provider = providers[tag]
        if provider is None:
            report.rejections.append(
                Rejection("provider", tag,
                          f"no fetcher registered for provider {tag!r}",
                          record.conversation_id)
            )
            continue

        conv, rejections = provider.fetch_record(record)
        report.rejections.extend(rejections)
        if conv is not None:
            report.conversations.append(conv)

    return report


__all__ = ["fetch_captures", "FetchReport", "Rejection", "ProviderAuthError"]
