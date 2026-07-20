"""Capture schema — the canonical interchange format for CostTrace ingestion.

This is the contract. It is what our own one-liner writes, AND what a developer
hands us if they store captures in their own database. The *source* may change
(our JSON file vs. their export) but this schema does not.

We store only the durable *identity* of each billed call — not usage/content.
Usage and content are re-fetched from the provider on demand (reads are not
billed), so the capture stays tiny.

File shape
----------
{
  "costtrace_version": "1",
  "records": [
    {
      "provider": "openai_agents",     # routing tag: which backend to fetch from
      "conversation_id": "conv_...",   # session grouping key
      "response_ids": ["resp_...", ...],  # per-call handles, chronological
      "metadata": {}                    # optional, free-form (app/env/etc.)
    }
  ]
}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

CAPTURE_VERSION = "1"

# Ids (conv/resp) can only be re-fetched from the provider within its retention
# window; older ones 404. We therefore keep captures for this long, then prune —
# nothing is lost that could still be fetched. (Relaxable later as a paid tier.)
RETENTION_DAYS = 15


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string (timezone-aware)."""
    return datetime.now(timezone.utc).isoformat()


def _parse_ts(value: str) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp into an aware datetime, or None if unusable."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:  # treat naive as UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class Provider(str, Enum):
    """Which backend a record's ids should be fetched from.

    Extensible: add ANTHROPIC / etc. later. The tag is what routes ingestion to
    the correct fetcher ("search the right place").
    """

    OPENAI_AGENTS = "openai_agents"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def values(cls) -> List[str]:
        return [p.value for p in cls]

    @classmethod
    def coerce(cls, value: Any) -> str:
        """Validate/normalize a provider into a known tag, or raise.

        Accepts a Provider enum member or its string value. Rejects anything
        else (unknown strings, non-strings) with an actionable error.
        """
        if isinstance(value, cls):
            return value.value
        if isinstance(value, str):
            try:
                return cls(value).value
            except ValueError:
                pass
        raise CaptureSchemaError(
            f"unknown provider {value!r}; supported providers: {cls.values()}"
        )


class CaptureSchemaError(ValueError):
    """Raised when a capture payload does not conform to the schema."""


# Provider-specific id-format rules — the single source of truth, shared by the
# capture (write) path and the ingest (read) path so validation can't drift.
_PROVIDER_ID_PREFIXES: Dict[str, Dict[str, str]] = {
    Provider.OPENAI_AGENTS.value: {"conversation": "conv_", "response": "resp_"},
}


def validate_id_formats(
    provider: str, conversation_id: str, response_ids: List[str]
) -> None:
    """Raise CaptureSchemaError if ids don't match the provider's known shapes.

    A no-op for providers without registered prefixes.
    """
    prefixes = _PROVIDER_ID_PREFIXES.get(provider)
    if not prefixes:
        return
    conv_prefix = prefixes["conversation"]
    resp_prefix = prefixes["response"]
    if not str(conversation_id).startswith(conv_prefix):
        raise CaptureSchemaError(
            f"{provider} conversation_id must start with {conv_prefix!r}, "
            f"got {conversation_id!r}"
        )
    bad = [r for r in response_ids if not str(r).startswith(resp_prefix)]
    if bad:
        raise CaptureSchemaError(
            f"{provider} response_ids must start with {resp_prefix!r}; "
            f"offending: {bad[:3]}"
        )


@dataclass
class CaptureRecord:
    """One conversation's durable identity: provider + ids."""

    provider: str
    conversation_id: str
    response_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    captured_at: str = ""   # ISO-8601 UTC; used for retention/pruning

    # -- validation --------------------------------------------------------
    def validate(self) -> None:
        if not self.provider:
            raise CaptureSchemaError("record.provider is required")
        if self.provider not in {p.value for p in Provider}:
            raise CaptureSchemaError(
                f"unknown provider {self.provider!r}; "
                f"supported: {[p.value for p in Provider]}"
            )
        if not self.conversation_id:
            raise CaptureSchemaError("record.conversation_id is required")
        if not isinstance(self.response_ids, list):
            raise CaptureSchemaError("record.response_ids must be a list")

    # -- (de)serialization -------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "provider": self.provider,
            "conversation_id": self.conversation_id,
            "response_ids": list(self.response_ids),
            "metadata": dict(self.metadata),
        }
        if self.captured_at:
            d["captured_at"] = self.captured_at
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CaptureRecord":
        if not isinstance(d, dict):
            raise CaptureSchemaError(f"record must be an object, got {type(d).__name__}")
        rec = cls(
            provider=d.get("provider", ""),
            conversation_id=d.get("conversation_id", ""),
            response_ids=list(d.get("response_ids", []) or []),
            metadata=dict(d.get("metadata", {}) or {}),
            captured_at=str(d.get("captured_at", "") or ""),
        )
        rec.validate()
        return rec


@dataclass
class CaptureFile:
    """The top-level container: a versioned list of records."""

    records: List[CaptureRecord] = field(default_factory=list)
    version: str = CAPTURE_VERSION

    # -- (de)serialization -------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "costtrace_version": self.version,
            "records": [r.to_dict() for r in self.records],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CaptureFile":
        if not isinstance(d, dict):
            raise CaptureSchemaError("capture payload must be a JSON object")
        version = str(d.get("costtrace_version", CAPTURE_VERSION))
        raw_records = d.get("records")
        if raw_records is None or not isinstance(raw_records, list):
            raise CaptureSchemaError("capture payload must contain a 'records' list")
        records = [CaptureRecord.from_dict(r) for r in raw_records]
        return cls(records=records, version=version)

    # -- file helpers ------------------------------------------------------
    @classmethod
    def load(cls, path: Union[str, Path]) -> "CaptureFile":
        p = Path(path)
        if not p.exists():
            raise CaptureSchemaError(f"capture file not found: {p}")
        return cls.from_dict(json.loads(p.read_text() or "{}"))

    def dump(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    # -- convenience -------------------------------------------------------
    def by_conversation(self) -> Dict[str, CaptureRecord]:
        return {r.conversation_id: r for r in self.records}

    def prune(
        self,
        retention_days: int = RETENTION_DAYS,
        now: Optional[datetime] = None,
    ) -> int:
        """Drop records older than the retention window; return count removed.

        Records with no (or unparseable) captured_at are kept — we never delete
        data we can't confidently date.
        """
        now = now or datetime.now(timezone.utc)
        cutoff = now - timedelta(days=retention_days)
        kept: List[CaptureRecord] = []
        removed = 0
        for r in self.records:
            ts = _parse_ts(r.captured_at)
            if ts is not None and ts < cutoff:
                removed += 1
                continue
            kept.append(r)
        self.records = kept
        return removed
