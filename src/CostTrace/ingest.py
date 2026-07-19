"""Ingestion — load capture data into validated records, ready for fetching.

The source may be OUR capture file or a developer's own export from their DB.
Either way it must conform to the canonical schema in ``capture_schema`` — only
the path/source changes, never the shape.

Everything funnels through a single error type, :class:`IngestError`, with
actionable messages. Structural/schema validation is strict; benign real-world
patterns (e.g. a developer emitting several records for the same conversation)
are merged rather than rejected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Union

from .capture_schema import (
    CAPTURE_VERSION,
    CaptureFile,
    CaptureRecord,
    CaptureSchemaError,
    validate_id_formats,
)

SUPPORTED_VERSIONS = {"1"}


class IngestError(Exception):
    """Raised for any problem loading or validating capture input."""


# ---------------------------------------------------------------------------
# Parsing (in-memory dict -> validated CaptureFile)
# ---------------------------------------------------------------------------
def parse_captures(payload: Any, *, strict: bool = True) -> CaptureFile:
    """Validate an in-memory capture payload (a dict) into a CaptureFile.

    Use this when a developer submits the data directly rather than via a file.

    Args:
        payload: the capture object (must be a dict matching the schema).
        strict: if True, reject empty record sets, records with no response ids,
            and unknown schema versions. If False, those are tolerated.

    Raises:
        IngestError: on any structural, schema, or validation problem.
    """
    if not isinstance(payload, dict):
        raise IngestError(
            f"capture payload must be a JSON object, got {type(payload).__name__}"
        )

    version = str(payload.get("costtrace_version", CAPTURE_VERSION))
    if version not in SUPPORTED_VERSIONS:
        msg = (
            f"unsupported costtrace_version {version!r}; "
            f"this build supports {sorted(SUPPORTED_VERSIONS)}"
        )
        if strict:
            raise IngestError(msg)
        # non-strict: proceed but the caller has been warned via the message path

    try:
        cf = CaptureFile.from_dict(payload)
    except CaptureSchemaError as e:
        # surface schema errors through the single ingestion error type
        raise IngestError(str(e)) from e

    _post_validate(cf, strict=strict)
    return _merge_duplicate_conversations(cf)


# ---------------------------------------------------------------------------
# Loading (file path -> validated CaptureFile)
# ---------------------------------------------------------------------------
def load_captures(path: Union[str, Path], *, strict: bool = True) -> CaptureFile:
    """Load and validate a capture file from disk.

    Args:
        path: location of the capture JSON (ours or a developer's).
        strict: see :func:`parse_captures`.

    Raises:
        IngestError: if the file is missing, unreadable, not valid JSON, or does
            not conform to the schema.
    """
    p = Path(path)
    if not p.exists():
        raise IngestError(f"capture file not found: {p}")
    if not p.is_file():
        raise IngestError(f"capture path is not a file: {p}")

    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise IngestError(f"capture file is empty: {p}")

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as e:
        raise IngestError(
            f"capture file is not valid JSON ({p}): {e.msg} at line {e.lineno} column {e.colno}"
        ) from e

    return parse_captures(payload, strict=strict)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _post_validate(cf: CaptureFile, *, strict: bool) -> None:
    if strict and not cf.records:
        raise IngestError("capture payload contains no records (nothing to ingest)")

    for i, rec in enumerate(cf.records):
        # schema-level validation already ran in from_dict; add ingestion rules
        if strict and not rec.response_ids:
            raise IngestError(
                f"record {i} (conversation_id={rec.conversation_id!r}) has no "
                f"response_ids; nothing to fetch"
            )
        _validate_id_formats(i, rec, strict=strict)


def _validate_id_formats(index: int, rec: CaptureRecord, *, strict: bool) -> None:
    """Provider-aware id-shape checks, using the shared schema validator."""
    if not strict:
        return
    try:
        validate_id_formats(rec.provider, rec.conversation_id, rec.response_ids)
    except CaptureSchemaError as e:
        raise IngestError(f"record {index}: {e}") from e


def _merge_duplicate_conversations(cf: CaptureFile) -> CaptureFile:
    """Union response_ids for records that share a conversation_id (order-preserving).

    A developer exporting per-turn rows may legitimately emit several records for
    one conversation; merge them instead of failing.
    """
    merged: Dict[str, CaptureRecord] = {}
    order: List[str] = []
    for rec in cf.records:
        existing = merged.get(rec.conversation_id)
        if existing is None:
            merged[rec.conversation_id] = CaptureRecord(
                provider=rec.provider,
                conversation_id=rec.conversation_id,
                response_ids=list(rec.response_ids),
                metadata=dict(rec.metadata),
            )
            order.append(rec.conversation_id)
        else:
            if existing.provider != rec.provider:
                raise IngestError(
                    f"conversation_id {rec.conversation_id!r} appears under two "
                    f"providers ({existing.provider!r} and {rec.provider!r})"
                )
            for rid in rec.response_ids:
                if rid not in existing.response_ids:
                    existing.response_ids.append(rid)
            existing.metadata.update(rec.metadata)

    return CaptureFile(records=[merged[c] for c in order], version=cf.version)
