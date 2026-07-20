"""The dev-side one-liner that writes the capture schema.

After enabling `store=True` on their OpenAI calls, a developer adds one line
after each run to persist the durable identity of that turn's billed calls:

    from src.capture import capture

    result = await Runner.run(agent, user_input, session=session)
    capture(result, conversation_id)          # <- the one line

`result` may be any RunResult / RunResultStreaming (we read `.raw_responses`),
or a plain list of response-id strings. Ids are appended under the conversation
id in the capture file, de-duplicated, using the canonical CaptureFile schema.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, List, Optional, Union

from .capture_schema import (
    CaptureFile,
    CaptureRecord,
    CaptureSchemaError,
    Provider,
    RETENTION_DAYS,
    utc_now_iso,
    validate_id_formats,
)
from .paths import default_capture_path


def _extract_response_ids(result_or_ids: Any) -> List[str]:
    """Accept a RunResult (has .raw_responses) or a plain list of ids."""
    if isinstance(result_or_ids, (list, tuple)):
        return [str(r) for r in result_or_ids if r]
    raw = getattr(result_or_ids, "raw_responses", None)
    if raw is not None:
        return [mr.response_id for mr in raw if getattr(mr, "response_id", None)]
    raise TypeError(
        "capture() expects a RunResult (with .raw_responses) or a list of "
        "response id strings"
    )


def _merge_ids(record: CaptureRecord, new_ids: Iterable[str]) -> None:
    for rid in new_ids:
        if rid and rid not in record.response_ids:
            record.response_ids.append(rid)


def capture(
    result_or_ids: Any,
    conversation_id: str,
    provider: Union[str, Provider, None] = None,
    path: Optional[Union[str, Path]] = None,
    retention_days: int = RETENTION_DAYS,
) -> CaptureRecord:
    """Append this run's response ids under `conversation_id` in the capture file.

    Idempotent per id: re-capturing the same run will not create duplicates.
    On each write, records older than `retention_days` are pruned (their ids can
    no longer be re-fetched from the provider anyway).

    Args:
        result_or_ids: a RunResult/RunResultStreaming, or a list of response ids.
        conversation_id: the server-managed conversation id (session id).
        provider: REQUIRED backend tag identifying where these ids come from, so
            they can be re-fetched later. Must be one of the supported providers
            (see ``Provider``). Currently: ``"openai_agents"``.
        path: capture-file location (defaults to <project>/.costtrace/captures.json).
        retention_days: drop records older than this many days on write.

    Returns:
        The (created or updated) CaptureRecord for this conversation.
    """
    if not conversation_id:
        raise ValueError("conversation_id is required")

    # --- validate all inputs up front, before touching the file (fail fast) ---
    if provider is None:
        raise CaptureSchemaError(
            "provider is required — pass one of the supported providers: "
            f"{Provider.values()} (e.g. capture(result, conversation_id, "
            f"provider='{Provider.OPENAI_AGENTS.value}'))"
        )
    provider_value = Provider.coerce(provider)          # rejects unknown providers
    if not isinstance(conversation_id, str):
        raise ValueError("conversation_id must be a string")
    ids = _extract_response_ids(result_or_ids)
    if not ids:
        raise ValueError("no response ids to capture")
    if not all(isinstance(r, str) and r for r in ids):
        raise ValueError("response ids must be non-empty strings")
    validate_id_formats(provider_value, conversation_id, ids)  # provider-specific shapes

    # --- persist ---
    p = Path(path) if path is not None else default_capture_path()
    cf = CaptureFile.load(p) if p.exists() else CaptureFile()

    index = cf.by_conversation()
    record = index.get(conversation_id)
    if record is None:
        record = CaptureRecord(provider=provider_value, conversation_id=conversation_id)
        cf.records.append(record)
    elif record.provider != provider_value:
        # a conversation must not switch providers between captures
        raise CaptureSchemaError(
            f"conversation_id {conversation_id!r} is already recorded under provider "
            f"{record.provider!r}; refusing to re-tag it as {provider_value!r}"
        )

    _merge_ids(record, ids)
    record.captured_at = utc_now_iso()          # stamp latest activity
    record.validate()
    cf.prune(retention_days)                     # self-clean: drop expired records
    p.parent.mkdir(parents=True, exist_ok=True)
    cf.dump(p)
    return record
