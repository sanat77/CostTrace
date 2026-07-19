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
from typing import Any, Iterable, List, Union

from .capture_schema import (
    CaptureFile,
    CaptureRecord,
    CaptureSchemaError,
    Provider,
    validate_id_formats,
)

DEFAULT_CAPTURE_PATH = Path("costtrace_captures.json")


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
    provider: Union[str, Provider] = Provider.OPENAI_AGENTS,
    path: Union[str, Path] = DEFAULT_CAPTURE_PATH,
) -> CaptureRecord:
    """Append this run's response ids under `conversation_id` in the capture file.

    Idempotent per id: re-capturing the same run will not create duplicates.

    Args:
        result_or_ids: a RunResult/RunResultStreaming, or a list of response ids.
        conversation_id: the server-managed conversation id (session id).
        provider: backend tag used to route fetching later.
        path: capture-file location.

    Returns:
        The (created or updated) CaptureRecord for this conversation.
    """
    if not conversation_id:
        raise ValueError("conversation_id is required")

    # --- validate all inputs up front, before touching the file (fail fast) ---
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
    p = Path(path)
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
    record.validate()
    cf.dump(p)
    return record
