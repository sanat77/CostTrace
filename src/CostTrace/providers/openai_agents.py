"""OpenAI Agents provider: response ids -> ConversationTrace.

For each response id we call:
    GET /v1/responses/{id}              -> model + usage
    GET /v1/responses/{id}/input_items  -> the prompt content

Fetching is resilient: a missing/expired/malformed id is rejected (recorded with
a reason) and we move on. Auth failures are fatal (they would fail every id).

The HTTP layer is injectable (``http_get``) so the logic is unit-testable without
network access.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..capture_schema import CaptureRecord, Provider
from ..schema import Usage
from ..trace import CallTrace, ConversationTrace, Message, MessageKind
from .base import BaseProvider, Rejection

API_BASE = "https://api.openai.com/v1"


class ProviderAuthError(Exception):
    """Raised for 401/403 — a fatal, run-wide credential problem."""


class _HTTPError(Exception):
    """Internal: carries an HTTP status for per-id handling."""

    def __init__(self, status: Optional[int], message: str):
        super().__init__(message)
        self.status = status


def _default_http_get(path: str, api_key: str) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{API_BASE}{path}", headers={"Authorization": f"Bearer {api_key}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise _HTTPError(e.code, f"HTTP {e.code}") from e
    except urllib.error.URLError as e:
        raise _HTTPError(None, f"network error: {e.reason}") from e


class OpenAIAgentsProvider(BaseProvider):
    tag = Provider.OPENAI_AGENTS.value

    def __init__(
        self,
        api_key: Optional[str] = None,
        http_get: Optional[Callable[[str, str], Dict[str, Any]]] = None,
    ):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._http_get = http_get or _default_http_get
        if not self.api_key:
            raise ProviderAuthError(
                "no API key: set OPENAI_API_KEY or pass api_key= to the provider"
            )

    # -- fetch -------------------------------------------------------------
    def fetch_record(
        self, record: CaptureRecord
    ) -> Tuple[Optional[ConversationTrace], List[Rejection]]:
        conv = record.conversation_id
        rejections: List[Rejection] = []
        calls: List[CallTrace] = []

        for rid in record.response_ids:
            if not str(rid).startswith("resp_"):
                rejections.append(Rejection("response", str(rid),
                                            "malformed response id", conv))
                continue
            try:
                resp = self._get(f"/responses/{rid}")
            except ProviderAuthError:
                raise  # fatal, bubble up
            except _HTTPError as e:
                reason = "not found or expired" if e.status == 404 else str(e)
                rejections.append(Rejection("response", rid, reason, conv))
                continue

            # content is best-effort: usage is still valid without it
            try:
                inputs = self._get(f"/responses/{rid}/input_items").get("data", [])
            except (_HTTPError, ProviderAuthError):
                inputs = []

            calls.append(self._build_call(resp, inputs, conv))

        if not calls:
            rejections.append(
                Rejection("conversation", conv, "no valid/retrievable responses")
            )
            return None, rejections

        return ConversationTrace(conversation_id=conv, provider=self.tag, calls=calls), rejections

    # -- http --------------------------------------------------------------
    def _get(self, path: str) -> Dict[str, Any]:
        try:
            return self._http_get(path, self.api_key)
        except _HTTPError as e:
            if e.status in (401, 403):
                raise ProviderAuthError(f"authentication failed ({e.status})") from e
            raise

    # -- build -------------------------------------------------------------
    def _build_call(self, resp: Dict[str, Any], inputs: List[dict], conv: str) -> CallTrace:
        u = resp.get("usage") or {}
        usage = Usage(
            input_tokens=u.get("input_tokens"),
            output_tokens=u.get("output_tokens"),
            cache_read_tokens=(u.get("input_tokens_details") or {}).get("cached_tokens"),
        )
        created = resp.get("created_at")
        created_dt = (
            datetime.fromtimestamp(created, tz=timezone.utc) if created else None
        )
        conv_field = (resp.get("conversation") or {}).get("id") if resp.get("conversation") else conv

        messages: List[Message] = []
        # The system prompt is sent via the Response `instructions` field, not as
        # an input item — but it is re-sent and billed on every call, so surface
        # it as a SYSTEM message for accurate per-bucket attribution.
        instructions = resp.get("instructions")
        if isinstance(instructions, str) and instructions.strip():
            messages.append(
                Message(role="system", kind=MessageKind.SYSTEM,
                        content=instructions, position=0)
            )
        messages.extend(_classify_inputs(inputs))
        for out in resp.get("output", []) or []:
            if out.get("type") == "message":
                messages.append(
                    Message(role="assistant", kind=MessageKind.OUTPUT,
                            content=_text_of(out), position=0)
                )
        # normalize positions across the full ordered message list
        for i, m in enumerate(messages):
            m.position = i

        return CallTrace(
            response_id=resp.get("id", ""),
            model=resp.get("model", ""),
            usage=usage,
            messages=messages,
            conversation_id=conv_field or conv,
            previous_response_id=resp.get("previous_response_id"),
            created_at=created_dt,
        )


# ---------------------------------------------------------------------------
# content classification
# ---------------------------------------------------------------------------
def _text_of(item: dict) -> str:
    """Flatten an item's content into plain text."""
    if item.get("type") == "function_call":
        return item.get("arguments", "") or ""
    if item.get("type") == "function_call_output":
        return str(item.get("output", "") or "")
    parts = item.get("content")
    if isinstance(parts, str):
        return parts
    out: List[str] = []
    for p in parts or []:
        if isinstance(p, dict) and "text" in p:
            out.append(p["text"])
    return " ".join(out)


def _classify_inputs(inputs: List[dict]) -> List[Message]:
    """Turn a response's input items into classified Messages, in order.

    The input-items endpoint returns newest-first; we restore chronological
    order. The final user message is the current query (USER); earlier user /
    assistant messages are HISTORY; tool outputs are RETRIEVED; system/developer
    messages are SYSTEM.
    """
    items = list(reversed(inputs))  # chronological

    last_user_idx = None
    for i, it in enumerate(items):
        if it.get("type") == "message" and it.get("role") == "user":
            last_user_idx = i

    messages: List[Message] = []
    for i, it in enumerate(items):
        itype = it.get("type")
        role = it.get("role", itype)
        if itype == "function_call_output":
            kind = MessageKind.RETRIEVED
        elif itype == "function_call":
            kind = MessageKind.HISTORY
        elif itype == "reasoning":
            kind = MessageKind.HISTORY
        elif itype == "message":
            if role in ("system", "developer"):
                kind = MessageKind.SYSTEM
            elif role == "user":
                kind = MessageKind.USER if i == last_user_idx else MessageKind.HISTORY
            else:  # assistant / tool
                kind = MessageKind.HISTORY
        else:
            kind = MessageKind.HISTORY

        messages.append(
            Message(role=str(role), kind=kind, content=_text_of(it), position=len(messages))
        )
    return messages
