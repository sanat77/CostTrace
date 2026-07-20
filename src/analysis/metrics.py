"""Per-session metrics — turn a validated ConversationTrace into one tidy row.

This is the foundation of the brains. For each conversation we compute:
  * total cost (via Pricer)
  * a cost split across buckets (system / history / retrieved / user / output)
  * cache-hit rate and cost-per-turn
  * the system-prompt fingerprint (hash) + text, for regression detection

The bucket split is an *approximation*: providers bill a single input_tokens
number per call, so we estimate each message's share with a tokenizer and scale
those shares so they sum exactly to the real input cost. Output tokens are
billed directly, so the output bucket is exact.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from ..pricing import Pricer
from ..trace import CallTrace, ConversationTrace, MessageKind

# Buckets we attribute input cost to. OUTPUT is billed directly and tracked apart.
_INPUT_KINDS = (
    MessageKind.SYSTEM,
    MessageKind.HISTORY,
    MessageKind.RETRIEVED,
    MessageKind.USER,
)


# --- tokenizer (lazy, with a safe fallback) --------------------------------
_ENCODER = None


def _count_tokens(text: str) -> int:
    """Approximate token count for a string. Uses tiktoken if available."""
    if not text:
        return 0
    global _ENCODER
    if _ENCODER is None:
        try:
            import tiktoken

            _ENCODER = tiktoken.get_encoding("o200k_base")
        except Exception:
            _ENCODER = False  # sentinel: fall back to char heuristic
    if _ENCODER:
        return len(_ENCODER.encode(text))
    return max(1, len(text) // 4)  # ~4 chars/token fallback


def system_prompt_hash(text: str) -> str:
    """Stable short fingerprint of a system prompt (whitespace-normalized)."""
    normalized = " ".join((text or "").split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


@dataclass
class SessionMetric:
    """One row of durable history for a single conversation."""

    conversation_id: str
    provider: str
    model: str
    num_turns: int
    num_calls: int
    response_id_count: int          # lets the store detect a grown conversation
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    total_cost: float
    cost_per_turn: float
    cache_hit_rate: float           # cached_tokens / input_tokens (0..1)
    bucket_cost: Dict[str, float]   # $ per bucket: system/history/retrieved/user/output
    system_prompt_hash: str
    system_prompt_text: str
    first_seen: Optional[str] = None    # ISO timestamp of earliest call
    last_seen: Optional[str] = None     # ISO timestamp of latest call
    computed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SessionMetric":
        known = {f: d.get(f) for f in cls.__dataclass_fields__}  # tolerate extra keys
        return cls(**known)


def _split_call_input_cost(call: CallTrace, pricer: Pricer) -> Dict[str, float]:
    """Split one call's input cost across buckets by estimated token share.

    Shares are estimated per message then scaled so the bucket costs sum to the
    call's real (provider-billed) input cost.
    """
    real_input = call.usage.input_tokens or 0
    cached = call.usage.cache_read_tokens or 0
    total_input_cost = pricer.input_cost(call.model, real_input, cached)

    weights: Dict[str, float] = {k.value: 0.0 for k in _INPUT_KINDS}
    for m in call.messages:
        if m.kind in _INPUT_KINDS:
            weights[m.kind.value] += _count_tokens(m.content)
    total_weight = sum(weights.values())

    if total_weight <= 0:
        return {k.value: 0.0 for k in _INPUT_KINDS}
    return {
        bucket: total_input_cost * (w / total_weight)
        for bucket, w in weights.items()
    }


def compute_session_metric(trace: ConversationTrace, pricer: Pricer) -> SessionMetric:
    """Compute a SessionMetric from a validated ConversationTrace."""
    bucket_cost: Dict[str, float] = {k.value: 0.0 for k in _INPUT_KINDS}
    bucket_cost[MessageKind.OUTPUT.value] = 0.0

    input_tokens = cached_tokens = output_tokens = 0
    total_cost = 0.0
    latest_system_text = ""
    timestamps: List[datetime] = []

    for call in trace.calls:
        input_tokens += call.usage.input_tokens or 0
        cached_tokens += call.usage.cache_read_tokens or 0
        output_tokens += call.usage.output_tokens or 0

        for bucket, cost in _split_call_input_cost(call, pricer).items():
            bucket_cost[bucket] += cost
        bucket_cost[MessageKind.OUTPUT.value] += pricer.output_cost(
            call.model, call.usage.output_tokens or 0
        )
        total_cost += pricer.cost(call.model, call.usage)

        for m in call.messages:
            if m.kind is MessageKind.SYSTEM and m.content:
                latest_system_text = m.content  # last call's system prompt wins
        if call.created_at is not None:
            timestamps.append(call.created_at)

    num_calls = len(trace.calls)
    num_turns = num_calls or 1   # one user query per call in this provider
    model = trace.calls[-1].model if trace.calls else "unknown"

    return SessionMetric(
        conversation_id=trace.conversation_id,
        provider=trace.provider,
        model=model,
        num_turns=num_turns,
        num_calls=num_calls,
        response_id_count=num_calls,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        total_cost=round(total_cost, 8),
        cost_per_turn=round(total_cost / num_turns, 8) if num_turns else 0.0,
        cache_hit_rate=round(cached_tokens / input_tokens, 4) if input_tokens else 0.0,
        bucket_cost={k: round(v, 8) for k, v in bucket_cost.items()},
        system_prompt_hash=system_prompt_hash(latest_system_text),
        system_prompt_text=latest_system_text,
        first_seen=min(timestamps).isoformat() if timestamps else None,
        last_seen=max(timestamps).isoformat() if timestamps else None,
    )
