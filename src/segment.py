"""segment.py — the backbone primitive.

Breaks a single trace's cost into per-:class:`MessageKind` segments (tokens and
dollars). Every detector reuses this.

Rules:
  * If the provider reported ``input_tokens``, per-message token counts are
    scaled so their sum matches the provider exactly (dollars must match
    provider usage). Otherwise the tokenizer's own counts are used.
  * Input dollars are allocated across the input kinds in proportion to their
    token share. Output dollars are attributed to the OUTPUT kind.
  * If the envelope carries a provider-reported total ``cost``, the segment
    dollars are reconciled to sum to it exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .pricing import Pricer
from .schema import MessageKind, NormalizedTrace
from .tokenizer import Tokenizer

# Order kinds are displayed in when tokens are equal.
_KIND_ORDER = [
    MessageKind.SYSTEM,
    MessageKind.RETRIEVED,
    MessageKind.HISTORY,
    MessageKind.USER,
    MessageKind.OUTPUT,
]


@dataclass
class Segment:
    kind: MessageKind
    tokens: int
    dollars: float
    pct: float  # share of this trace's total dollars (0..1)


def segment_trace(
    trace: NormalizedTrace, pricer: Pricer, tokenizer: Tokenizer
) -> List[Segment]:
    # 1. raw token counts per input kind
    raw: Dict[MessageKind, int] = {}
    for m in trace.input_messages:
        raw[m.kind] = raw.get(m.kind, 0) + tokenizer.count(m.content)
    raw_input_total = sum(raw.values())

    # 2. reconcile input tokens with the provider figure, if present
    provider_input = trace.usage.input_tokens
    if provider_input and raw_input_total > 0:
        scale = provider_input / raw_input_total
        tokens = {k: round(v * scale) for k, v in raw.items()}
        input_total = provider_input
        _fix_rounding(tokens, input_total)
    else:
        tokens = dict(raw)
        input_total = raw_input_total

    # 3. input dollars, allocated by token share
    input_cost = pricer.input_cost(
        trace.model, input_total, trace.usage.cache_read_tokens or 0
    )
    segments: List[Segment] = []
    for kind, tk in tokens.items():
        share = (tk / input_total) if input_total else 0.0
        segments.append(Segment(kind=kind, tokens=tk, dollars=input_cost * share, pct=0.0))

    # 4. output segment
    out_msg = trace.output_message
    out_tokens = trace.usage.output_tokens
    if out_tokens is None and out_msg is not None:
        out_tokens = tokenizer.count(out_msg.content)
    out_tokens = out_tokens or 0
    if out_tokens:
        segments.append(
            Segment(
                kind=MessageKind.OUTPUT,
                tokens=out_tokens,
                dollars=pricer.output_cost(trace.model, out_tokens),
                pct=0.0,
            )
        )

    # 5. reconcile to provider-reported total cost, if present
    computed_total = sum(s.dollars for s in segments)
    if trace.cost is not None and computed_total > 0:
        factor = trace.cost / computed_total
        for s in segments:
            s.dollars *= factor
        computed_total = trace.cost

    # 6. percentages
    for s in segments:
        s.pct = (s.dollars / computed_total) if computed_total else 0.0

    segments.sort(key=lambda s: (-s.dollars, _KIND_ORDER.index(s.kind)))
    return segments


def _fix_rounding(tokens: Dict[MessageKind, int], target: int) -> None:
    """Nudge the largest bucket so rounded per-kind tokens sum to ``target``."""
    diff = target - sum(tokens.values())
    if diff and tokens:
        biggest = max(tokens, key=lambda k: tokens[k])
        tokens[biggest] += diff
