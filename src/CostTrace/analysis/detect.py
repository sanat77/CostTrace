"""Detection — deterministic signals about *what changed*, across any dimension.

We do NOT assume a single cause. Cost-per-turn can rise from a model switch,
history bloat, longer outputs, a broken cache, bigger retrieved context, more
turns, or a system-prompt change. So we compare a recent window against a prior
window and surface every dimension that moved, each as grounded evidence.

The LLM judge then reasons over these signals to name the likely cause(s). The
system-prompt change is just one of the signals here, not the whole story.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..capture_schema import _parse_ts
from .aggregate import OverallSummary
from .metrics import SessionMetric

# Thresholds (deliberately simple; tune later).
_COST_JUMP_PCT = 20.0          # cost-per-turn rise worth flagging
_CACHE_DROP_ABS = 0.20         # absolute cache-hit-rate drop
_BUCKET_SHIFT_PCT = 10.0       # percentage-point shift in a bucket's share
_OUTPUT_GROWTH_PCT = 25.0      # rise in output tokens per turn
_DOMINANT_BUCKET_PCT = 50.0    # a bucket over this share is worth calling out


@dataclass
class Finding:
    """One flagged signal, with evidence for the judge to reason over."""

    kind: str          # e.g. "cost_increase", "model_shift", "bucket_shift",
                       #      "cache_drop", "output_growth", "prompt_change"
    severity: str      # "high" | "medium" | "low"
    summary: str       # human-readable, number-grounded
    evidence: dict = field(default_factory=dict)


@dataclass
class PeriodStats:
    """Aggregate stats for one time window."""

    num_sessions: int
    avg_cost_per_turn: float
    avg_cache_hit_rate: float
    avg_output_tokens_per_turn: float
    bucket_pct: Dict[str, float]
    model_mix: Dict[str, float]           # model -> fraction of sessions
    dominant_prompt_hash: str
    dominant_prompt_text: str


def _period_stats(metrics: List[SessionMetric]) -> PeriodStats:
    n = len(metrics)
    if n == 0:
        return PeriodStats(0, 0.0, 0.0, 0.0, {}, {}, "", "")

    cpt = sum(m.cost_per_turn for m in metrics) / n
    cache = sum(m.cache_hit_rate for m in metrics) / n
    out_per_turn = sum(
        (m.output_tokens / m.num_turns) if m.num_turns else 0 for m in metrics
    ) / n

    bucket_cost: Dict[str, float] = {}
    total = 0.0
    for m in metrics:
        total += m.total_cost
        for b, c in m.bucket_cost.items():
            bucket_cost[b] = bucket_cost.get(b, 0.0) + c
    bucket_pct = {
        b: round(100.0 * c / total, 2) if total else 0.0 for b, c in bucket_cost.items()
    }

    model_counts: Dict[str, int] = {}
    hash_counts: Dict[str, int] = {}
    hash_text: Dict[str, str] = {}
    for m in metrics:
        model_counts[m.model] = model_counts.get(m.model, 0) + 1
        hash_counts[m.system_prompt_hash] = hash_counts.get(m.system_prompt_hash, 0) + 1
        hash_text[m.system_prompt_hash] = m.system_prompt_text
    model_mix = {mdl: round(c / n, 3) for mdl, c in model_counts.items()}
    dom_hash = max(hash_counts, key=hash_counts.get) if hash_counts else ""

    return PeriodStats(
        num_sessions=n,
        avg_cost_per_turn=round(cpt, 8),
        avg_cache_hit_rate=round(cache, 4),
        avg_output_tokens_per_turn=round(out_per_turn, 1),
        bucket_pct=bucket_pct,
        model_mix=model_mix,
        dominant_prompt_hash=dom_hash,
        dominant_prompt_text=hash_text.get(dom_hash, ""),
    )


def split_periods(
    metrics: List[SessionMetric],
) -> Optional[tuple]:
    """Split metrics into (prior, recent) halves by time. None if too few."""
    dated = [m for m in metrics if _parse_ts(m.last_seen or m.computed_at)]
    if len(dated) < 4:
        return None
    dated.sort(key=lambda m: _parse_ts(m.last_seen or m.computed_at))
    mid = len(dated) // 2
    return dated[:mid], dated[mid:]


def detect_changes(metrics: List[SessionMetric]) -> List[Finding]:
    """Compare recent vs prior window; flag every dimension that moved."""
    split = split_periods(metrics)
    if split is None:
        return []
    prior_m, recent_m = split
    prior = _period_stats(prior_m)
    recent = _period_stats(recent_m)
    findings: List[Finding] = []

    # 1) headline: did cost-per-turn rise?
    cost_jump_pct = None
    if prior.avg_cost_per_turn > 0:
        cost_jump_pct = 100.0 * (
            recent.avg_cost_per_turn - prior.avg_cost_per_turn
        ) / prior.avg_cost_per_turn
        if cost_jump_pct >= _COST_JUMP_PCT:
            findings.append(Finding(
                kind="cost_increase",
                severity="high" if cost_jump_pct >= 40 else "medium",
                summary=(
                    f"Cost per turn rose {cost_jump_pct:.0f}% "
                    f"(${prior.avg_cost_per_turn:.6f} -> ${recent.avg_cost_per_turn:.6f})"
                ),
                evidence={
                    "prior_cost_per_turn": prior.avg_cost_per_turn,
                    "recent_cost_per_turn": recent.avg_cost_per_turn,
                    "pct": round(cost_jump_pct, 1),
                },
            ))

    # 2) candidate drivers (surface regardless; judge decides which explains #1)
    # model mix shift / new model
    new_models = {m: f for m, f in recent.model_mix.items()
                  if f - prior.model_mix.get(m, 0.0) >= 0.2}
    if new_models:
        findings.append(Finding(
            kind="model_shift",
            severity="medium",
            summary=f"Model mix shifted toward {', '.join(new_models)}",
            evidence={"prior_mix": prior.model_mix, "recent_mix": recent.model_mix},
        ))

    # bucket share shifts (history bloat, output growth, retrieval growth, ...)
    for bucket in set(prior.bucket_pct) | set(recent.bucket_pct):
        delta = recent.bucket_pct.get(bucket, 0.0) - prior.bucket_pct.get(bucket, 0.0)
        if delta >= _BUCKET_SHIFT_PCT:
            findings.append(Finding(
                kind="bucket_shift",
                severity="medium",
                summary=(
                    f"'{bucket}' share grew "
                    f"{prior.bucket_pct.get(bucket, 0):.0f}% -> "
                    f"{recent.bucket_pct.get(bucket, 0):.0f}% of spend"
                ),
                evidence={"bucket": bucket,
                          "prior_pct": prior.bucket_pct.get(bucket, 0.0),
                          "recent_pct": recent.bucket_pct.get(bucket, 0.0)},
            ))

    # cache degradation
    cache_drop = prior.avg_cache_hit_rate - recent.avg_cache_hit_rate
    if cache_drop >= _CACHE_DROP_ABS:
        findings.append(Finding(
            kind="cache_drop",
            severity="high" if cache_drop >= 0.4 else "medium",
            summary=(
                f"Cache-hit rate fell {prior.avg_cache_hit_rate:.0%} -> "
                f"{recent.avg_cache_hit_rate:.0%}"
            ),
            evidence={"prior": prior.avg_cache_hit_rate, "recent": recent.avg_cache_hit_rate},
        ))

    # output length growth
    if prior.avg_output_tokens_per_turn > 0:
        out_pct = 100.0 * (
            recent.avg_output_tokens_per_turn - prior.avg_output_tokens_per_turn
        ) / prior.avg_output_tokens_per_turn
        if out_pct >= _OUTPUT_GROWTH_PCT:
            findings.append(Finding(
                kind="output_growth",
                severity="medium",
                summary=(
                    f"Output length per turn grew {out_pct:.0f}% "
                    f"({prior.avg_output_tokens_per_turn:.0f} -> "
                    f"{recent.avg_output_tokens_per_turn:.0f} tokens)"
                ),
                evidence={"prior": prior.avg_output_tokens_per_turn,
                          "recent": recent.avg_output_tokens_per_turn,
                          "pct": round(out_pct, 1)},
            ))

    # system-prompt change (one signal among the above)
    if (prior.dominant_prompt_hash and recent.dominant_prompt_hash
            and prior.dominant_prompt_hash != recent.dominant_prompt_hash):
        findings.append(Finding(
            kind="prompt_change",
            severity="medium",
            summary=(
                f"Dominant system prompt changed "
                f"({prior.dominant_prompt_hash} -> {recent.dominant_prompt_hash})"
            ),
            evidence={
                "prior_hash": prior.dominant_prompt_hash,
                "recent_hash": recent.dominant_prompt_hash,
                "prior_prompt": prior.dominant_prompt_text,
                "recent_prompt": recent.dominant_prompt_text,
            },
        ))

    return findings


def detect_dominant_bucket(overall: OverallSummary) -> List[Finding]:
    """Static view: flag when one bucket dominates the whole bill."""
    findings: List[Finding] = []
    for bucket, pct in overall.bucket_pct.items():
        if pct >= _DOMINANT_BUCKET_PCT:
            findings.append(Finding(
                kind="dominant_bucket",
                severity="medium",
                summary=f"'{bucket}' is {pct:.0f}% of total spend "
                        f"(${overall.bucket_cost.get(bucket, 0):.6f})",
                evidence={"bucket": bucket, "pct": pct,
                          "cost": overall.bucket_cost.get(bucket, 0.0)},
            ))
    return findings


def detect_all(
    overall: OverallSummary, metrics: List[SessionMetric]
) -> List[Finding]:
    """Run every detector; return findings ordered high -> low severity."""
    order = {"high": 0, "medium": 1, "low": 2}
    findings = detect_changes(metrics) + detect_dominant_bucket(overall)
    findings.sort(key=lambda f: order.get(f.severity, 3))
    return findings
