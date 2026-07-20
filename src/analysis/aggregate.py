"""Aggregation — roll SessionMetrics into higher-level views for the judge.

Two views:
  * overall spend + where it goes (bucket totals across all sessions)
  * per system-prompt version over time (the basis for regression detection)

Pure functions over already-computed metric rows — no fetching, no LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .metrics import SessionMetric


@dataclass
class OverallSummary:
    """Where the whole bill goes, across every session in the store."""

    num_sessions: int
    total_cost: float
    bucket_cost: Dict[str, float]          # $ per bucket
    bucket_pct: Dict[str, float]           # % of total per bucket
    avg_cost_per_turn: float
    avg_cache_hit_rate: float


@dataclass
class PromptVersion:
    """Stats for one system-prompt fingerprint over the sessions that used it."""

    system_prompt_hash: str
    system_prompt_text: str
    num_sessions: int
    total_cost: float
    avg_cost_per_turn: float
    avg_cache_hit_rate: float
    first_seen: str = ""
    last_seen: str = ""
    _cpt_samples: List[float] = field(default_factory=list, repr=False)


@dataclass
class ModelSummary:
    """Cost profile for one model, across the sessions that used it."""

    model: str
    num_sessions: int
    total_turns: int
    total_cost: float
    avg_cost_per_turn: float
    avg_cache_hit_rate: float
    avg_output_tokens_per_turn: float


def summarize_by_model(metrics: List[SessionMetric]) -> List[ModelSummary]:
    """Group sessions by model; return summaries sorted by cost/turn (desc)."""
    groups: Dict[str, List[SessionMetric]] = {}
    for m in metrics:
        groups.setdefault(m.model, []).append(m)

    out: List[ModelSummary] = []
    for model, rows in groups.items():
        n = len(rows)
        total_turns = sum(r.num_turns for r in rows)
        out.append(ModelSummary(
            model=model,
            num_sessions=n,
            total_turns=total_turns,
            total_cost=round(sum(r.total_cost for r in rows), 6),
            avg_cost_per_turn=round(sum(r.cost_per_turn for r in rows) / n, 8),
            avg_cache_hit_rate=round(sum(r.cache_hit_rate for r in rows) / n, 4),
            avg_output_tokens_per_turn=round(
                sum((r.output_tokens / r.num_turns) if r.num_turns else 0
                    for r in rows) / n, 1),
        ))
    out.sort(key=lambda s: s.avg_cost_per_turn, reverse=True)
    return out


def summarize_overall(metrics: List[SessionMetric]) -> OverallSummary:
    """Total spend and bucket split across all sessions."""
    if not metrics:
        return OverallSummary(0, 0.0, {}, {}, 0.0, 0.0)

    bucket_cost: Dict[str, float] = {}
    total_cost = 0.0
    cpt_sum = 0.0
    cache_sum = 0.0
    for m in metrics:
        total_cost += m.total_cost
        cpt_sum += m.cost_per_turn
        cache_sum += m.cache_hit_rate
        for bucket, cost in m.bucket_cost.items():
            bucket_cost[bucket] = bucket_cost.get(bucket, 0.0) + cost

    bucket_pct = {
        b: round(100.0 * c / total_cost, 2) if total_cost else 0.0
        for b, c in bucket_cost.items()
    }
    n = len(metrics)
    return OverallSummary(
        num_sessions=n,
        total_cost=round(total_cost, 6),
        bucket_cost={b: round(c, 6) for b, c in bucket_cost.items()},
        bucket_pct=bucket_pct,
        avg_cost_per_turn=round(cpt_sum / n, 8),
        avg_cache_hit_rate=round(cache_sum / n, 4),
    )


def group_by_prompt_version(metrics: List[SessionMetric]) -> List[PromptVersion]:
    """Group sessions by system-prompt hash; return versions sorted by time."""
    versions: Dict[str, PromptVersion] = {}
    for m in metrics:
        v = versions.get(m.system_prompt_hash)
        if v is None:
            v = PromptVersion(
                system_prompt_hash=m.system_prompt_hash,
                system_prompt_text=m.system_prompt_text,
                num_sessions=0,
                total_cost=0.0,
                avg_cost_per_turn=0.0,
                avg_cache_hit_rate=0.0,
                first_seen=m.last_seen or m.computed_at or "",
                last_seen=m.last_seen or m.computed_at or "",
            )
            versions[m.system_prompt_hash] = v
        v.num_sessions += 1
        v.total_cost += m.total_cost
        v._cpt_samples.append(m.cost_per_turn)
        v.avg_cache_hit_rate += m.cache_hit_rate
        stamp = m.last_seen or m.computed_at or ""
        if stamp:
            v.first_seen = min(v.first_seen or stamp, stamp)
            v.last_seen = max(v.last_seen or stamp, stamp)

    out: List[PromptVersion] = []
    for v in versions.values():
        n = v.num_sessions or 1
        v.total_cost = round(v.total_cost, 6)
        v.avg_cost_per_turn = round(sum(v._cpt_samples) / n, 8)
        v.avg_cache_hit_rate = round(v.avg_cache_hit_rate / n, 4)
        out.append(v)

    out.sort(key=lambda v: v.first_seen)
    return out
