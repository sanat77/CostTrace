"""Durable metrics store — an append/upsert JSONL log of SessionMetrics.

Design (free tier):
  * Append new conversations; upsert ones that grew (response-id count changed).
  * Prune rows older than the retention window on every write.
  * Keyed by conversation_id — one row per conversation.

The store mirrors the same retention window as the captures file, so the free
tier holds a trailing window of history; a paid tier simply widens it.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union

from ..capture_schema import RETENTION_DAYS, _parse_ts
from ..paths import default_metrics_path
from .metrics import SessionMetric


def load_metrics(path: Optional[Union[str, Path]] = None) -> List[SessionMetric]:
    """Read all SessionMetric rows from the JSONL store (empty if none)."""
    p = Path(path) if path is not None else default_metrics_path()
    if not p.exists():
        return []
    rows: List[SessionMetric] = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(SessionMetric.from_dict(json.loads(line)))
        except (json.JSONDecodeError, TypeError):
            continue  # skip a corrupt line rather than fail the whole read
    return rows


def _retention_cutoff(retention_days: int, now: Optional[datetime]) -> datetime:
    now = now or datetime.now(timezone.utc)
    return now - timedelta(days=retention_days)


def _is_expired(metric: SessionMetric, cutoff: datetime) -> bool:
    ts = _parse_ts(metric.last_seen or metric.computed_at)
    return ts is not None and ts < cutoff


def upsert_metrics(
    new_metrics: List[SessionMetric],
    path: Optional[Union[str, Path]] = None,
    retention_days: int = RETENTION_DAYS,
    now: Optional[datetime] = None,
) -> Dict[str, int]:
    """Merge new metrics into the store, prune expired rows, and write back.

    Upsert rule: a conversation is (re)written only if it's new or its
    response_id_count changed (i.e. it gained turns) — so unchanged rows are
    left untouched. Returns counts: {added, updated, pruned, kept}.
    """
    p = Path(path) if path is not None else default_metrics_path()
    existing = {m.conversation_id: m for m in load_metrics(p)}

    added = updated = 0
    for m in new_metrics:
        prior = existing.get(m.conversation_id)
        if prior is None:
            existing[m.conversation_id] = m
            added += 1
        elif prior.response_id_count != m.response_id_count:
            existing[m.conversation_id] = m   # grew -> refresh
            updated += 1
        # else: unchanged, keep prior row as-is

    cutoff = _retention_cutoff(retention_days, now)
    kept_rows = [m for m in existing.values() if not _is_expired(m, cutoff)]
    pruned = len(existing) - len(kept_rows)

    # sort by last activity for stable, readable files
    kept_rows.sort(key=lambda m: (m.last_seen or m.computed_at or ""))

    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for m in kept_rows:
            fh.write(json.dumps(m.to_dict()) + "\n")

    return {"added": added, "updated": updated, "pruned": pruned, "kept": len(kept_rows)}
