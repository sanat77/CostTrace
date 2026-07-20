"""CostTrace analysis — the brains.

Pipeline over validated ConversationTraces:
    metrics   -> per-session rows (cost, bucket split, prompt hash)
    store     -> durable JSONL history (append/upsert/prune)
    aggregate -> overall spend + per-prompt-version views
    detect    -> what changed across every dimension (grounded findings)
    judge     -> LLM explains the likely cause in plain English
"""

from .aggregate import (
    OverallSummary,
    ModelSummary,
    PromptVersion,
    group_by_prompt_version,
    summarize_by_model,
    summarize_overall,
)
from .detect import Finding, detect_all, detect_changes
from .judge import Judgment, build_digest, judge
from .metrics import SessionMetric, compute_session_metric, system_prompt_hash
from .store import load_metrics, upsert_metrics

__all__ = [
    "SessionMetric",
    "compute_session_metric",
    "system_prompt_hash",
    "load_metrics",
    "upsert_metrics",
    "OverallSummary",
    "ModelSummary",
    "PromptVersion",
    "summarize_overall",
    "summarize_by_model",
    "group_by_prompt_version",
    "Finding",
    "detect_all",
    "detect_changes",
    "Judgment",
    "build_digest",
    "judge",
]
