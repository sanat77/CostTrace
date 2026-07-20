"""LLM-as-judge — explain, in plain English, what drove the cost.

We never send raw conversations. We send a compact, number-grounded digest:
the overall spend split plus the deterministic findings (what changed across
every dimension). The LLM's job is to reason over those signals and name the
likely cause(s) and a fix — NOT to compute numbers.

The HTTP call is injectable so this is unit-testable without network/keys.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, List, Optional

from .aggregate import ModelSummary, OverallSummary
from .detect import Finding

_API_URL = "https://api.openai.com/v1/chat/completions"
_DEFAULT_MODEL = "gpt-4o-mini"
_PROMPT_TRUNC = 1200   # chars of each system prompt to include

_RUBRIC = (
    "You are a FinOps cost auditor for LLM applications. You are given a "
    "GROUNDED digest of real usage: an overall spend breakdown and a list of "
    "detected changes across dimensions (cost/turn, model mix, cost buckets, "
    "cache-hit rate, output length, system-prompt fingerprint).\n\n"
    "Your job:\n"
    "1. State where the money is going (one line).\n"
    "2. If a per-model comparison is present, explain the cost difference "
    "between the models for the same workload (cite cost/turn and output "
    "length).\n"
    "3. If cost rose over time, name the MOST LIKELY cause by correlating the "
    "signals — do NOT assume it was the system prompt; it may be a model "
    "switch, history growth, longer outputs, a broken cache, or something "
    "else. Cite the specific numbers.\n"
    "4. Give one concrete, actionable recommendation.\n\n"
    "Rules: use ONLY the numbers provided; never invent figures. Be concise "
    "(a few sentences). If nothing significant changed, say so."
)


@dataclass
class Judgment:
    verdict: str          # the model's plain-English explanation
    model: str
    prompt_chars: int     # size of the digest we sent (for transparency)


def _default_chat(payload: dict, api_key: str) -> dict:
    req = urllib.request.Request(
        _API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:200]
        raise RuntimeError(f"judge LLM call failed: HTTP {e.code} {detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"judge LLM call failed: {e.reason}") from e


def build_digest(
    overall: OverallSummary,
    findings: List[Finding],
    by_model: Optional[List[ModelSummary]] = None,
) -> str:
    """Assemble the compact, grounded text sent to the judge."""
    lines: List[str] = []
    lines.append("=== OVERALL SPEND ===")
    lines.append(f"sessions: {overall.num_sessions}")
    lines.append(f"total_cost: ${overall.total_cost:.6f}")
    lines.append(f"avg_cost_per_turn: ${overall.avg_cost_per_turn:.6f}")
    lines.append(f"avg_cache_hit_rate: {overall.avg_cache_hit_rate:.0%}")
    lines.append("bucket_share_%: " + ", ".join(
        f"{b}={p:.0f}%" for b, p in sorted(overall.bucket_pct.items())
    ))

    if by_model and len(by_model) > 1:
        lines.append("\n=== PER-MODEL COMPARISON (same workload) ===")
        for s in by_model:
            lines.append(
                f"{s.model}: cost/turn=${s.avg_cost_per_turn:.6f}, "
                f"cache_hit={s.avg_cache_hit_rate:.0%}, "
                f"out_tokens/turn={s.avg_output_tokens_per_turn:.0f}, "
                f"sessions={s.num_sessions}, turns={s.total_turns}"
            )

    lines.append("\n=== DETECTED CHANGES (recent window vs prior) ===")
    if not findings:
        lines.append("none significant")
    for i, f in enumerate(findings, 1):
        lines.append(f"[{i}] ({f.severity}) {f.kind}: {f.summary}")
        if f.kind == "prompt_change":
            lines.append("    prior_prompt: "
                         + (f.evidence.get("prior_prompt", "")[:_PROMPT_TRUNC]))
            lines.append("    recent_prompt: "
                         + (f.evidence.get("recent_prompt", "")[:_PROMPT_TRUNC]))
    return "\n".join(lines)


def judge(
    overall: OverallSummary,
    findings: List[Finding],
    by_model: Optional[List[ModelSummary]] = None,
    api_key: Optional[str] = None,
    model: str = _DEFAULT_MODEL,
    chat: Optional[Callable[[dict, str], dict]] = None,
) -> Judgment:
    """Ask the LLM to explain the cost picture from the grounded digest."""
    key = api_key or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("no API key: set OPENAI_API_KEY or pass api_key=")
    caller = chat or _default_chat

    digest = build_digest(overall, findings, by_model)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _RUBRIC},
            {"role": "user", "content": digest},
        ],
        "temperature": 0,
    }
    resp = caller(payload, key)
    verdict = (
        resp.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        or "(no verdict returned)"
    )
    return Judgment(verdict=verdict, model=model, prompt_chars=len(digest))
