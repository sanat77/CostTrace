"""Tests for the brains: metrics, store, aggregate, detect, judge."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from CostTrace.analysis import (  # noqa: E402
    build_digest,
    compute_session_metric,
    detect_all,
    judge,
    load_metrics,
    summarize_overall,
    upsert_metrics,
)
from CostTrace.analysis.metrics import SessionMetric  # noqa: E402
from CostTrace.pricing import Pricer  # noqa: E402
from CostTrace.schema import Usage  # noqa: E402
from CostTrace.trace import (  # noqa: E402
    CallTrace,
    ConversationTrace,
    Message,
    MessageKind,
)


def _call(model, in_tok, cached, out_tok, sys_text="You are a tutor.", when=None):
    msgs = [
        Message("system", MessageKind.SYSTEM, sys_text, 0),
        Message("user", MessageKind.HISTORY, "prior turn " * 20, 1),
        Message("user", MessageKind.USER, "what is the moon?", 2),
        Message("assistant", MessageKind.OUTPUT, "the moon is ...", 3),
    ]
    return CallTrace(
        response_id="resp_x", model=model,
        usage=Usage(input_tokens=in_tok, output_tokens=out_tok, cache_read_tokens=cached),
        messages=msgs, created_at=when,
    )


def _trace(cid, calls):
    return ConversationTrace(conversation_id=cid, provider="openai_agents", calls=calls)


# --- metrics ---------------------------------------------------------------
def test_bucket_split_sums_to_total_cost():
    pricer = Pricer()  # bundled yaml
    trace = _trace("conv_1", [_call("gpt-4o-mini", 1000, 0, 200)])
    m = compute_session_metric(trace, pricer)
    # bucket costs should sum (approx) to the total cost
    assert abs(sum(m.bucket_cost.values()) - m.total_cost) < 1e-6
    assert m.system_prompt_hash  # captured a fingerprint
    assert m.num_turns == 1


def test_cache_hit_rate_and_prompt_hash_change():
    pricer = Pricer()
    m1 = compute_session_metric(_trace("c1", [_call("gpt-4o-mini", 1000, 800, 100, "PROMPT A")]), pricer)
    m2 = compute_session_metric(_trace("c2", [_call("gpt-4o-mini", 1000, 800, 100, "PROMPT B")]), pricer)
    assert m1.cache_hit_rate == 0.8
    assert m1.system_prompt_hash != m2.system_prompt_hash


# --- store -----------------------------------------------------------------
def test_store_upsert_and_prune(tmp_path):
    p = tmp_path / "metrics.jsonl"
    now = datetime(2026, 7, 19, tzinfo=timezone.utc)

    def sm(cid, rid_count, last_days_ago, cost=0.01):
        return SessionMetric(
            conversation_id=cid, provider="openai_agents", model="gpt-4o-mini",
            num_turns=rid_count, num_calls=rid_count, response_id_count=rid_count,
            input_tokens=100, cached_tokens=0, output_tokens=10,
            total_cost=cost, cost_per_turn=cost / rid_count, cache_hit_rate=0.0,
            bucket_cost={"user": cost}, system_prompt_hash="a1", system_prompt_text="p",
            last_seen=(now - timedelta(days=last_days_ago)).isoformat(),
        )

    # seed: one fresh, one expired (older than 15d)
    s1 = upsert_metrics([sm("c_new", 2, 1), sm("c_old", 1, 40)],
                        path=p, retention_days=15, now=now)
    assert s1["added"] == 2 and s1["pruned"] == 1
    assert {m.conversation_id for m in load_metrics(p)} == {"c_new"}

    # re-run: c_new unchanged -> not updated; c_grew is new
    s2 = upsert_metrics([sm("c_new", 2, 1), sm("c_grew", 3, 0)],
                        path=p, retention_days=15, now=now)
    assert s2["added"] == 1 and s2["updated"] == 0

    # c_new gained a turn -> updated
    s3 = upsert_metrics([sm("c_new", 5, 0)], path=p, retention_days=15, now=now)
    assert s3["updated"] == 1


# --- aggregate + detect ----------------------------------------------------
def _metric(cid, cost_per_turn, cache, model, phash, days_ago, out_tok=100,
            bucket=None):
    now = datetime(2026, 7, 19, tzinfo=timezone.utc)
    return SessionMetric(
        conversation_id=cid, provider="openai_agents", model=model,
        num_turns=1, num_calls=1, response_id_count=1,
        input_tokens=1000, cached_tokens=int(1000 * cache), output_tokens=out_tok,
        total_cost=cost_per_turn, cost_per_turn=cost_per_turn, cache_hit_rate=cache,
        bucket_cost=bucket or {"user": cost_per_turn},
        system_prompt_hash=phash, system_prompt_text=f"prompt-{phash}",
        last_seen=(now - timedelta(days=days_ago)).isoformat(),
    )


def test_detect_flags_cost_increase_and_prompt_change():
    # prior (cheap, prompt a1) then recent (expensive, prompt b2)
    metrics = [
        _metric("c1", 0.001, 0.9, "gpt-4o-mini", "a1", 10),
        _metric("c2", 0.001, 0.9, "gpt-4o-mini", "a1", 9),
        _metric("c3", 0.003, 0.1, "gpt-4o-mini", "b2", 2),
        _metric("c4", 0.003, 0.1, "gpt-4o-mini", "b2", 1),
    ]
    overall = summarize_overall(metrics)
    findings = detect_all(overall, metrics)
    kinds = {f.kind for f in findings}
    assert "cost_increase" in kinds
    assert "prompt_change" in kinds     # surfaced as a candidate, not the only one
    assert "cache_drop" in kinds        # another candidate driver


def test_detect_flags_model_shift():
    metrics = [
        _metric("c1", 0.001, 0.5, "gpt-4o-mini", "a1", 10),
        _metric("c2", 0.001, 0.5, "gpt-4o-mini", "a1", 9),
        _metric("c3", 0.02, 0.5, "gpt-4o", "a1", 2),
        _metric("c4", 0.02, 0.5, "gpt-4o", "a1", 1),
    ]
    overall = summarize_overall(metrics)
    kinds = {f.kind for f in detect_all(overall, metrics)}
    assert "model_shift" in kinds


# --- judge (offline via injected chat) -------------------------------------
def test_judge_uses_grounded_digest_without_network():
    metrics = [
        _metric("c1", 0.001, 0.9, "gpt-4o-mini", "a1", 10),
        _metric("c2", 0.001, 0.9, "gpt-4o-mini", "a1", 9),
        _metric("c3", 0.003, 0.1, "gpt-4o-mini", "b2", 2),
        _metric("c4", 0.003, 0.1, "gpt-4o-mini", "b2", 1),
    ]
    overall = summarize_overall(metrics)
    findings = detect_all(overall, metrics)

    captured = {}

    def fake_chat(payload, api_key):
        captured["payload"] = payload
        return {"choices": [{"message": {"content": "History resend dominates; "
                                                    "cache drop drove the rise."}}]}

    j = judge(overall, findings, api_key="test", chat=fake_chat)
    assert "cache drop" in j.verdict
    # digest was grounded and sent as the user message
    user_msg = captured["payload"]["messages"][1]["content"]
    assert "OVERALL SPEND" in user_msg
    assert "cost_increase" in user_msg


def test_build_digest_includes_prompt_texts_on_change():
    metrics = [
        _metric("c1", 0.001, 0.9, "gpt-4o-mini", "a1", 10),
        _metric("c2", 0.001, 0.9, "gpt-4o-mini", "a1", 9),
        _metric("c3", 0.003, 0.1, "gpt-4o-mini", "b2", 2),
        _metric("c4", 0.003, 0.1, "gpt-4o-mini", "b2", 1),
    ]
    overall = summarize_overall(metrics)
    findings = detect_all(overall, metrics)
    digest = build_digest(overall, findings)
    assert "prompt-a1" in digest and "prompt-b2" in digest
