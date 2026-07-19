"""Tests for the fetch/provider layer: resilient validation + classification.

Uses an injected fake HTTP layer, so no network access is required.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from CostTrace import fetch_captures  # noqa: E402
from CostTrace.capture_schema import CaptureFile, CaptureRecord  # noqa: E402
from CostTrace.trace import MessageKind  # noqa: E402
from CostTrace.providers.openai_agents import (  # noqa: E402
    OpenAIAgentsProvider,
    ProviderAuthError,
    _HTTPError,
)

# --- fake OpenAI backend ---------------------------------------------------
_RESPONSES = {
    "resp_good1": {
        "id": "resp_good1", "model": "gpt-4o-mini", "created_at": 1700000000,
        "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                  "input_tokens_details": {"cached_tokens": 40}},
        "previous_response_id": None, "conversation": {"id": "conv_1"},
        "output": [{"type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hello!"}]}],
    },
    "resp_good2": {
        "id": "resp_good2", "model": "gpt-4o-mini", "created_at": 1700000100,
        "usage": {"input_tokens": 150, "output_tokens": 10, "total_tokens": 160,
                  "input_tokens_details": {"cached_tokens": 90}},
        "previous_response_id": "resp_good1", "conversation": {"id": "conv_1"},
        "output": [{"type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": "Sure."}]}],
    },
}
_INPUT_ITEMS = {
    "resp_good1": {"data": [  # newest-first (desc); classifier reverses to chrono
        {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "Hi there"}]},
        {"type": "message", "role": "system",
         "content": [{"type": "input_text", "text": "You are helpful"}]},
    ]},
    "resp_good2": {"data": [
        {"type": "function_call_output", "call_id": "c1", "output": "{\"temp\": 72}"},
        {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "and now?"}]},
        {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": "Hello!"}]},
        {"type": "message", "role": "system",
         "content": [{"type": "input_text", "text": "You are helpful"}]},
    ]},
}


def fake_http_get(path: str, api_key: str):
    if path.endswith("/input_items"):
        rid = path.split("/responses/")[1].split("/input_items")[0]
        return _INPUT_ITEMS.get(rid, {"data": []})
    rid = path.split("/responses/")[1]
    if rid in _RESPONSES:
        return _RESPONSES[rid]
    raise _HTTPError(404, "HTTP 404")


def make_provider():
    return OpenAIAgentsProvider(api_key="test", http_get=fake_http_get)


# --- tests -----------------------------------------------------------------
def test_valid_record_builds_trace():
    prov = make_provider()
    rec = CaptureRecord("openai_agents", "conv_1", ["resp_good1", "resp_good2"])
    conv, rejections = prov.fetch_record(rec)
    assert rejections == []
    assert conv is not None
    assert len(conv.calls) == 2
    assert conv.input_tokens == 250
    assert conv.cached_tokens == 130
    assert conv.output_tokens == 30


def test_message_classification():
    prov = make_provider()
    rec = CaptureRecord("openai_agents", "conv_1", ["resp_good2"])
    conv, _ = prov.fetch_record(rec)
    kinds = [m.kind for m in conv.calls[0].messages]
    assert MessageKind.SYSTEM in kinds       # system prompt
    assert MessageKind.HISTORY in kinds      # prior assistant msg
    assert MessageKind.RETRIEVED in kinds    # tool output
    assert MessageKind.USER in kinds         # final user query
    assert MessageKind.OUTPUT in kinds       # the completion


def test_instructions_become_system_message():
    # a response whose system prompt is carried in `instructions` (Agents SDK)
    resp = {
        "id": "resp_instr", "model": "gpt-4o-mini", "created_at": 1700000000,
        "instructions": "You are a helpful tutor.",
        "usage": {"input_tokens": 50, "output_tokens": 5, "total_tokens": 55},
        "output": [{"type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok"}]}],
    }
    inputs = {"data": [{"type": "message", "role": "user",
                        "content": [{"type": "input_text", "text": "hi"}]}]}

    def http(path, key):
        return inputs if path.endswith("/input_items") else resp

    prov = OpenAIAgentsProvider(api_key="test", http_get=http)
    conv, _ = prov.fetch_record(CaptureRecord("openai_agents", "conv_1", ["resp_instr"]))
    msgs = conv.calls[0].messages
    assert msgs[0].kind is MessageKind.SYSTEM        # system prompt first
    assert msgs[0].content == "You are a helpful tutor."
    assert [m.position for m in msgs] == list(range(len(msgs)))  # contiguous positions


def test_bad_and_expired_ids_rejected_and_skipped():
    prov = make_provider()
    rec = CaptureRecord(
        "openai_agents", "conv_1",
        ["resp_good1", "not_a_resp_id", "resp_missing"],  # good, malformed, 404
    )
    conv, rejections = prov.fetch_record(rec)
    assert conv is not None and len(conv.calls) == 1     # kept the good one
    reasons = {r.identifier: r.reason for r in rejections}
    assert "not_a_resp_id" in reasons
    assert "malformed" in reasons["not_a_resp_id"]
    assert "resp_missing" in reasons
    assert "expired" in reasons["resp_missing"] or "not found" in reasons["resp_missing"]


def test_conversation_with_no_valid_responses_is_rejected():
    prov = make_provider()
    rec = CaptureRecord("openai_agents", "conv_dead", ["resp_missing"])
    conv, rejections = prov.fetch_record(rec)
    assert conv is None
    assert any(r.scope == "conversation" for r in rejections)


def test_auth_error_is_fatal():
    def auth_fail(path, api_key):
        raise _HTTPError(401, "HTTP 401")

    prov = OpenAIAgentsProvider(api_key="test", http_get=auth_fail)
    rec = CaptureRecord("openai_agents", "conv_1", ["resp_good1"])
    with pytest.raises(ProviderAuthError):
        prov.fetch_record(rec)


def test_missing_api_key_raises():
    with pytest.raises(ProviderAuthError):
        OpenAIAgentsProvider(api_key="", http_get=fake_http_get)


def test_fetch_captures_unknown_provider_rejected():
    cf = CaptureFile(records=[CaptureRecord("some_future_provider", "conv_1", ["resp_good1"])])
    report = fetch_captures(cf, api_key="test")
    assert report.conversations == []
    assert len(report.rejections) == 1
    assert report.rejections[0].scope == "provider"


def test_fetch_captures_mixed(monkeypatch):
    # patch the OpenAI provider's default transport so fetch_captures uses the fake
    import CostTrace.providers.openai_agents as oa
    monkeypatch.setattr(oa, "_default_http_get", fake_http_get)

    cf = CaptureFile(records=[
        CaptureRecord("openai_agents", "conv_1", ["resp_good1", "resp_missing"]),
    ])
    report = fetch_captures(cf, api_key="test")
    assert len(report.conversations) == 1
    assert report.fetched_calls == 1
    assert any("resp_missing" == r.identifier for r in report.rejections)
