"""Tests for schema + ingestion validation."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from CostTrace import load_captures, parse_captures  # noqa: E402
from CostTrace.ingest import IngestError  # noqa: E402


def _payload(records):
    return {"costtrace_version": "1", "records": records}


def test_valid_payload():
    cf = parse_captures(_payload([
        {"provider": "openai_agents", "conversation_id": "conv_1",
         "response_ids": ["resp_a", "resp_b"]},
    ]))
    assert len(cf.records) == 1
    assert cf.records[0].response_ids == ["resp_a", "resp_b"]


def test_duplicate_conversations_merge():
    cf = parse_captures(_payload([
        {"provider": "openai_agents", "conversation_id": "conv_1", "response_ids": ["resp_a"]},
        {"provider": "openai_agents", "conversation_id": "conv_1", "response_ids": ["resp_b", "resp_a"]},
    ]))
    assert len(cf.records) == 1
    assert cf.records[0].response_ids == ["resp_a", "resp_b"]


@pytest.mark.parametrize("records,fragment", [
    ([{"conversation_id": "conv_1", "response_ids": ["resp_a"]}], "provider"),
    ([{"provider": "nope", "conversation_id": "conv_1", "response_ids": ["resp_a"]}], "provider"),
    ([{"provider": "openai_agents", "response_ids": ["resp_a"]}], "conversation_id"),
    ([{"provider": "openai_agents", "conversation_id": "conv_1", "response_ids": []}], "response_ids"),
    ([{"provider": "openai_agents", "conversation_id": "bad", "response_ids": ["resp_a"]}], "conv_"),
    ([{"provider": "openai_agents", "conversation_id": "conv_1", "response_ids": ["xyz"]}], "resp_"),
])
def test_invalid_records_rejected(records, fragment):
    with pytest.raises(IngestError) as e:
        parse_captures(_payload(records))
    assert fragment in str(e.value)


def test_empty_records_strict_vs_lenient():
    with pytest.raises(IngestError):
        parse_captures(_payload([]))
    assert parse_captures(_payload([]), strict=False).records == []


def test_load_missing_file():
    with pytest.raises(IngestError):
        load_captures("/tmp/nope_costtrace_does_not_exist.json")


def test_load_invalid_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    with pytest.raises(IngestError):
        load_captures(p)


def test_roundtrip_file(tmp_path):
    p = tmp_path / "cap.json"
    p.write_text(json.dumps(_payload([
        {"provider": "openai_agents", "conversation_id": "conv_1", "response_ids": ["resp_a"]},
    ])))
    cf = load_captures(p)
    assert cf.by_conversation()["conv_1"].response_ids == ["resp_a"]
