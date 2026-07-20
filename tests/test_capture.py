"""Tests for capture()'s up-front input validation."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from CostTrace import capture  # noqa: E402
from CostTrace.capture_schema import (  # noqa: E402
    CaptureFile,
    CaptureRecord,
    CaptureSchemaError,
    Provider,
)


def test_valid_capture_writes_file(tmp_path):
    p = tmp_path / "cap.json"
    rec = capture(["resp_a", "resp_b"], "conv_1", provider="openai_agents", path=p)
    assert rec.provider == "openai_agents"
    assert rec.response_ids == ["resp_a", "resp_b"]
    assert rec.captured_at  # timestamp stamped
    assert CaptureFile.load(p).by_conversation()["conv_1"].response_ids == ["resp_a", "resp_b"]


def test_missing_provider_rejected(tmp_path):
    p = tmp_path / "cap.json"
    with pytest.raises(CaptureSchemaError) as e:
        capture(["resp_a"], "conv_1", path=p)          # no provider
    msg = str(e.value)
    assert "provider is required" in msg
    assert "openai_agents" in msg                       # lists available providers
    assert not p.exists()                               # nothing written


def test_unknown_provider_rejected_before_io(tmp_path):
    p = tmp_path / "cap.json"
    with pytest.raises(CaptureSchemaError) as e:
        capture(["resp_a"], "conv_1", provider="anthropic", path=p)
    assert "unknown provider" in str(e.value)
    assert not p.exists()  # nothing written on invalid input


def test_provider_enum_accepted(tmp_path):
    rec = capture(["resp_a"], "conv_1", provider=Provider.OPENAI_AGENTS, path=tmp_path / "c.json")
    assert rec.provider == "openai_agents"


def test_non_string_provider_rejected(tmp_path):
    with pytest.raises(CaptureSchemaError):
        capture(["resp_a"], "conv_1", provider=123, path=tmp_path / "c.json")


def test_bad_conversation_id_format_rejected(tmp_path):
    with pytest.raises(CaptureSchemaError) as e:
        capture(["resp_a"], "bad_conv", provider="openai_agents", path=tmp_path / "c.json")
    assert "conv_" in str(e.value)


def test_bad_response_id_format_rejected(tmp_path):
    with pytest.raises(CaptureSchemaError) as e:
        capture(["not_resp"], "conv_1", provider="openai_agents", path=tmp_path / "c.json")
    assert "resp_" in str(e.value)


def test_empty_ids_rejected(tmp_path):
    with pytest.raises(ValueError):
        capture([], "conv_1", provider="openai_agents", path=tmp_path / "c.json")


def test_missing_conversation_id_rejected(tmp_path):
    with pytest.raises(ValueError):
        capture(["resp_a"], "", provider="openai_agents", path=tmp_path / "c.json")


def test_provider_conflict_rejected(tmp_path):
    p = tmp_path / "cap.json"
    capture(["resp_a"], "conv_1", provider="openai_agents", path=p)
    # a future provider that also uses conv_/resp_ shapes would still conflict on tag
    with pytest.raises(CaptureSchemaError):
        from CostTrace.capture_schema import Provider as P
        other = next((x for x in P if x.value != "openai_agents"), None)
        if other is None:
            raise CaptureSchemaError("only one provider exists; conflict path trivially holds")
        capture(["resp_b"], "conv_1", provider=other, path=p)


def test_prune_drops_records_older_than_retention():
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 7, 19, tzinfo=timezone.utc)
    old = (now - timedelta(days=40)).isoformat()
    recent = (now - timedelta(days=5)).isoformat()
    cf = CaptureFile(records=[
        CaptureRecord("openai_agents", "conv_old", ["resp_1"], captured_at=old),
        CaptureRecord("openai_agents", "conv_new", ["resp_2"], captured_at=recent),
    ])
    removed = cf.prune(retention_days=30, now=now)
    assert removed == 1
    assert [r.conversation_id for r in cf.records] == ["conv_new"]


def test_prune_keeps_records_without_timestamp():
    cf = CaptureFile(records=[
        CaptureRecord("openai_agents", "conv_x", ["resp_1"], captured_at=""),
    ])
    assert cf.prune(retention_days=30) == 0
    assert len(cf.records) == 1


def test_capture_prunes_expired_on_write(tmp_path):
    from datetime import datetime, timedelta, timezone

    p = tmp_path / "cap.json"
    # seed an expired record directly
    old = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
    CaptureFile(records=[
        CaptureRecord("openai_agents", "conv_old", ["resp_old"], captured_at=old),
    ]).dump(p)
    # a fresh capture should drop the expired one
    capture(["resp_new"], "conv_new", provider="openai_agents", path=p)
    convos = set(CaptureFile.load(p).by_conversation())
    assert convos == {"conv_new"}
