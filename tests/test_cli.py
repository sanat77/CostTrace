"""Tests for the CLI filters and argument parsing (offline)."""

import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from CostTrace.cli import (  # noqa: E402
    build_parser,
    filter_metrics,
    parse_cli_date,
)
from CostTrace.analysis.metrics import SessionMetric  # noqa: E402


def _m(cid, days_ago):
    now = datetime(2026, 7, 20, tzinfo=timezone.utc)
    return SessionMetric(
        conversation_id=cid, provider="openai_agents", model="gpt-4o-mini",
        num_turns=1, num_calls=1, response_id_count=1,
        input_tokens=100, cached_tokens=0, output_tokens=10,
        total_cost=0.01, cost_per_turn=0.01, cache_hit_rate=0.0,
        bucket_cost={"user": 0.01}, system_prompt_hash="a1", system_prompt_text="p",
        last_seen=(now - timedelta(days=days_ago)).isoformat(),
    )


def test_parse_cli_date_formats():
    assert parse_cli_date("2026/07/20") == date(2026, 7, 20)
    assert parse_cli_date("2026-07-20") == date(2026, 7, 20)
    with pytest.raises(Exception):
        parse_cli_date("20-07-2026")


def test_filter_by_conversation_id():
    rows = [_m("conv_a", 1), _m("conv_b", 2)]
    out = filter_metrics(rows, "conv_a", None, None, None)
    assert [m.conversation_id for m in out] == ["conv_a"]


def test_filter_by_limit_most_recent_first():
    rows = [_m("conv_old", 10), _m("conv_mid", 5), _m("conv_new", 1)]
    out = filter_metrics(rows, None, None, None, 2)
    assert [m.conversation_id for m in out] == ["conv_new", "conv_mid"]


def test_filter_by_exact_date():
    rows = [_m("conv_today", 0), _m("conv_yesterday", 1)]
    out = filter_metrics(rows, None, date(2026, 7, 20), None, None)
    assert [m.conversation_id for m in out] == ["conv_today"]


def test_filter_by_starting_date_until_today():
    rows = [_m("conv_old", 30), _m("conv_recent", 3), _m("conv_new", 0)]
    out = filter_metrics(rows, None, None, date(2026, 7, 15), None)
    assert set(m.conversation_id for m in out) == {"conv_recent", "conv_new"}


def test_date_and_starting_date_mutually_exclusive():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["analyze", "--date", "2026/07/20",
                           "--starting-date", "2026/07/01"])


def test_analyze_parses_all_filters():
    parser = build_parser()
    args = parser.parse_args([
        "analyze", "--limit", "5",
        "--conversationId", "conv_xyz", "--no-judge",
    ])
    assert args.limit == 5
    assert args.conversation_id == "conv_xyz"
    assert args.no_judge is True
