"""CostTrace command-line interface.

Installed as the ``costtrace`` command (see pyproject [project.scripts]).

    costtrace analyze                          # analyze everything captured
    costtrace analyze --limit 5                # the 5 most recent conversations
    costtrace analyze --date 2026/07/20        # only conversations from that day
    costtrace analyze --starting-date 2026/07/01   # from that day until today
    costtrace analyze --conversationId conv_abc123  # one specific conversation
    costtrace analyze --no-judge               # skip the LLM explanation

Filters compose; --date and --starting-date are mutually exclusive.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional

from .capture_schema import CaptureFile, _parse_ts
from .fetch import fetch_captures
from .ingest import IngestError, load_captures
from .paths import costtrace_dir, default_capture_path, default_metrics_path
from .pricing import Pricer
from .analysis import (
    compute_session_metric,
    detect_all,
    judge,
    load_metrics,
    summarize_by_model,
    summarize_overall,
    upsert_metrics,
)
from .analysis.metrics import SessionMetric


# --------------------------------------------------------------------------
# filters
# --------------------------------------------------------------------------
def parse_cli_date(value: str) -> date:
    """Parse yyyy/mm/dd (or yyyy-mm-dd) into a date, or raise for argparse."""
    for fmt in ("%Y/%m/%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        f"invalid date {value!r}; expected yyyy/mm/dd"
    )


def _date_matches(item_date: Optional[date], on_date, starting_date) -> bool:
    if on_date is not None:
        return item_date == on_date
    if starting_date is not None:
        return item_date is not None and item_date >= starting_date
    return True


def filter_captures(
    cf: CaptureFile, conversation_id, on_date, starting_date, limit
) -> List:
    """Reduce captures pre-fetch so we only fetch what will be analyzed."""
    recs = list(cf.records)
    if conversation_id:
        recs = [r for r in recs if r.conversation_id == conversation_id]
    if on_date or starting_date:
        def cap_date(r):
            ts = _parse_ts(r.captured_at)
            return ts.date() if ts else None
        recs = [r for r in recs if _date_matches(cap_date(r), on_date, starting_date)]
    # most recent first
    recs.sort(key=lambda r: r.captured_at or "", reverse=True)
    if limit is not None:
        recs = recs[:limit]
    return recs


def filter_metrics(
    metrics: List[SessionMetric], conversation_id, on_date, starting_date, limit
) -> List[SessionMetric]:
    """Select which stored metric rows to analyze."""
    rows = list(metrics)
    if conversation_id:
        rows = [m for m in rows if m.conversation_id == conversation_id]
    if on_date or starting_date:
        def met_date(m):
            ts = _parse_ts(m.last_seen or m.computed_at)
            return ts.date() if ts else None
        rows = [m for m in rows if _date_matches(met_date(m), on_date, starting_date)]
    rows.sort(key=lambda m: (m.last_seen or m.computed_at or ""), reverse=True)
    if limit is not None:
        rows = rows[:limit]
    return rows


# --------------------------------------------------------------------------
# analyze command
# --------------------------------------------------------------------------
def _load_env_key() -> None:
    """Ensure OPENAI_API_KEY is available: env var, else a .env in the project.

    Looked-up locations (first hit wins): the process environment, a .env in the
    project root (next to .costtrace/), then a .env in the current directory.
    """
    if os.environ.get("OPENAI_API_KEY"):
        return
    candidates = []
    try:
        candidates.append(costtrace_dir().parent / ".env")
    except Exception:
        pass
    candidates.append(Path.cwd() / ".env")
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            s = line.strip()
            if s.startswith("#") or "=" not in s:
                continue
            key, _, val = s.partition("=")
            if key.strip() == "OPENAI_API_KEY":
                val = val.strip().strip('"').strip("'")
                if val:
                    os.environ["OPENAI_API_KEY"] = val
                    return


def run_analyze(
    conversation_id: Optional[str] = None,
    on_date: Optional[date] = None,
    starting_date: Optional[date] = None,
    limit: Optional[int] = None,
    do_judge: bool = True,
    captures_path: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
) -> int:
    captures_path = captures_path or default_capture_path()
    metrics_path = metrics_path or default_metrics_path()
    pricing_cache = costtrace_dir() / "litellm_prices.json"

    _load_env_key()

    # 1) load captures
    try:
        captures = load_captures(captures_path)
    except IngestError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception:
        print(f"no captures found at {captures_path}. "
              f"Run your app with CostTrace's capture() first.", file=sys.stderr)
        return 2

    # 2) fetch only the captures that pass the filters, refresh the store
    selected = filter_captures(captures, conversation_id, on_date, starting_date, limit)
    if selected:
        if not os.environ.get("OPENAI_API_KEY"):
            print(
                "error: OPENAI_API_KEY is not set.\n"
                "  Set it with:  export OPENAI_API_KEY=sk-...\n"
                "  or add a line  OPENAI_API_KEY=sk-...  to a .env file in your "
                "project root.",
                file=sys.stderr,
            )
            return 4
        try:
            report = fetch_captures(CaptureFile(records=selected))
        except Exception as e:
            print(f"error fetching from provider: {e}", file=sys.stderr)
            return 3
        pricer = Pricer.default(cache_path=pricing_cache)
        fresh = [compute_session_metric(c, pricer) for c in report.conversations]
        stats = upsert_metrics(fresh, path=metrics_path)
        print(f"store: +{stats['added']} new, {stats['updated']} updated, "
              f"{stats['pruned']} pruned, {stats['kept']} kept")
        if report.rejections:
            print(f"  ({len(report.rejections)} response id(s) rejected)")

    # 3) analyze the filtered set from the durable store
    all_metrics = load_metrics(metrics_path)
    analysis_set = filter_metrics(all_metrics, conversation_id, on_date, starting_date, limit)
    if not analysis_set:
        print("no conversations match the given filters.")
        return 0

    overall = summarize_overall(analysis_set)
    by_model = summarize_by_model(analysis_set)
    findings = detect_all(overall, analysis_set)
    _render(overall, by_model, findings, analysis_set, do_judge)
    return 0


def _render(overall, by_model, findings, analysis_set, do_judge) -> None:
    print("\n" + "=" * 70)
    print("WHERE THE MONEY GOES")
    print("=" * 70)
    print(f"sessions: {overall.num_sessions}   total: ${overall.total_cost:.6f}   "
          f"avg cache-hit: {overall.avg_cache_hit_rate:.0%}")
    for bucket, pct in sorted(overall.bucket_pct.items(), key=lambda x: -x[1]):
        print(f"  {bucket:<10} {pct:5.1f}%   ${overall.bucket_cost.get(bucket, 0):.6f}")

    if len(by_model) > 1:
        print("\n" + "=" * 70)
        print("PER-MODEL COMPARISON")
        print("=" * 70)
        print(f"  {'model':<22} {'cost/turn':>12} {'cache':>7} {'out tok/turn':>13} "
              f"{'turns':>6}")
        for s in by_model:
            print(f"  {s.model:<22} ${s.avg_cost_per_turn:>10.6f} "
                  f"{s.avg_cache_hit_rate:>6.0%} {s.avg_output_tokens_per_turn:>13.0f} "
                  f"{s.total_turns:>6}")
        cheapest, priciest = by_model[-1], by_model[0]
        if cheapest.avg_cost_per_turn > 0:
            factor = priciest.avg_cost_per_turn / cheapest.avg_cost_per_turn
            print(f"\n  {priciest.model} costs {factor:.1f}x more per turn than "
                  f"{cheapest.model}")

    print("\n" + "=" * 70)
    print("WHAT CHANGED (deterministic signals)")
    print("=" * 70)
    if not findings:
        print("  no significant changes detected")
    for i, f in enumerate(findings, 1):
        print(f"  [{i}] ({f.severity}) {f.kind}: {f.summary}")

    if do_judge:
        print("\n" + "=" * 70)
        print("JUDGE (LLM explanation)")
        print("=" * 70)
        try:
            verdict = judge(overall, findings, by_model=by_model)
            print(verdict.verdict)
            print(f"\n(model={verdict.model}, digest={verdict.prompt_chars} chars)")
        except Exception as e:
            print(f"  judge unavailable: {e}")


# --------------------------------------------------------------------------
# arg parsing
# --------------------------------------------------------------------------
_EPILOG = """\
examples:
  costtrace analyze                              analyze everything captured
  costtrace analyze --limit 5                    the 5 most recent conversations
  costtrace analyze --date 2026/07/20            only that day
  costtrace analyze --starting-date 2026/07/01   from that day until today
  costtrace analyze --conversationId conv_abc    a single conversation
  costtrace analyze --no-judge                   skip the LLM explanation

setup:
  Set your OpenAI key one of two ways:
    export OPENAI_API_KEY=sk-...
    or put  OPENAI_API_KEY=sk-...  in a .env file in your project root.

  Data is stored in a .costtrace/ folder at your project root (the nearest
  parent with .git or pyproject.toml). Override with COSTTRACE_HOME=/path.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="costtrace",
        description="CostTrace — an X-ray for your LLM token spend.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    a = sub.add_parser(
        "analyze",
        help="analyze captured conversations",
        description="Analyze captured conversations: where spend goes, what "
                    "changed over time, and an LLM explanation.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    a.add_argument("--limit", type=int, metavar="N",
                   help="analyze the N most recent conversations")
    a.add_argument("--conversation-id", "--conversationId", dest="conversation_id",
                   metavar="conv_xxx", help="analyze a single conversation")
    when = a.add_mutually_exclusive_group()
    when.add_argument("--date", type=parse_cli_date, metavar="yyyy/mm/dd",
                      help="only conversations from this day")
    when.add_argument("--starting-date", type=parse_cli_date, dest="starting_date",
                      metavar="yyyy/mm/dd",
                      help="conversations from this day until today")
    a.add_argument("--no-judge", action="store_true",
                   help="skip the LLM explanation (offline)")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "analyze":
        return run_analyze(
            conversation_id=args.conversation_id,
            on_date=args.date,
            starting_date=args.starting_date,
            limit=args.limit,
            do_judge=not args.no_judge,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
