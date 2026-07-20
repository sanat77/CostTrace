"""CostTrace brains — end-to-end analysis over your captured conversations.

Run:
    python3 examples/analyze.py            # analyze everything captured
    python3 examples/analyze.py --no-judge # skip the LLM call (offline)

Flow: load captures -> fetch -> per-session metrics -> update store ->
aggregate -> detect changes -> LLM judge -> print report.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import _bootstrap  # noqa: E402

_bootstrap.setup()

from CostTrace import fetch_captures, load_captures  # noqa: E402
from CostTrace.paths import default_capture_path, default_metrics_path  # noqa: E402
from CostTrace.pricing import Pricer  # noqa: E402
from CostTrace.analysis import (  # noqa: E402
    compute_session_metric,
    detect_all,
    judge,
    load_metrics,
    summarize_by_model,
    summarize_overall,
    upsert_metrics,
)

PRICING_CACHE = Path(__file__).parent / "out" / "litellm_prices.json"


def main() -> None:
    do_judge = "--no-judge" not in sys.argv

    # 1) load captured ids + fetch full traces
    captures = load_captures(default_capture_path())
    report = fetch_captures(captures)
    pricer = Pricer.default(cache_path=PRICING_CACHE)

    # 2) per-session metrics for the freshly fetched conversations
    fresh = [compute_session_metric(conv, pricer) for conv in report.conversations]

    # 3) update the durable store (append/upsert/prune)
    stats = upsert_metrics(fresh, path=default_metrics_path())
    print(f"store: +{stats['added']} new, {stats['updated']} updated, "
          f"{stats['pruned']} pruned, {stats['kept']} kept "
          f"-> {default_metrics_path()}")

    # 4) analyze the ENTIRE store (history + fresh)
    all_metrics = load_metrics(default_metrics_path())
    overall = summarize_overall(all_metrics)
    by_model = summarize_by_model(all_metrics)
    findings = detect_all(overall, all_metrics)

    print("\n" + "=" * 70)
    print("WHERE THE MONEY GOES")
    print("=" * 70)
    print(f"sessions: {overall.num_sessions}   total: ${overall.total_cost:.6f}   "
          f"avg cache-hit: {overall.avg_cache_hit_rate:.0%}")
    for bucket, pct in sorted(overall.bucket_pct.items(), key=lambda x: -x[1]):
        print(f"  {bucket:<10} {pct:5.1f}%   ${overall.bucket_cost.get(bucket, 0):.6f}")

    if len(by_model) > 1:
        print("\n" + "=" * 70)
        print("PER-MODEL COMPARISON (same workload)")
        print("=" * 70)
        print(f"  {'model':<16} {'cost/turn':>12} {'cache':>7} {'out tok/turn':>13} "
              f"{'turns':>6}")
        for s in by_model:
            print(f"  {s.model:<16} ${s.avg_cost_per_turn:>10.6f} "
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
    else:
        print("\n(--no-judge: skipped LLM call)")


if __name__ == "__main__":
    main()
