"""
Take the stored { conversation_id: [response_ids] } map and, for each response,
pull the FULL picture from the OpenAI Responses API:

  - request input content   (GET /v1/responses/{id}/input_items)
  - response output content (GET /v1/responses/{id})
  - usage: input / cached / output / reasoning / total tokens
  - model, status, timing, previous_response_id, conversation link
  - computed dollar cost (via src/pricing.py)

Run:
    python3 examples/inspect_responses.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import _bootstrap  # noqa: E402

_bootstrap.setup()

from CostTrace import load_captures  # noqa: E402
from CostTrace.pricing import Pricer  # noqa: E402
from CostTrace.schema import Usage  # noqa: E402
from CostTrace.paths import default_capture_path  # noqa: E402

CAPTURE_PATH = default_capture_path()   # ./.costtrace/captures.json
PRICING_CACHE = Path(__file__).parent / "out" / "litellm_prices.json"
API = "https://api.openai.com/v1"


def _get(path: str) -> dict:
    req = urllib.request.Request(
        f"{API}{path}",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def _text_of(item: dict) -> str:
    """Flatten a message item's content parts into plain text."""
    parts = item.get("content")
    if isinstance(parts, str):
        return parts
    out = []
    for p in parts or []:
        if isinstance(p, dict) and "text" in p:
            out.append(p["text"])
    return " ".join(out)


def describe_response(resp_id: str, pricer: Pricer) -> dict:
    resp = _get(f"/responses/{resp_id}")
    inputs = _get(f"/responses/{resp_id}/input_items").get("data", [])

    u = resp.get("usage") or {}
    in_tok = u.get("input_tokens", 0)
    out_tok = u.get("output_tokens", 0)
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    reasoning = (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
    model = resp.get("model", "")

    usage = Usage(input_tokens=in_tok, output_tokens=out_tok, cache_read_tokens=cached)
    cost = pricer.cost(model, usage)

    # request content = the input items (reverse chrono from API -> restore order)
    req_msgs = [
        {"role": it.get("role", it.get("type")), "text": _text_of(it)[:120]}
        for it in reversed(inputs)
    ]
    # response content = output items
    out_msgs = [
        _text_of(it)[:200]
        for it in resp.get("output", [])
        if it.get("type") == "message"
    ]

    return {
        "response_id": resp_id,
        "model": model,
        "created_at": resp.get("created_at"),
        "status": resp.get("status"),
        "previous_response_id": resp.get("previous_response_id"),
        "conversation": (resp.get("conversation") or {}).get("id"),
        "usage": {
            "input_tokens": in_tok,
            "cached_tokens": cached,
            "output_tokens": out_tok,
            "reasoning_tokens": reasoning,
            "total_tokens": u.get("total_tokens"),
        },
        "cost_usd": round(cost, 8),
        "request_input": req_msgs,
        "response_output": out_msgs,
    }


def main() -> None:
    if not CAPTURE_PATH.exists():
        sys.exit(f"no capture file found at {CAPTURE_PATH} (run the chatbot first)")
    captures = load_captures(CAPTURE_PATH)   # SDK ingestion + validation
    pricer = Pricer.default(cache_path=PRICING_CACHE)   # LiteLLM (cached) -> yaml fallback

    grand_cost = 0.0
    grand_in = grand_out = grand_cached = 0

    for record in captures.records:
        conv_id, resp_ids = record.conversation_id, record.response_ids
        print("=" * 78)
        print(f"CONVERSATION {conv_id}   ({len(resp_ids)} responses)")
        print("=" * 78)
        conv_cost = 0.0
        for rid in resp_ids:
            try:
                d = describe_response(rid, pricer)
            except Exception as e:
                print(f"  ! {rid}: {e}")
                continue
            us = d["usage"]
            conv_cost += d["cost_usd"]
            grand_cost += d["cost_usd"]
            grand_in += us["input_tokens"] or 0
            grand_out += us["output_tokens"] or 0
            grand_cached += us["cached_tokens"] or 0

            print(f"\n  response_id : {d['response_id']}")
            print(f"  model       : {d['model']}   status={d['status']}")
            print(f"  prev_resp   : {d['previous_response_id']}")
            print(f"  tokens      : in={us['input_tokens']} "
                  f"cached={us['cached_tokens']} out={us['output_tokens']} "
                  f"reasoning={us['reasoning_tokens']} total={us['total_tokens']}")
            print(f"  cost        : ${d['cost_usd']:.6f}")
            print(f"  REQUEST ({len(d['request_input'])} input items):")
            for m in d["request_input"]:
                print(f"     [{m['role']}] {m['text']}")
            print("  RESPONSE:")
            for t in d["response_output"]:
                print(f"     {t}")
        print(f"\n  -- conversation subtotal: ${conv_cost:.6f} --\n")

    print("=" * 78)
    print("GRAND TOTAL")
    print("=" * 78)
    print(f"  input_tokens : {grand_in} (cached {grand_cached})")
    print(f"  output_tokens: {grand_out}")
    print(f"  total cost   : ${grand_cost:.6f}")
    print(f"  pricing table: {pricer.version}")


if __name__ == "__main__":
    main()
