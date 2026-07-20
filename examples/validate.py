"""Pre-brains validation gate.

Reads the capture file with the CostTrace SDK and runs the full validation
pipeline — schema validation (ingest) then existence/content validation
(fetch) — reporting exactly what passed and what was rejected. This is the
checkpoint that guarantees only clean, valid data reaches the brains.

Run:
    python3 examples/validate.py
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
from CostTrace.paths import default_capture_path  # noqa: E402

CAPTURE_PATH = default_capture_path()   # ./.costtrace/captures.json


def main() -> None:
    print("=" * 70)
    print("STEP 1 — ingest: schema + id-format validation")
    print("=" * 70)
    captures = load_captures(CAPTURE_PATH)   # raises IngestError on bad input
    print(f"  capture file      : {CAPTURE_PATH}")
    print(f"  schema version    : {captures.version}")
    print(f"  records loaded     : {len(captures.records)}")
    for rec in captures.records:
        print(f"    - {rec.provider}  {rec.conversation_id}  ({len(rec.response_ids)} ids)")

    print()
    print("=" * 70)
    print("STEP 2 — fetch: existence + content validation (per response id)")
    print("=" * 70)
    report = fetch_captures(captures)        # resilient: rejects bad ids, keeps going

    print(f"  valid conversations : {len(report.conversations)}")
    print(f"  valid calls fetched : {report.fetched_calls}")
    print(f"  rejections          : {len(report.rejections)}")
    for r in report.rejections:
        print(f"    ! {r}")

    print()
    for conv in report.conversations:
        kinds: dict = {}
        for call in conv.calls:
            for m in call.messages:
                kinds[str(m.kind)] = kinds.get(str(m.kind), 0) + 1
        print(f"  {conv.conversation_id}")
        print(f"    calls={len(conv.calls)}  input={conv.input_tokens} "
              f"cached={conv.cached_tokens} output={conv.output_tokens}")
        print(f"    message kinds across conversation: {kinds}")

    print()
    print("=" * 70)
    if report.ok:
        print("RESULT: all input validated — ready for the brains ✅")
    else:
        print(f"RESULT: {len(report.rejections)} item(s) rejected; "
              f"{report.fetched_calls} valid calls passed to the brains ⚠️")
    print("=" * 70)


if __name__ == "__main__":
    main()
