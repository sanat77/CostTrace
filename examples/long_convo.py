"""
Drive a long conversation (12+ exchanges) whose accumulated prompt crosses
OpenAI's 1,024-token prompt-cache threshold, so later turns report cached_tokens.

Captures are written with the CostTrace SDK (src.capture.capture) into the
canonical capture file, proving the end-to-end path: dev one-liner -> schema.

Run:
    python3 examples/long_convo.py [model]
    # e.g. python3 examples/long_convo.py gpt-5.4-nano
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import _bootstrap  # noqa: E402

_bootstrap.setup()

from agents import Agent, OpenAIConversationsSession, Runner  # noqa: E402

from chatbot import conversation_id  # noqa: E402

from CostTrace import capture  # noqa: E402  (the SDK one-liner)

# Model is selectable so we can compare cost across models.
MODEL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("COSTTRACE_MODEL", "gpt-4o-mini")

SYSTEM = (
    "You are a knowledgeable space-history tutor. For every question, give a "
    "thorough, multi-paragraph answer with concrete dates, names, mission "
    "numbers, and technical detail. Always end with a short 'Key takeaways' "
    "list of 3 bullet points. Be precise and educational."
)

QUESTIONS = [
    "Give me an overview of the history of human space exploration.",
    "Tell me in detail about the Sputnik program and its impact.",
    "Explain the Mercury program and its astronauts.",
    "Describe the Gemini program and what it accomplished.",
    "Walk me through the Apollo program leading up to Apollo 11.",
    "What happened during Apollo 13 and how was it resolved?",
    "Explain the Space Shuttle program's goals and major milestones.",
    "Tell me about the Hubble Space Telescope and its servicing missions.",
    "Describe the construction and purpose of the International Space Station.",
    "Explain the rise of SpaceX and reusable rockets.",
    "What are the Artemis program's goals for returning to the Moon?",
    "Summarize the key challenges of a crewed mission to Mars.",
]


async def main() -> None:
    agent = Agent(name="SpaceTutor", instructions=SYSTEM, model=MODEL)
    session = OpenAIConversationsSession()
    conv_id = await conversation_id(session)
    print(f"model: {MODEL}")
    print(f"conversation_id: {conv_id}\n")

    print(f"{'turn':>4} {'input':>7} {'cached':>7} {'output':>7} {'total':>7}   note")
    print("-" * 60)

    for i, q in enumerate(QUESTIONS, 1):
        result = Runner.run_streamed(agent, q, session=session)
        # drain the stream silently (we only care about usage here)
        async for _ in result.stream_events():
            pass
        # CostTrace SDK one-liner: persist provider + conv id + response ids
        capture(result, conv_id)   # -> ./.costtrace/captures.json (no path needed)

        mr = result.raw_responses[-1]
        u = mr.usage
        cached = u.input_tokens_details.cached_tokens if u and u.input_tokens_details else 0
        note = ""
        if (u.input_tokens or 0) >= 1024 and cached == 0:
            note = "<- >1024 tokens, cache eligible"
        if cached and cached > 0:
            note = "<- CACHE HIT"
        print(f"{i:>4} {u.input_tokens:>7} {cached:>7} {u.output_tokens:>7} "
              f"{u.total_tokens:>7}   {note}")

    print(f"\nDone. {len(QUESTIONS)} exchanges under conversation {conv_id}")
    print("Run: python3 examples/inspect_responses.py  to see the full cost picture.")


if __name__ == "__main__":
    asyncio.run(main())
