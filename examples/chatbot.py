"""
A minimal ChatGPT-style chatbot on the CLI, built on the OpenAI Agents SDK.

This is just a realistic, working app — no cost instrumentation yet. We use it
as the "specimen": run real multi-turn conversations, then later inspect the
session body, response ids, usage, etc.

We use OpenAIConversationsSession so the conversation is server-managed and gets
a stable `conv_...` id. The app prints that id at startup so you can later pull
the whole session with the Conversations API.

Run:
    python3 examples/chatbot.py

On first run it auto-installs the openai-agents SDK if missing, and auto-loads
your OPENAI_API_KEY from the environment or a nearby .env file. No manual setup.

Commands inside the chat:
    /id     show the conversation id
    /dump   write the full session (all items) to examples/out/<conv_id>.json
    /new    start a fresh conversation
    /exit   quit

After every turn the CostTrace SDK one-liner `capture(result, conversation_id)`
persists {provider, conversation_id, response_ids} to
examples/out/costtrace_captures.json (the canonical capture schema).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import _bootstrap  # noqa: E402

_bootstrap.setup()

from openai.types.responses import ResponseTextDeltaEvent  # noqa: E402

from agents import Agent, OpenAIConversationsSession, Runner  # noqa: E402

from CostTrace import capture  # noqa: E402  (the SDK one-liner)

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

# Where the CostTrace SDK writes captured {provider, conversation_id, response_ids}.
CAPTURE_PATH = OUT / "costtrace_captures.json"


def build_agent() -> Agent:
    return Agent(
        name="Assistant",
        instructions=(
            "You are a helpful, concise assistant in a command-line chat. "
            "Answer directly and keep formatting simple."
        ),
        model="gpt-4o-mini",
    )


async def stream_reply(agent: Agent, session: OpenAIConversationsSession, user_text: str):
    """Run one turn, stream tokens to stdout, and return the finished result."""
    result = Runner.run_streamed(agent, user_text, session=session)
    print("assistant> ", end="", flush=True)
    async for event in result.stream_events():
        if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
            print(event.data.delta, end="", flush=True)
    print()  # newline after the streamed answer
    return result


def print_step_info(result) -> None:
    """Show the response ids + usage for the turn that just finished.

    One turn can involve MULTIPLE model calls (e.g. a tool loop), so we print
    every response in raw_responses, not just the last one.
    """
    print(f"  [step] {len(result.raw_responses)} model call(s):")
    for mr in result.raw_responses:
        u = mr.usage
        cached = u.input_tokens_details.cached_tokens if u and u.input_tokens_details else None
        print(
            f"    response_id={mr.response_id} "
            f"in={getattr(u, 'input_tokens', None)} cached={cached} "
            f"out={getattr(u, 'output_tokens', None)} total={getattr(u, 'total_tokens', None)}"
        )
    print(f"  [step] last_response_id={result.last_response_id}")


async def conversation_id(session: OpenAIConversationsSession) -> str:
    # The conversation id is created lazily on first API call. _get_session_id()
    # triggers that creation (via conversations.create) and returns the id.
    return await session._get_session_id()


async def main() -> None:
    agent = build_agent()
    session = OpenAIConversationsSession()

    conv_id = await conversation_id(session)
    print("=" * 60)
    print("CLI Chatbot (OpenAI Agents SDK). Type /exit to quit.")
    print(f"conversation_id: {conv_id}")
    print("=" * 60)

    loop = asyncio.get_event_loop()
    while True:
        try:
            # read input without blocking the event loop
            user_text = await loop.run_in_executor(None, lambda: input("\nyou> ").strip())
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return

        if not user_text:
            continue
        if user_text == "/exit":
            print("bye.")
            return
        if user_text == "/id":
            print(f"conversation_id: {await conversation_id(session)}")
            continue
        if user_text == "/dump":
            cid = await conversation_id(session)
            items = await session.get_items()
            path = OUT / f"{cid}.json"
            path.write_text(json.dumps({"conversation_id": cid,
                                        "item_count": len(items),
                                        "items": items}, indent=2, default=str))
            print(f"  wrote {len(items)} session items -> {path}")
            continue
        if user_text == "/new":
            session = OpenAIConversationsSession()
            print(f"started new conversation: {await conversation_id(session)}")
            continue
        try:
            result = await stream_reply(agent, session, user_text)
            print_step_info(result)
            # CostTrace SDK one-liner: persist provider + conversation id + response ids
            cid = await conversation_id(session)
            capture(result, cid, path=CAPTURE_PATH)
        except Exception as e:  # keep the REPL alive on transient errors
            print(f"[error] {e}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
