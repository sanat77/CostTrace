"""Shared setup for the example scripts.

Keeps the examples runnable with a plain `python3 examples/<script>.py`:
  * install the OpenAI Agents SDK on first run if it's missing, and
  * load OPENAI_API_KEY from the environment or a nearby .env file.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path


def ensure_deps() -> None:
    """Install runtime deps used by the examples if they aren't importable yet."""
    if (
        importlib.util.find_spec("agents") is None
        or importlib.util.find_spec("openai") is None
    ):
        print("[setup] installing openai-agents (first run only)...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "openai-agents"]
        )
    if importlib.util.find_spec("tiktoken") is None:
        print("[setup] installing tiktoken (first run only)...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "tiktoken"]
        )


def load_api_key() -> None:
    """Ensure OPENAI_API_KEY is set: use env, else pull from a nearby .env file."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    here = Path(__file__).resolve()
    candidates = [here.parent / ".env", here.parents[1] / ".env"]
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            s = line.strip()
            if s.startswith("OPENAI_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    os.environ["OPENAI_API_KEY"] = val
                    print(f"[setup] loaded OPENAI_API_KEY from {p}", flush=True)
                    return
    sys.exit(
        "OPENAI_API_KEY is not set and no .env with it was found.\n"
        "Set it with:  export OPENAI_API_KEY=sk-...   then rerun."
    )


def setup() -> None:
    # keep example data under examples/.costtrace (a child of this folder),
    # unless the user explicitly set COSTTRACE_HOME
    os.environ.setdefault(
        "COSTTRACE_HOME", str(Path(__file__).resolve().parent / ".costtrace")
    )
    ensure_deps()
    load_api_key()
