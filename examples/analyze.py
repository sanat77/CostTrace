"""CostTrace brains demo — thin wrapper over the real `costtrace` CLI.

Lets you run the analysis without `pip install` (adds src to path, loads the
key from .env). Once installed, prefer the real command:

    costtrace analyze [--limit N] [--date yyyy/mm/dd] [--conversationId conv_xxx]

Run here:
    python3 examples/analyze.py [same flags]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import _bootstrap  # noqa: E402

_bootstrap.setup()

from CostTrace.cli import main  # noqa: E402

if __name__ == "__main__":
    # default to the analyze subcommand for convenience
    argv = sys.argv[1:] or ["analyze"]
    if argv and argv[0] != "analyze":
        argv = ["analyze", *argv]
    sys.exit(main(argv))
