"""Default on-disk locations for CostTrace data.

Data lives in a project-local ``.costtrace/`` directory (like ``.git/``) in the
current working directory — the user never has to specify a path. This keeps
each project's captures with the project and out of ``site-packages`` (which is
wiped on reinstall). Override the location with the ``COSTTRACE_HOME`` env var.
Paths are created lazily on first write.
"""

from __future__ import annotations

import os
from pathlib import Path


def costtrace_dir() -> Path:
    """Return the project-local CostTrace data dir, creating it if needed."""
    base = Path(os.environ.get("COSTTRACE_HOME", ".costtrace")).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    return base


def default_capture_path() -> Path:
    """Where captured ids (conv/resp) are stored: ./.costtrace/captures.json."""
    return costtrace_dir() / "captures.json"


def default_metrics_path() -> Path:
    """Where the per-session metrics history is stored: ./.costtrace/metrics.jsonl."""
    return costtrace_dir() / "metrics.jsonl"
