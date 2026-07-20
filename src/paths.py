"""Default on-disk locations for CostTrace data.

Data lives in a project-local ``.costtrace/`` directory (like ``.git/``). To
keep it in ONE predictable place no matter which sub-folder you run from, we
walk up from the current directory to the project root — the nearest ancestor
containing a ``.costtrace/``, ``.git/`` or ``pyproject.toml``. This guarantees
that ``capture()`` (called by your app) and the ``costtrace`` CLI resolve to the
same directory even when invoked from different folders.

Override the location entirely with the ``COSTTRACE_HOME`` env var.
Paths are created lazily on first write.
"""

from __future__ import annotations

import os
from pathlib import Path

_ROOT_MARKERS = (".costtrace", ".git", "pyproject.toml")


def _find_base() -> Path:
    """Resolve the .costtrace directory: env override, else project root."""
    override = os.environ.get("COSTTRACE_HOME")
    if override:
        return Path(override).expanduser()

    start = Path.cwd().resolve()
    for d in (start, *start.parents):
        if any((d / marker).exists() for marker in _ROOT_MARKERS):
            return d / ".costtrace"
    return start / ".costtrace"   # fallback: current directory


def costtrace_dir() -> Path:
    """Return the CostTrace data dir, creating it if needed."""
    base = _find_base()
    base.mkdir(parents=True, exist_ok=True)
    return base


def default_capture_path() -> Path:
    """Where captured ids (conv/resp) are stored: <root>/.costtrace/captures.json."""
    return costtrace_dir() / "captures.json"


def default_metrics_path() -> Path:
    """Where the per-session metrics history is stored: <root>/.costtrace/metrics.jsonl."""
    return costtrace_dir() / "metrics.jsonl"
