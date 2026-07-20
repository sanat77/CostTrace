"""CostTrace — a deterministic cost-attribution profiler for LLM spend.

Public API:

    from CostTrace import capture
    capture(result, conversation_id)          # the dev one-liner

    from CostTrace import load_captures, fetch_captures
    captures = load_captures("costtrace_captures.json")   # validated ids
    report = fetch_captures(captures)                      # validated traces
    # report.conversations -> analyze;  report.rejections -> what was dropped
"""

from __future__ import annotations

from .capture import capture
from .capture_schema import (
    CAPTURE_VERSION,
    CaptureFile,
    CaptureRecord,
    CaptureSchemaError,
    Provider,
)
from .fetch import fetch_captures
from .ingest import IngestError, load_captures, parse_captures
from .pricing import Pricer
from .providers import FetchReport, ProviderAuthError, Rejection, supported_providers
from .trace import CallTrace, ConversationTrace, Message, MessageKind

__version__ = "0.1.0"

__all__ = [
    # capture
    "capture",
    # ingest
    "load_captures",
    "parse_captures",
    "IngestError",
    # fetch
    "fetch_captures",
    "FetchReport",
    "Rejection",
    "ProviderAuthError",
    "supported_providers",
    # schema
    "CaptureFile",
    "CaptureRecord",
    "CaptureSchemaError",
    "Provider",
    "CAPTURE_VERSION",
    # trace model
    "ConversationTrace",
    "CallTrace",
    "Message",
    "MessageKind",
    # pricing
    "Pricer",
    "__version__",
]

