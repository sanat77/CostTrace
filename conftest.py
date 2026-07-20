"""Pytest bootstrap: make the `CostTrace` package importable from the source tree.

The package files live in ``src/`` and are mapped to the import name
``CostTrace`` at build time via ``package-dir`` in pyproject.toml. We replicate
that mapping here so the test suite can ``import CostTrace`` directly from the
checkout without installing the wheel first.
"""

import importlib.util
import sys
from pathlib import Path

_SRC = Path(__file__).parent / "src"

if "CostTrace" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "CostTrace",
        _SRC / "__init__.py",
        submodule_search_locations=[str(_SRC)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["CostTrace"] = module
    spec.loader.exec_module(module)
