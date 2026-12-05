"""Plugin registry for Amber v2 (model-agnostic: only printed_llm)."""

from __future__ import annotations

import importlib
from pathlib import Path

REGISTRY = {
    "printed_llm": ("amberlib.printed", "PrintedEngineWorkload"),
}


def load_workload(name: str, *, package_dir: str | Path | None = None):
    if name not in REGISTRY:
        raise KeyError(f"unknown plugin {name!r}; available: {sorted(REGISTRY)}")
    mod, cls = REGISTRY[name]
    klass = getattr(importlib.import_module(mod), cls)
    return klass(package_dir=package_dir)
