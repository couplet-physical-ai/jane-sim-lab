"""Load the compiled reflexes (lib/jldyn_rs.abi3.so, built by build.sh) through either entry point."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from .abi import CReflex, PyO3Reflex

SO = Path(__file__).resolve().parent.parent / "lib" / "jldyn_rs.abi3.so"
_mod = None


def module():
    global _mod
    if _mod is None:
        spec = importlib.util.spec_from_file_location("jldyn_rs", SO)
        _mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_mod)
    return _mod


def load(kind: str, config: dict, via: str = "pyo3"):
    if via == "pyo3":
        return PyO3Reflex(module(), kind, config)
    if via == "c":
        return CReflex(SO, kind, config)
    raise ValueError(via)
