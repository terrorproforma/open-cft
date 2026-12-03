"""Dynamic method registry discovering each architecture folder under ``surrogate-models/``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from torch import nn

SURROGATE_ROOT = Path(__file__).resolve().parent.parent

_METHOD_MODULES: dict[str, ModuleType] = {}


def available_methods() -> tuple[str, ...]:
    """Return sorted method folder names that expose a ``model.py`` with ``build_model``."""
    found: list[str] = []
    for child in sorted(SURROGATE_ROOT.iterdir()):
        if not child.is_dir():
            continue
        if child.name in {"common", "scripts", "tests", "__pycache__"} or child.name.startswith("."):
            continue
        if (child / "model.py").is_file():
            found.append(child.name)
    return tuple(found)


def load_method_module(method_name: str) -> ModuleType:
    """Import ``surrogate-models/<method_name>/model.py`` safely (supports hyphenated names)."""
    if method_name in _METHOD_MODULES:
        return _METHOD_MODULES[method_name]
    model_path = SURROGATE_ROOT / method_name / "model.py"
    if not model_path.is_file():
        raise KeyError(
            f"Unknown surrogate method {method_name!r}. Available: {available_methods()}"
        )
    mod_key = f"graphic_surrogate_method_{method_name.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(mod_key, model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load spec for {model_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_key] = module
    spec.loader.exec_module(module)
    _METHOD_MODULES[method_name] = module
    return module


def build_method(method_name: str, **kwargs: Any) -> nn.Module:
    """Instantiate a surrogate architecture by its folder name (e.g. 'ufno-2d', 'transolver')."""
    module = load_method_module(method_name)
    if not hasattr(module, "build_model"):
        raise AttributeError(f"{method_name}/model.py must define build_model(**kwargs)")
    return module.build_model(**kwargs)
