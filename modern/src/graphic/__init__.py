"""GraPHIC — Graph-Captured Plasma Hybrid-Implicit Code.

Public top-level namespace aliasing the underlying ``cft_revival`` package so
users and downstream packages can import ``graphic`` and ``graphic.pic2d.*``
seamlessly from either a source checkout or an installed wheel.
"""

from __future__ import annotations

import sys

import cft_revival as _core
from cft_revival import pic2d

__version__ = "1.0.0"
__path__ = list(__path__) + list(_core.__path__)
sys.modules.setdefault("graphic.pic2d", pic2d)
__all__ = ["__version__", "pic2d"]


def __getattr__(name: str):
    return getattr(_core, name)
