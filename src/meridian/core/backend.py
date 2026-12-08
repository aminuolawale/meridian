"""Array backend selection (DESIGN §8). NumPy always; CuPy if requested and installed."""

from __future__ import annotations

from types import ModuleType

import numpy as np


def get_xp(name: str = "numpy") -> ModuleType:
    if name == "numpy":
        return np
    if name == "cupy":
        try:
            import cupy  # type: ignore[import-not-found]
        except ImportError as e:
            raise RuntimeError("backend 'cupy' requested but CuPy is not installed") from e
        return cupy
    raise ValueError(f"unknown backend {name!r}; expected 'numpy' or 'cupy'")


def to_numpy(a) -> np.ndarray:
    return a.get() if hasattr(a, "get") else np.asarray(a)
