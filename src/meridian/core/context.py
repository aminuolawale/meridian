"""Run-wide state: the provenance ledger and deterministic seeding (DESIGN §2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import __version__
from ..contract.provenance import Provenance


def _key_to_int(key: Any) -> int:
    """Stable across processes and Python versions (unlike hash())."""
    if isinstance(key, (int, np.integer)) and key >= 0:
        return int(key)
    digest = hashlib.blake2b(repr(key).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


@dataclass
class RunContext:
    root_seed: int = 0
    provenance: Provenance = field(default_factory=Provenance)
    config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.provenance.root_seed = self.root_seed
        self.provenance.versions.setdefault("meridian", __version__)
        self.provenance.versions.setdefault("numpy", np.__version__)

    def seed_for(self, stage: str, *keys: Any) -> int:
        """A 63-bit seed that depends only on (root_seed, stage, keys): tiles and frames can run in any order."""
        ss = np.random.SeedSequence(self.root_seed, spawn_key=[_key_to_int(stage), *map(_key_to_int, keys)])
        return int(ss.generate_state(2, dtype=np.uint32).view(np.uint64)[0] >> 1)

    def rng(self, stage: str, *keys: Any) -> np.random.Generator:
        return np.random.default_rng(self.seed_for(stage, *keys))
