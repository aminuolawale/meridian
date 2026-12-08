"""Noise beyond the diagonal VAR plane (DESIGN §4.3, book §8.1 and Open Problem 3).

The VAR plane omits correlations from shared calibration masters and from
resampling. This model carries the compact form the book proposes: common-mode
variances plus a per-tile noise power spectrum. Downstream estimators take a
NoiseModel rather than a bare variance array so that they cannot silently
assume white noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TileId = tuple[int, int]


@dataclass
class NoiseModel:
    # Variance added coherently to every pixel by a shared master (e.g. "master_dark").
    common_mode: dict[str, float] = field(default_factory=dict)
    # Radially averaged noise PSD per output tile, normalized so white noise is flat at 1.
    tile_psd: dict[TileId, np.ndarray] = field(default_factory=dict)

    @property
    def is_white(self) -> bool:
        """True only when nothing beyond the diagonal is known. Not a claim of whiteness."""
        return not self.common_mode and not self.tile_psd

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NoiseModel):
            return NotImplemented
        return (
            self.common_mode == other.common_mode
            and self.tile_psd.keys() == other.tile_psd.keys()
            and all(np.array_equal(self.tile_psd[k], other.tile_psd[k]) for k in self.tile_psd)
        )
