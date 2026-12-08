"""Spatially varying eigen-PSF model (book §5.2): P(x; u, v) = sum_j a_j(u, v) psi_j(x)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def n_poly_terms(order: int) -> int:
    """Number of 2D monomials u^p v^q with p + q <= order."""
    return (order + 1) * (order + 2) // 2


def poly_terms(u: float, v: float, order: int) -> np.ndarray:
    return np.array([u ** (d - q) * v ** q for d in range(order + 1) for q in range(d + 1)])


@dataclass
class PSFModel:
    stamps: np.ndarray      # (K, S, S) eigen-PSF stamps psi_j
    coeffs: np.ndarray      # (K, n_poly_terms(order)) polynomial coefficients of a_j(u, v)
    order: int              # polynomial order in the normalized field coordinates (u, v) in [-1, 1]

    def __post_init__(self) -> None:
        self.stamps = np.asarray(self.stamps, dtype=np.float32)
        self.coeffs = np.asarray(self.coeffs, dtype=np.float64)
        if self.stamps.ndim != 3 or self.stamps.shape[1] != self.stamps.shape[2]:
            raise ValueError(f"stamps must be (K, S, S), got {self.stamps.shape}")
        want = (self.stamps.shape[0], n_poly_terms(self.order))
        if self.coeffs.shape != want:
            raise ValueError(f"coeffs must be {want}, got {self.coeffs.shape}")

    @property
    def n_modes(self) -> int:
        return self.stamps.shape[0]

    def evaluate(self, u: float, v: float) -> np.ndarray:
        """PSF stamp at normalized field position (u, v). Not normalized or clipped (Table 8.1: open)."""
        a = self.coeffs @ poly_terms(u, v, self.order)
        return np.tensordot(a, self.stamps, axes=1)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PSFModel):
            return NotImplemented
        return (
            self.order == other.order
            and np.array_equal(self.stamps, other.stamps)
            and np.array_equal(self.coeffs, other.coeffs)
        )
