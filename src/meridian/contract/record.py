"""The four-plane data contract D = (I, Sigma, M, P) of book Eq. (8.1), plus what
the book says a complete contract still needs (DESIGN §4.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.wcs import WCS

from .evidence import EvidenceLevel
from .noise import NoiseModel
from .provenance import Provenance
from .psf import PSFModel


@dataclass
class Record:
    sci: np.ndarray                 # float32 linear flux, (H, W) or (C, H, W)
    var: np.ndarray                 # float32 diagonal variance, same shape as sci,
                                    # or (6, H, W) unique covariance planes for matrix-calibrated RGB
    mask: np.ndarray                # uint16 MaskBit plane, (H, W) or same shape as sci
    psf: PSFModel | None = None
    wcs: WCS | None = None
    noise: NoiseModel = field(default_factory=NoiseModel)
    meta: Provenance = field(default_factory=Provenance)
    resid: np.ndarray | None = None       # normalized forward residual z_res, same shape as sci
    support: np.ndarray | None = None     # uint8 multiresolution support, (J, H, W)
    bg_diag: dict[str, Any] = field(default_factory=dict)  # model choice, condition number, chi2_td
    channels: list[str] = field(default_factory=list)      # names of the sci planes, e.g. ["L", "R", "G", "B"]
    bunit: str = "e-"

    def __post_init__(self) -> None:
        self.sci = np.asarray(self.sci, dtype=np.float32)
        self.var = np.asarray(self.var, dtype=np.float32)
        self.mask = np.asarray(self.mask, dtype=np.uint16)
        if self.sci.ndim not in (2, 3):
            raise ValueError(f"sci must be (H, W) or (C, H, W), got {self.sci.shape}")
        hw = self.sci.shape[-2:]
        rgb_cov = self.sci.ndim == 3 and self.sci.shape[0] == 3 and self.var.shape == (6, *hw)
        if self.var.shape != self.sci.shape and not rgb_cov:
            raise ValueError(f"var shape {self.var.shape} does not match sci {self.sci.shape}")
        if self.mask.shape not in (hw, self.sci.shape):
            raise ValueError(f"mask shape {self.mask.shape} must be {hw} or {self.sci.shape}")
        if self.resid is not None:
            self.resid = np.asarray(self.resid, dtype=np.float32)
            if self.resid.shape != self.sci.shape:
                raise ValueError(f"resid shape {self.resid.shape} does not match sci {self.sci.shape}")
        if self.support is not None:
            self.support = np.asarray(self.support, dtype=np.uint8)
            if self.support.ndim != 3 or self.support.shape[1:] != hw:
                raise ValueError(f"support must be (J, {hw[0]}, {hw[1]}), got {self.support.shape}")

    @property
    def shape(self) -> tuple[int, int]:
        return self.sci.shape[-2:]

    @property
    def evidence(self) -> EvidenceLevel:
        """Derived from the ledger, never set by hand: the weakest stage that touched this product."""
        return self.meta.evidence()

    @property
    def has_full_rgb_covariance(self) -> bool:
        return self.var.shape[0] == 6 and self.var.shape != self.sci.shape
