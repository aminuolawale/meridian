"""Linear colour calibration fitted on the linear coadd, before restoration (book §4.4, §8.2 step 1).

The design's default is a diagonal calibration fitted to Gaia DR3 spectrophotometry.
This build has no offline Gaia catalogue, so the diagonal gains are set so that the
median field star has R/G = B/G = 1 ('average star is white'). That is a
convention, not a measurement (L0); the 3x3 matrix option is not offered because
the book shows it is worse than the diagonal on emission nebulae (Table 4.2).
Narrowband channels use continuum-normalized scaling: each channel is divided by
the median flux of the same stars.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..detect.stars import detect_stars
from ..pipeline.pass1 import aperture_flux


@dataclass
class ColorCalibration:
    gains: dict[str, float]
    method: str
    n_stars: int
    scatter: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def star_ratio_gains(channels: dict[str, np.ndarray], ref_name: str, detect_on: np.ndarray,
                     valid: np.ndarray, fwhm: float, method: str) -> ColorCalibration:
    st = detect_stars(np.where(valid, detect_on, 0), max_stars=1500)
    ok = (~st.saturated) & (st.snr > 30)
    st = st.take(np.nonzero(ok)[0][:800])
    notes: list[str] = []
    if len(st) < 20:
        return ColorCalibration({k: 1.0 for k in channels}, "none", len(st),
                                notes=[f"only {len(st)} unsaturated stars with SNR>30: gains left at 1"])
    r = max(2.0, 1.5 * fwhm)
    flux = {k: aperture_flux(v, st.x, st.y, r) for k, v in channels.items()}
    ref = flux[ref_name]
    gains, scat = {}, {}
    for k, f in flux.items():
        good = (f > 0) & (ref > 0) & np.isfinite(f) & np.isfinite(ref)
        ratio = f[good] / ref[good]
        med = float(np.median(ratio))
        gains[k] = 1.0 / med if med > 0 else 1.0
        scat[k] = float(1.4826 * np.median(np.abs(np.log(ratio / med))))
    return ColorCalibration(gains, method, int(len(st)), scat, notes)
