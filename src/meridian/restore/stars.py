"""Point sources fitted with the PSF before restoration, and restored apart from the extended sky
(book §5.3: 'Protecting such troughs requires fitting the stars as point sources with the PSF
before deconvolution'; §7.3, Eq. 7.10: the same forward star model separates stars from nebula).

A multiplicative restoration sharpens a bright star by drawing flux from its surroundings, so a
star on a nebula leaves a trough in the nebula even with the exact PSF. Here:

  1. stars are fitted on the coadd as a_s P(x - x_s) plus a local constant, by iterated
     least squares with neighbours subtracted (saturated cores and masked pixels excluded:
     a saturated star's flux comes from its wings);
  2. the extended image E = R - sum_s a_s P(x - x_s) is restored (Eq. 5.8);
  3. each star is added back as a point source at the delivered resolution, a_s T_eta(x - x_s)
     (T_eta: the PSF shrunk by the resolution gain of eta). Restoring a noiseless point with
     the multiplicative iteration rings; a point source needs no iteration to be sharpened.

The star layer is also the star/nebula split used by the display (Eq. 7.10).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import ndimage

from ..contract.mask import MaskBit
from ..detect.stars import detect_stars


@dataclass
class StarFit:
    x: np.ndarray
    y: np.ndarray
    amp: np.ndarray               # total flux (unit-sum PSF amplitude)
    saturated: np.ndarray
    half: int
    notes: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.x.size)

    def subset(self, sel: np.ndarray) -> "StarFit":
        return StarFit(self.x[sel], self.y[sel], self.amp[sel], self.saturated[sel], self.half, dict(self.notes))


def _shifted(psf: np.ndarray, dx: float, dy: float) -> np.ndarray:
    p = ndimage.shift(psf.astype(np.float64), (dy, dx), order=3, mode="constant")
    p = np.maximum(p, 0)
    return p / p.sum()


def _paste(img: np.ndarray, stamp: np.ndarray, cx: int, cy: int, scale: float) -> None:
    h = stamp.shape[0] // 2
    H, W = img.shape
    y0, y1, x0, x1 = cy - h, cy + h + 1, cx - h, cx + h + 1
    sy0, sx0 = max(0, -y0), max(0, -x0)
    sy1, sx1 = stamp.shape[0] - max(0, y1 - H), stamp.shape[1] - max(0, x1 - W)
    img[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)] += scale * stamp[sy0:sy1, sx0:sx1]


def fit_stars(img: np.ndarray, var: np.ndarray, mask: np.ndarray, valid: np.ndarray,
              psf_at: Callable[[float, float], np.ndarray], fwhm: float, max_stars: int = 6000,
              k_sigma: float = 5.0, passes: int = 2) -> tuple[StarFit, np.ndarray]:
    """Returns the fitted stars and their model image sum_s a_s P(x - x_s)."""
    H, W = img.shape
    sat = (mask & np.uint16(MaskBit.SATURATED)) != 0
    bad = sat | ((mask & np.uint16(MaskBit.LOW_CONFIDENCE)) != 0) | ~valid
    bad_d = ndimage.binary_dilation(bad, iterations=1)
    st = detect_stars(np.where(valid, img, 0), sat_mask=sat, k_sigma=k_sigma, max_stars=max_stars)
    if len(st) == 0:
        return StarFit(np.array([]), np.array([]), np.array([]), np.array([], bool), 0), np.zeros_like(img)
    # extended detections (nebular knots, galaxies) are not point sources
    pt = (st.fwhm < 1.6 * np.median(st.fwhm)) | st.saturated
    st = st.take(np.nonzero(pt)[0])
    p0 = psf_at(0.5 * W, 0.5 * H)
    half = p0.shape[0] // 2
    fit_r = max(3.0, 2.0 * fwhm)            # pixels used for the amplitude: core and inner wings
    off = np.arange(-half, half + 1)
    YY, XX = np.meshgrid(off, off, indexing="ij")
    sd = np.sqrt(np.maximum(var, 1e-30))
    n = len(st)
    amp = np.zeros(n)
    keep = np.ones(n, bool)
    cxs = np.round(st.x).astype(int)
    cys = np.round(st.y).astype(int)
    stamps = []
    for i in range(n):
        psf = psf_at(st.x[i], st.y[i])
        stamps.append(_shifted(psf, st.x[i] - cxs[i], st.y[i] - cys[i]).astype(np.float32))
    model = np.zeros_like(img, dtype=np.float64)
    for _ in range(passes):
        for i in range(n):
            cx, cy = cxs[i], cys[i]
            if cx < half or cy < half or cx >= W - half or cy >= H - half:
                keep[i] = False
                continue
            sl = (slice(cy - half, cy + half + 1), slice(cx - half, cx + half + 1))
            P = stamps[i]
            if amp[i] > 0:
                model[sl] -= amp[i] * P
            d = img[sl] - model[sl]
            r = np.hypot(XX - (st.x[i] - cx), YY - (st.y[i] - cy))
            # saturated stars: fit an annulus outside the masked core, with a wider radius
            use = (r <= (fit_r if not st.saturated[i] else 4 * fit_r)) & ~bad_d[sl]
            if st.saturated[i]:
                use &= r > 1.5 * fwhm
            if use.sum() < 8:
                keep[i] = False
                amp[i] = 0
                continue
            w = 1.0 / np.maximum(sd[sl][use], 1e-12) ** 2
            A = np.column_stack([P[use], np.ones(use.sum())])
            Aw = A * w[:, None]
            try:
                a, b = np.linalg.solve(A.T @ Aw, Aw.T @ d[use])
            except np.linalg.LinAlgError:
                keep[i], amp[i] = False, 0
                continue
            if not np.isfinite(a) or a <= 0:
                keep[i], amp[i] = False, 0
                continue
            core = use & (P > 0.2 * P.max())
            if core.any() and not st.saturated[i]:
                rel = np.abs(d[core] - b - a * P[core]).sum() / max(a * P[core].sum(), 1e-12)
                if rel > 0.35:        # blend, galaxy, nebular knot: leave it in the extended image
                    keep[i], amp[i] = False, 0
                    continue
            keep[i] = True
            amp[i] = a
            model[sl] += a * P
    sel = keep & (amp > 0)
    fit = StarFit(st.x[sel], st.y[sel], amp[sel], st.saturated[sel], half,
                  {"n_detected": int(n), "n_fitted": int(sel.sum()), "n_saturated_fitted": int((sel & st.saturated).sum()),
                   "fit_radius_px": round(fit_r, 2)})
    return fit, model.astype(np.float32)


def render_star_layer(shape: tuple[int, int], fit: StarFit, bins: np.ndarray, stamps: list[np.ndarray]
                      ) -> np.ndarray:
    """sum_s a_s Q_bin(s)(x - x_s): Q the profile of the nearest brightness bin (one bin: one profile)."""
    out = np.zeros(shape, np.float64)
    lb = np.log10(bins)
    for x, y, a in zip(fit.x, fit.y, fit.amp):
        k = int(np.argmin(np.abs(lb - np.log10(max(a, 1e-12)))))
        cx, cy = int(round(x)), int(round(y))
        q = _shifted(stamps[k], x - cx, y - cy)
        _paste(out, q, cx, cy, a)
    return out.astype(np.float32)
