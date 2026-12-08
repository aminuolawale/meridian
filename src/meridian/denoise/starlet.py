"""Starlet (isotropic undecimated wavelet) transform and per-scale SURE soft thresholding
(book §5.3, §6.2-6.3).

The coadd noise is Gaussian with a known per-pixel variance (the VAR plane), so the
image is divided by sqrt(VAR) and thresholded at unit noise. The variance
stabilizing GAT of §6.1 is for single Poisson-Gaussian frames and is not needed
here. SURE with a coordinatewise estimator stays unbiased under correlated noise
provided each coefficient's own variance is right; that variance is taken per
scale from a Monte Carlo of the transform, which is the quantity the white-noise
SURE of the book's -108% example got wrong.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import ndimage

B3 = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16


def _smooth(x: np.ndarray, step: int) -> np.ndarray:
    k = np.zeros(4 * step + 1, dtype=np.float32)
    k[::step] = B3
    y = ndimage.convolve1d(x, k, axis=0, mode="mirror")
    return ndimage.convolve1d(y, k, axis=1, mode="mirror")


def starlet(x: np.ndarray, J: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Returns (detail planes w_1..w_J, coarse c_J); x = sum(w) + c_J."""
    c = x.astype(np.float32)
    planes = []
    for j in range(J):
        s = _smooth(c, 2 ** j)
        planes.append(c - s)
        c = s
    return planes, c


@lru_cache(maxsize=8)
def noise_per_scale(J: int) -> tuple[float, ...]:
    rng = np.random.default_rng(12345)
    planes, _ = starlet(rng.standard_normal((512, 512)).astype(np.float32), J)
    return tuple(float(np.std(p[32:-32, 32:-32])) for p in planes)


def sure_soft_threshold(w: np.ndarray, grid: np.ndarray | None = None) -> tuple[float, float]:
    """Unit-variance coefficients -> (tau*, SURE per coefficient at tau*)."""
    a = np.abs(w.ravel())
    if a.size > 400_000:
        a = a[:: a.size // 400_000 + 1]
    a2 = np.sort(a * a)
    n = a2.size
    grid = np.linspace(0, 6, 121) if grid is None else grid
    cum = np.concatenate([[0], np.cumsum(a2)])
    best = (0.0, np.inf)
    for t in grid:
        k = np.searchsorted(a2, t * t, side="right")      # coefficients with |w| <= t
        risk = float(n - 2 * k + cum[k] + (n - k) * t * t) / n
        if risk < best[1]:
            best = (float(t), risk)
    return best


def denoise(img: np.ndarray, var: np.ndarray, J: int = 5, valid: np.ndarray | None = None
            ) -> tuple[np.ndarray, dict]:
    sd = np.sqrt(np.maximum(var, 1e-30)).astype(np.float32)
    z = np.where(np.isfinite(img), img / sd, 0).astype(np.float32)
    planes, coarse = starlet(z, J)
    sig = noise_per_scale(J)
    taus, risks = [], []
    out = coarse.copy()
    sel = valid if valid is not None else np.ones(z.shape, bool)
    for j, (w, s) in enumerate(zip(planes, sig)):
        t, r = sure_soft_threshold(w[sel] / s)
        taus.append(t)
        risks.append(r)
        thr = t * s
        out += np.sign(w) * np.maximum(np.abs(w) - thr, 0)
    return out * sd, {"tau_per_scale": taus, "sure_risk_per_scale": risks, "noise_per_scale": list(sig)}


def significance_support(img: np.ndarray, var: np.ndarray, J: int = 5, k: float = 3.0) -> np.ndarray:
    """Multiresolution support: |w_j| > k sigma_j on the noise-normalized image. (J, H, W) bool."""
    sd = np.sqrt(np.maximum(var, 1e-30)).astype(np.float32)
    planes, _ = starlet(np.where(np.isfinite(img), img / sd, 0).astype(np.float32), J)
    sig = noise_per_scale(J)
    return np.stack([np.abs(w) > k * s for w, s in zip(planes, sig)])
