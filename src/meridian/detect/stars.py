"""Star detection, centroids, fluxes and second-moment FWHM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..calib.calibrate import robust_std


def background_map(img: np.ndarray, block: int = 64) -> tuple[np.ndarray, float]:
    """Coarse sigma-clipped block medians, bilinearly upsampled; and the robust pixel noise."""
    h, w = img.shape
    nby, nbx = max(1, h // block), max(1, w // block)
    cut = img[: nby * block, : nbx * block].reshape(nby, block, nbx, block).transpose(0, 2, 1, 3).reshape(nby, nbx, -1)
    med = np.nanmedian(cut, axis=2)
    mad = np.nanmedian(np.abs(cut - med[..., None]), axis=2) * 1.4826
    clipped = np.where(np.abs(cut - med[..., None]) < 3 * mad[..., None], cut, np.nan)
    med = np.nanmedian(clipped, axis=2)
    med = np.where(np.isfinite(med), med, np.nanmedian(med))
    if nby > 2 and nbx > 2:
        med = ndimage.median_filter(med, size=3, mode="nearest")
    zy, zx = h / nby, w / nbx
    yy = (np.arange(h) + 0.5) / zy - 0.5
    xx = (np.arange(w) + 0.5) / zx - 0.5
    bg = ndimage.map_coordinates(med, np.meshgrid(yy, xx, indexing="ij"), order=1, mode="nearest")
    return bg.astype(np.float32), pixel_noise(img)


def pixel_noise(img: np.ndarray) -> float:
    """Robust per-pixel white-noise sigma from x minus the mean of its 8 neighbours, so that nebulae,
    gradients and star wings (structure wider than a pixel) do not inflate it: Var = sigma^2 (1 + 1/8)."""
    x = np.asarray(img, dtype=np.float32)
    nb = (ndimage.uniform_filter(x, 3, mode="nearest") * 9 - x) / 8
    h = (x - nb)[1:-1, 1:-1]
    return robust_std(h[::2, ::2]) / np.sqrt(1 + 1 / 8)


@dataclass
class Stars:
    x: np.ndarray
    y: np.ndarray
    flux: np.ndarray
    peak: np.ndarray
    fwhm: np.ndarray
    snr: np.ndarray
    saturated: np.ndarray
    noise: float
    background: float

    def __len__(self) -> int:
        return int(self.x.size)

    def take(self, idx) -> "Stars":
        return Stars(self.x[idx], self.y[idx], self.flux[idx], self.peak[idx], self.fwhm[idx],
                     self.snr[idx], self.saturated[idx], self.noise, self.background)

    def xy(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])


def detect_stars(img: np.ndarray, sat_mask: np.ndarray | None = None, k_sigma: float = 5.0,
                 max_stars: int = 3000, half: int = 5, border: int = 12) -> Stars:
    img = np.asarray(img, dtype=np.float32)
    bg, noise = background_map(img)
    resid = img - bg
    sm = ndimage.gaussian_filter(resid, 1.2)
    sm_noise = robust_std(sm[::2, ::2])
    peaks = (sm == ndimage.maximum_filter(sm, size=2 * half + 1)) & (sm > k_sigma * sm_noise)
    peaks[:border] = peaks[-border:] = False
    peaks[:, :border] = peaks[:, -border:] = False
    py, px = np.nonzero(peaks)
    if py.size == 0:
        e = np.array([])
        return Stars(e, e, e, e, e, e, np.array([], bool), noise, float(np.median(bg)))
    order = np.argsort(-sm[py, px])
    py, px = py[order], px[order]
    # Non-maximum suppression: flat-topped (saturated) cores give many equal maxima.
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([px, py]))
    taken = np.zeros(py.size, bool)
    keep = []
    for i in range(py.size):
        if taken[i]:
            continue
        keep.append(i)
        taken[tree.query_ball_point((px[i], py[i]), r=2 * half)] = True
        if len(keep) >= max_stars * 2:
            break
    py, px = py[keep], px[keep]

    off = np.arange(-half, half + 1)
    wy = py[:, None, None] + off[None, :, None]
    wx = px[:, None, None] + off[None, None, :]
    win = resid[wy, wx]
    # Gaussian-windowed centroid, iterated once from the peak
    g = np.exp(-0.5 * (off[:, None] ** 2 + off[None, :] ** 2) / 2.0 ** 2)
    pos = np.clip(win, 0, None) * g
    s = pos.sum(axis=(1, 2)) + 1e-12
    dy = (pos * off[None, :, None]).sum(axis=(1, 2)) / s
    dx = (pos * off[None, None, :]).sum(axis=(1, 2)) / s
    r2 = (off[None, :, None] - dy[:, None, None]) ** 2 + (off[None, None, :] - dx[:, None, None]) ** 2
    ap = r2 <= (half - 0.5) ** 2
    flux = (win * ap).sum(axis=(1, 2))
    wpos = np.clip(win, 0, None) * ap
    sw = wpos.sum(axis=(1, 2)) + 1e-12
    m2 = (wpos * r2).sum(axis=(1, 2)) / sw
    # For a Gaussian, <r^2> over the full profile = 2 sigma^2; the aperture truncates slightly.
    fwhm = 2.3548 * np.sqrt(np.maximum(m2, 1e-6) / 2.0)
    peak = win[:, half, half]
    snr = flux / (noise * np.sqrt(ap.sum(axis=(1, 2))))
    sat = np.zeros(py.size, bool)
    if sat_mask is not None:
        o3 = np.arange(-1, 2)
        sat = sat_mask[py[:, None, None] + o3[None, :, None], px[:, None, None] + o3[None, None, :]].any(axis=(1, 2))
    ok = (flux > 0) & (fwhm > 0.6) & np.isfinite(fwhm)
    # cosmic rays and hot pixels are sharper than any star: drop detections far below the median width
    if ok.sum() > 10:
        ok &= fwhm > 0.55 * np.median(fwhm[ok])
    x = (px + dx)[ok]
    y = (py + dy)[ok]
    stars = Stars(x.astype(np.float64), y.astype(np.float64), flux[ok], peak[ok], fwhm[ok], snr[ok], sat[ok],
                  noise, float(np.median(bg)))
    order = np.argsort(-stars.flux)[:max_stars]
    return stars.take(order)
