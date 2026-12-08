"""Field-varying elliptical Moffat PSF (book §1.3, §5.2).

Each frame's PSF is fitted on isolated, unsaturated stars; the quadratic form
Q(u, v) of the Moffat varies as a low-order polynomial across the field and the
index beta is shared. A Moffat stays a Moffat under an affine map, so the PSF in
the reference grid follows exactly from the registration Jacobian:
Q_ref = J^-T Q J^-1. The eigen-PSF representation required by the data contract
is produced from this model by sampling and PCA (`to_eigen`), so the stored modes
are smooth rather than noisy star stamps. Deviation from the book: the design
builds eigen-PSFs from star stamps directly (L0 either way).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..contract.psf import PSFModel, n_poly_terms, poly_terms
from ..detect.stars import Stars


def moffat_stamp(Q: np.ndarray, beta: float, half: int, dx: float = 0.0, dy: float = 0.0,
                 oversample: int = 3) -> np.ndarray:
    """Pixel-integrated (by oversampling) unit-sum elliptical Moffat on a (2h+1)^2 grid."""
    n = 2 * half + 1
    s = (np.arange(n * oversample) + 0.5) / oversample - half - 0.5
    yy, xx = np.meshgrid(s - dy, s - dx, indexing="ij")
    q = Q[0, 0] * xx * xx + 2 * Q[0, 1] * xx * yy + Q[1, 1] * yy * yy
    p = (1 + q) ** (-beta)
    p = p.reshape(n, oversample, n, oversample).mean(axis=(1, 3))
    return p / p.sum()


def moffat_fwhm(Q: np.ndarray, beta: float) -> tuple[float, float]:
    """FWHM along the two principal axes."""
    ev = np.linalg.eigvalsh(Q)
    k = np.sqrt(2 ** (1 / beta) - 1)
    return tuple(float(2 * k / np.sqrt(e)) for e in sorted(ev))  # (major, minor)


@dataclass
class FramePSF:
    beta: float
    order: int
    coeffs: np.ndarray               # (3, n_terms): polynomial for q11, q22, q12 in (u, v)
    shape: tuple[int, int]           # frame (H, W) for normalizing coordinates
    n_stars: int
    fwhm: float                      # median geometric-mean FWHM, px
    ellipticity: float               # median 1 - b/a
    resid_rms: float                 # median normalized fit residual

    def uv(self, x: float, y: float) -> tuple[float, float]:
        h, w = self.shape
        return 2 * x / max(w - 1, 1) - 1, 2 * y / max(h - 1, 1) - 1

    def Q(self, x: float, y: float) -> np.ndarray:
        t = poly_terms(*self.uv(x, y), self.order)
        q11, q22, q12 = self.coeffs @ t
        Q = np.array([[q11, q12], [q12, q22]])
        ev, evec = np.linalg.eigh(Q)
        ev = np.maximum(ev, 1e-4)
        return evec @ np.diag(ev) @ evec.T

    def Q_ref(self, x: float, y: float, J: np.ndarray) -> np.ndarray:
        Ji = np.linalg.inv(J)
        return Ji.T @ self.Q(x, y) @ Ji

    def to_dict(self) -> dict:
        return {"beta": self.beta, "order": self.order, "coeffs": self.coeffs.tolist(), "shape": list(self.shape),
                "n_stars": self.n_stars, "fwhm": self.fwhm, "ellipticity": self.ellipticity,
                "resid_rms": self.resid_rms}

    @classmethod
    def from_dict(cls, d: dict) -> "FramePSF":
        return cls(d["beta"], d["order"], np.array(d["coeffs"]), tuple(d["shape"]), d["n_stars"], d["fwhm"],
                   d["ellipticity"], d["resid_rms"])


def _fit_star(stamp: np.ndarray, fwhm0: float, noise: float):
    half = stamp.shape[0] // 2
    s = np.arange(-half, half + 1, dtype=float)
    yy, xx = np.meshgrid(s, s, indexing="ij")
    beta0 = 3.0
    a0 = fwhm0 / (2 * np.sqrt(2 ** (1 / beta0) - 1))
    l0 = np.log(1 / a0)
    p0 = [stamp.max(), 0.0, 0.0, l0, l0, 0.0, np.log(beta0 - 1), 0.0]

    def model(p):
        A, x0, y0, ll1, ll2, l21, lb, c = p
        l11, l22 = np.exp(ll1), np.exp(ll2)
        dx, dy = xx - x0, yy - y0
        # Q = L L^T with L = [[l11, 0], [l21, l22]]
        q = (l11 * dx) ** 2 + (l21 * dx + l22 * dy) ** 2
        return A * (1 + q) ** (-(1 + np.exp(lb))) + c

    def resid(p):
        return ((model(p) - stamp) / noise).ravel()

    # bounds: FWHM roughly 0.7..30 px, beta 1.3..10, centre within 2 px
    lmin, lmax = np.log(1 / 25.0), np.log(1 / 0.35)
    lo = [0, -2, -2, lmin, lmin, -2, np.log(0.3), -np.inf]
    hi = [np.inf, 2, 2, lmax, lmax, 2, np.log(9.0), np.inf]
    p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    try:
        r = least_squares(resid, p0, method="trf", max_nfev=200, x_scale="jac", bounds=(lo, hi))
    except Exception:
        return None
    A, x0, y0, ll1, ll2, l21, lb, c = r.x
    if not (A > 0 and abs(x0) < 2 and abs(y0) < 2):
        return None
    l11, l22 = np.exp(ll1), np.exp(ll2)
    L = np.array([[l11, 0], [l21, l22]])
    Q = L.T @ L          # q = |L d|^2 = d^T (L^T L) d
    beta = 1 + np.exp(lb)
    rms = float(np.sqrt(np.mean(r.fun ** 2)))
    return Q, beta, rms


def fit_frame_psf(img: np.ndarray, stars: Stars, max_stars: int = 80, order: int = 2) -> FramePSF | None:
    """img: background-subtracted luminance of one frame."""
    if len(stars) < 5:
        return None
    fw = np.median(stars.fwhm[: min(len(stars), 200)])
    half = int(np.clip(np.ceil(2.5 * fw), 5, 16))
    h, w = img.shape
    xy = stars.xy()
    # isolation: no other detected star within 2.5 * half
    from scipy.spatial import cKDTree
    tree = cKDTree(xy)
    nn = tree.query(xy, k=2)[0][:, 1] if len(xy) > 1 else np.full(len(xy), np.inf)
    ok = (~stars.saturated) & (stars.snr > 15) & (nn > 2.0 * half) \
        & (stars.x > half + 1) & (stars.x < w - half - 2) & (stars.y > half + 1) & (stars.y < h - half - 2)
    idx = np.nonzero(ok)[0]
    if idx.size < 5:
        return _moment_fallback(stars, (h, w))
    # spread over brightness: skip the very brightest (near-nonlinear) few
    idx = idx[min(3, idx.size // 10):][:max_stars]
    rows = []
    for i in idx:
        cx, cy = int(round(stars.x[i])), int(round(stars.y[i]))
        st = img[cy - half: cy + half + 1, cx - half: cx + half + 1]
        r = _fit_star(st, fw, stars.noise)
        if r is None:
            continue
        Q, beta, rms = r
        rows.append((stars.x[i], stars.y[i], Q[0, 0], Q[1, 1], Q[0, 1], beta, rms))
    if len(rows) < 5:
        return _moment_fallback(stars, (h, w))
    a = np.array(rows)
    # reject fits that converged to something other than a star (cosmic ray, blend, hot pixel)
    fw_row = np.array([np.sqrt(np.prod(moffat_fwhm(np.array([[r[2], r[4]], [r[4], r[3]]]), r[5]))) for r in a])
    med = np.median(fw_row)
    good = (fw_row > 0.6 * med) & (fw_row < 1.6 * med) & (a[:, 6] < 3 * np.median(a[:, 6]) + 1)
    a = a[good]
    if len(a) < 5:
        return _moment_fallback(stars, (h, w))
    beta = float(np.median(np.clip(a[:, 5], 1.2, 10)))
    psf = FramePSF(beta, 0, np.zeros((3, 1)), (h, w), len(a), 0.0, 0.0, float(np.median(a[:, 6])))
    uv = np.array([psf.uv(x, y) for x, y in a[:, :2]])
    use_order = order if len(a) >= 3 * n_poly_terms(order) else (1 if len(a) >= 9 else 0)
    T = np.stack([poly_terms(u, v, use_order) for u, v in uv])
    coeffs = []
    keep = np.ones(len(a), bool)
    for _ in range(2):
        coeffs = [np.linalg.lstsq(T[keep], a[keep, 2 + k], rcond=None)[0] for k in range(3)]
        pred = np.stack([T @ c for c in coeffs], axis=1)
        err = np.abs(pred - a[:, 2:5]).sum(1)
        keep = err < 3 * 1.4826 * np.median(err) + 1e-9
    psf.order = use_order
    psf.coeffs = np.array(coeffs)
    fws, ells = [], []
    for x, y in a[:, :2]:
        f1, f2 = moffat_fwhm(psf.Q(x, y), beta)
        fws.append(np.sqrt(f1 * f2))
        ells.append(1 - f2 / f1)
    psf.fwhm = float(np.median(fws))
    psf.ellipticity = float(np.median(ells))
    return psf


def _moment_fallback(stars: Stars, shape: tuple[int, int], beta: float = 3.0) -> FramePSF | None:
    """Round Moffat from second-moment widths when too few stars can be fitted (flagged: resid_rms nan).
    Aperture-truncated moments overestimate the FWHM somewhat; this is a fallback, not an estimate."""
    ok = (~stars.saturated) & (stars.snr > 10)
    if ok.sum() < 3:
        return None
    fw = float(np.median(stars.fwhm[ok][:100]))
    alpha = fw / (2 * np.sqrt(2 ** (1 / beta) - 1))
    q = 1 / alpha ** 2
    return FramePSF(beta, 0, np.array([[q], [q], [0.0]]), shape, 0, fw, 0.0, float("nan"))


def to_eigen(stamps: np.ndarray, field_uv: np.ndarray, n_modes: int = 3, order: int = 2) -> PSFModel:
    """Eigen-PSF (contract form) from PSF stamps sampled at field positions (u, v)."""
    n, s, _ = stamps.shape
    X = stamps.reshape(n, -1).astype(np.float64)
    mean = X.mean(0)
    u, sv, vt = np.linalg.svd(X - mean, full_matrices=False)
    k = min(n_modes - 1, vt.shape[0])
    modes = np.vstack([mean[None], vt[:k]])
    coef = (X - mean) @ vt[:k].T
    use_order = order if n >= n_poly_terms(order) * 2 else 0
    T = np.stack([poly_terms(uu, vv, use_order) for uu, vv in field_uv])
    c_rows = [np.r_[1.0, np.zeros(T.shape[1] - 1)]]  # the mean mode has unit weight everywhere
    for j in range(k):
        c_rows.append(np.linalg.lstsq(T, coef[:, j], rcond=None)[0])
    return PSFModel(modes.reshape(-1, s, s), np.array(c_rows), use_order)
