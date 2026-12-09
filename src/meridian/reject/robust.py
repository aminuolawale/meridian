"""Per-pixel robust rejection with substitution (book §3.3, §3.5).

Tukey biweight location by IRLS across frames, on flux-normalized samples. The
per-sample scale is the larger of the model noise and the empirical scatter
across frames at that pixel, so that star cores, whose values legitimately differ
with seeing, are not mistaken for outliers. Rejected samples are replaced by the
robust location (substitution) and do not count as coverage.
"""

from __future__ import annotations

import warnings

import numpy as np


def nanmedian0(V: np.ndarray) -> np.ndarray:
    """Median over axis 0 ignoring NaN, by one sort (NaN sorts last); NaN where a column has none.
    Same values as np.nanmedian(V, axis=0), several times faster on (frames, pixels) blocks."""
    Vs = np.sort(V, axis=0)
    n = np.isfinite(Vs).sum(0)
    lo = np.clip((n - 1) // 2, 0, None)
    hi = np.clip(n // 2, 0, None)
    a = np.take_along_axis(Vs, lo[None, :], 0)[0]
    b = np.take_along_axis(Vs, hi[None, :], 0)[0]
    return np.where(n > 0, 0.5 * (a + b), np.nan).astype(V.dtype)


def tukey_reject(V: np.ndarray, S: np.ndarray, k: float = 4.0, c: float = 4.685, iters: int = 5,
                 min_frames: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """V, S: (M, N) values and model sigmas, NaN where invalid. Returns (location (N,), rejected (M, N)).
    Works in the precision of V (float32 in Pass 2)."""
    valid = np.isfinite(V)
    nvalid = valid.sum(0)
    dt = V.dtype if np.issubdtype(V.dtype, np.floating) else np.float64
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = nanmedian0(V)
        if V.shape[0] < min_frames:
            return mu, np.zeros_like(valid)
        mad = dt.type(1.4826) * nanmedian0(np.abs(V - mu))
        s = np.where(valid, np.maximum(S.astype(dt, copy=False), mad[None, :]), np.inf).astype(dt, copy=False)
        s[~(np.isfinite(s) & (s > 0))] = np.inf
        Vz = np.where(valid, V, dt.type(0))
        inv_cs = 1 / (dt.type(c) * s)
        inv_s2 = 1 / (s * s)
        for _ in range(iters):
            u = (Vz - mu) * inv_cs
            u *= u
            np.subtract(1, u, out=u)
            np.clip(u, 0, None, out=u)          # (1 - u^2) where |u| < 1, else 0
            u *= u
            u *= inv_s2
            u[~valid] = 0
            sw = u.sum(0)
            mu = np.where(sw > 0, (u * Vz).sum(0) / np.where(sw > 0, sw, 1), mu).astype(dt, copy=False)
        rej = valid & (np.abs(Vz - mu) > dt.type(k) * s)
    rej[:, nvalid < min_frames] = False
    return mu, rej
