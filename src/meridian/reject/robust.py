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


def tukey_reject(V: np.ndarray, S: np.ndarray, k: float = 4.0, c: float = 4.685, iters: int = 5,
                 min_frames: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """V, S: (M, N) values and model sigmas, NaN where invalid. Returns (location (N,), rejected (M, N))."""
    valid = np.isfinite(V)
    nvalid = valid.sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmedian(V, axis=0)
        if V.shape[0] < min_frames:
            return mu, np.zeros_like(valid)
        mad = 1.4826 * np.nanmedian(np.abs(V - mu), axis=0)
        s = np.where(valid, np.maximum(S, mad[None, :]), np.inf)
        s = np.where(np.isfinite(s) & (s > 0), s, np.inf)
        Vz = np.where(valid, V, 0.0)
        for _ in range(iters):
            u = (Vz - mu) / (c * s)
            w = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0) / (s * s)
            w = np.where(valid, w, 0.0)
            sw = w.sum(0)
            mu = np.where(sw > 0, (w * Vz).sum(0) / np.where(sw > 0, sw, 1), mu)
        rej = valid & (np.abs(Vz - mu) > k * s)
    rej[:, nvalid < min_frames] = False
    return mu, rej
