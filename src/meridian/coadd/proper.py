"""Zackay-Ofek proper coaddition (book §3.4, Eq. 3.8), with the resampling noise PSD carried along.

For frames x_m = F_m (P_m * s) + n_m with noise PSD sigma_m^2 N_m(k):

    R^(k) = sum_m F_m conj(P^_m) x^_m / (sigma_m^2 N_m)  /  sqrt( sum_m F_m^2 |P^_m|^2 / (sigma_m^2 N_m) )

R has white noise of unit variance; a point source of flux f appears with total flux
f * F_R, F_R = sqrt(sum F_m^2 / sigma_m^2), and PSF P^_R = sqrt(...)/F_R. We return
R / F_R, so fluxes are in the units of the flux-reference frame and the per-pixel
noise of blank sky is 1 / F_R (for full coverage).

Cubic-spline resampling smooths the signal by S(k) and colours the noise by N(k);
both are averaged over sub-pixel phase and included. Frames that need no
resampling (the reference) have S = N = 1.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import fft as sfft


def _bspline3(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    return np.where(ax < 1, 2 / 3 - ax ** 2 + ax ** 3 / 2, np.where(ax < 2, (2 - ax) ** 3 / 6, 0.0))


@lru_cache(maxsize=16)
def spline_transfer_1d(n: int, real: bool) -> tuple[np.ndarray, np.ndarray]:
    """(S, N): mean |H| and mean |H|^2 over sub-pixel phase for cubic-spline interpolation."""
    f = np.fft.rfftfreq(n) if real else np.fft.fftfreq(n)
    taps = np.arange(-3, 4)
    B0 = (4 + 2 * np.cos(2 * np.pi * f)) / 6
    deltas = (np.arange(16) + 0.5) / 16
    Hs = []
    for d in deltas:
        num = (_bspline3(taps[None, :] + d) * np.exp(-2j * np.pi * f[:, None] * taps[None, :])).sum(1)
        Hs.append(np.abs(num / B0))
    Hs = np.array(Hs)
    return Hs.mean(0), (Hs ** 2).mean(0)


def interp_transfer_2d(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    sy, ny = spline_transfer_1d(shape[0], False)
    sx, nx = spline_transfer_1d(shape[1], True)
    return (sy[:, None] * sx[None, :]).astype(np.float32), (ny[:, None] * nx[None, :]).astype(np.float32)


def embed_psf(stamp: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Place a centred odd-size stamp so its centre sits at pixel (0, 0) (FFT convention)."""
    out = np.zeros(shape, dtype=np.float32)
    h = stamp.shape[0] // 2
    out[: 2 * h + 1, : 2 * h + 1] = stamp
    return np.roll(out, (-h, -h), axis=(0, 1))


class ProperCoadd:
    """Accumulates frames one at a time so memory holds only the running sums."""

    def __init__(self, shape: tuple[int, int]):
        self.shape = shape
        self.S, self.N = interp_transfer_2d(shape)
        kshape = (shape[0], shape[1] // 2 + 1)
        self.num = np.zeros(kshape, dtype=np.complex128)
        # Null coadd: the same linear combination with a random sign per frame. Signal cancels to
        # O(1/sqrt(M)) while the noise keeps its exact statistics, so its whiteness and variance can
        # be tested on real data (book metric 6) without sky structure contaminating the test.
        self.num_null = np.zeros(kshape, dtype=np.complex128)
        self.den2 = np.zeros(kshape, dtype=np.float64)
        self.FR2 = 0.0
        self.n = 0

    def add(self, x: np.ndarray, psf_stamp: np.ndarray, F: float, sigma: float, resampled: bool,
            sign: float = 1.0) -> None:
        xh = sfft.rfft2(x.astype(np.float32))
        ph = sfft.rfft2(embed_psf(psf_stamp, self.shape))
        if resampled:
            ph = ph * self.S
            N = self.N
        else:
            N = 1.0
        a = F / sigma ** 2
        term = a * np.conj(ph) * xh / N
        self.num += term
        self.num_null += sign * term
        self.den2 += (F * F / sigma ** 2) * (np.abs(ph) ** 2) / N
        self.FR2 += F * F / sigma ** 2
        self.n += 1

    def result(self, psf_half: int = 16) -> tuple[np.ndarray, np.ndarray, float]:
        """(image in reference flux units, coadd PSF stamp (2h+1)^2, F_R)."""
        den = np.sqrt(np.maximum(self.den2, 1e-300))
        FR = float(np.sqrt(self.FR2))
        img = sfft.irfft2(self.num / den, s=self.shape) / FR
        psf = sfft.irfft2(den / FR, s=self.shape)
        psf = np.roll(psf, (psf_half, psf_half), axis=(0, 1))[: 2 * psf_half + 1, : 2 * psf_half + 1]
        psf = psf / psf.sum()
        return img.astype(np.float32), psf.astype(np.float32), FR

    def null_image(self) -> np.ndarray:
        den = np.sqrt(np.maximum(self.den2, 1e-300))
        return (sfft.irfft2(self.num_null / den, s=self.shape) / np.sqrt(self.FR2)).astype(np.float32)
