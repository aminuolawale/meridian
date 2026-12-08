"""Unit checks of individual image-processing stages against known answers."""

import numpy as np
from scipy import ndimage

from meridian.coadd.proper import ProperCoadd
from meridian.detect.stars import pixel_noise
from meridian.restore.deconv import restore


def _gauss_psf(sigma=1.5, half=16):
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    p = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return p / p.sum()


def test_pixel_noise_ignores_smooth_structure():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:300, 0:400]
    structure = 500 * np.exp(-((xx - 200) ** 2 + (yy - 150) ** 2) / (2 * 40 ** 2)) + 0.5 * xx
    noisy = structure + rng.normal(0, 10, structure.shape)
    assert abs(pixel_noise(noisy) / 10 - 1) < 0.05


def test_proper_coadd_whitens_spline_resampled_noise():
    rng = np.random.default_rng(1)
    T = 256
    psf = _gauss_psf()
    pc = ProperCoadd((T, T))
    Y, X = np.mgrid[0:T, 0:T].astype(float)
    for _ in range(10):
        n = rng.normal(0, 1, (T + 20, T + 20))
        d = rng.uniform(-0.5, 0.5, 2)
        v = ndimage.map_coordinates(n, [Y + 10 + d[0], X + 10 + d[1]], order=3, mode="nearest")
        pc.add(v, psf, 1.0, 1.0, True)
    img, _, FR = pc.result()
    z = (img * FR)[16:-16, 16:-16]
    assert abs(z.std() - 1) < 0.05
    assert abs((z[:, 1:] * z[:, :-1]).mean() / z.var()) < 0.05


def test_restoration_of_pure_noise_is_certified_at_low_eta():
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1, (200, 260)).astype(np.float32)
    var = np.ones_like(y)
    psf = _gauss_psf()
    results, _ = restore(y, var, lambda x, yy: psf, [0.3], np.ones(y.shape, bool))
    assert results[0].fdr_discoveries == 0 and results[0].certified


def test_restoration_does_not_wrap_stars_across_the_edge():
    y = np.zeros((128, 128), np.float32)
    psf = _gauss_psf(1.5, 8)
    y[128 - 17:128, 64 - 8:64 + 9] += 5000 * psf   # bright star touching the bottom edge
    rng = np.random.default_rng(3)
    y += rng.normal(0, 1, y.shape).astype(np.float32)
    results, _ = restore(y, np.ones_like(y), lambda x, yy: psf, [0.5], np.ones(y.shape, bool))
    top = results[0].image[:8, 50:80]
    assert np.abs(top).max() < 6     # no ghost of the star at the opposite edge
