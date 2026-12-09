"""Regression tests for the fixes found by the benchmark (bench/PLAN.md, P1-P3 and P5)."""

import numpy as np

from meridian.pipeline.run import _stack_surface, emission_mask
from meridian.pipeline.stage34 import chroma_map
from meridian.reject.robust import nanmedian0, tukey_reject


def _scene(seed=0, H=256, W=320, sigma=1.0):
    """Plane + bowl sky, one wide faint nebula, many faint stars (positive skew), white noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    sky = 50 + 0.05 * (xx - W / 2) + 0.03 * (yy - H / 2) + 2e-4 * ((xx - W / 2) ** 2 + (yy - H / 2) ** 2)
    neb = 3.0 * sigma * np.exp(-((xx - 0.4 * W) ** 2 + (yy - 0.5 * H) ** 2) / (2 * 30.0 ** 2))
    stars = np.zeros((H, W))
    for _ in range(400):
        x, y, f = rng.uniform(0, W), rng.uniform(0, H), 3 * sigma * rng.pareto(1.5) + sigma
        stars += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2)) / (2 * np.pi * 1.5 ** 2) * 10
    img = sky + neb + stars + rng.normal(0, sigma, (H, W))
    return img.astype(np.float32), neb, stars, sky


def test_stack_surface_keeps_faint_nebula_and_zero_level():
    """Book §4.1-4.2: the surface must not eat a faint nebula, and blank sky must sit at zero although
    unresolved stars skew the block medians up (baseline: -0.15 to -0.2 sigma, nebula -4 to -11 %)."""
    sig = 1.0
    img, neb, stars, sky = _scene(sigma=sig)
    var = np.full(img.shape, sig ** 2, np.float32)
    valid = np.ones(img.shape, bool)
    surf, fit = _stack_surface(img, var, valid, max_degree=2)
    res = img - surf
    blank = (neb < 0.05 * sig) & (stars < 0.02 * sig)
    assert abs(float(np.median(res[blank]))) < 0.08 * sig
    lsb = (neb > 1 * sig) & (stars < 0.1 * sig)
    bias = float((res[lsb] - neb[lsb]).sum() / neb[lsb].sum())
    assert abs(bias) < 0.08, bias
    # the noise ratio is measured against VAR: here VAR is exact
    assert 0.95 < fit.noise_ratio < 1.05


def test_emission_mask_never_takes_the_whole_field():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 1, (200, 200)).astype(np.float32) + 5.0 * np.linspace(0, 1, 200)[None, :]
    m = emission_mask(r, 1.0, np.ones(r.shape, bool))
    assert m.mean() <= 0.35 + 1e-9


def test_chroma_is_unbiased_on_faint_emission():
    """Book §7.3: linear colour ratios are preserved. A red nebula at 1-5 sigma per pixel keeps R/L
    (baseline: (c + 2 sigma) / (L + 2 sigma) took a quarter of R away)."""
    rng = np.random.default_rng(2)
    H = W = 256
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    sigma = 1.0
    base = 4.0 * sigma * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 40.0 ** 2))
    true = {"R": 1.6, "G": 0.6, "B": 0.8}                 # mean 1: L = base
    chans = {c: (base * k + rng.normal(0, sigma, (H, W))).astype(np.float32) for c, k in true.items()}
    L = sum(chans.values()) / 3
    ch = chroma_map(chans, L, sigma / np.sqrt(3), fwhm=3.4)
    faint = (base > 1 * sigma) & (base < 3 * sigma)
    for c, k in true.items():
        got = float(np.median(ch[c][faint]))
        assert abs(got / k - 1) < 0.05, (c, got, k)
    blank = base < 1e-3
    for c in true:
        assert abs(float(np.median(ch[c][blank])) - 1) < 0.05     # noise is not coloured


def test_sort_median_and_float32_rejection():
    rng = np.random.default_rng(3)
    V = rng.normal(10, 1, (30, 4000)).astype(np.float32)
    V[rng.random(V.shape) < 0.2] = np.nan
    V[:, :5] = np.nan
    V[3, 100:200] = 1e4                                    # cosmic rays
    med = nanmedian0(V)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.allclose(med, np.nanmedian(V, axis=0), equal_nan=True)
    S = np.full(V.shape, 1.0, np.float32)
    mu, rej = tukey_reject(V, S)
    assert mu.dtype == np.float32
    assert rej[3, 100:200].all()
    assert rej.sum() < 0.002 * np.isfinite(V).sum() + 100


def test_empirical_psf_ignores_a_small_sky_offset():
    """A stack zero 0.15 sigma off must not become PSF wing (M1: a +0.1 sigma level moved 1.5 % of the
    encircled energy into the wings, and the restoration drew dark rings round bright stars)."""
    from meridian.psf.empirical import fit_empirical_psf
    rng = np.random.default_rng(5)
    H = W = 900
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    img = np.zeros((H, W))
    fwhm, beta = 3.4, 3.0
    alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    for y in range(40, H - 40, 70):
        for x in range(40, W - 40, 70):
            cx, cy = x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5)
            f = 10 ** rng.uniform(4, 5)
            sl = (slice(y - 30, y + 31), slice(x - 30, x + 31))
            r2 = (xx[sl] - cx) ** 2 + (yy[sl] - cy) ** 2
            img[sl] += f * (beta - 1) / (np.pi * alpha ** 2) * (1 + r2 / alpha ** 2) ** -beta
    sigma = 5.0
    img = (img + rng.normal(0, sigma, img.shape)).astype(np.float32)
    valid = np.ones(img.shape, bool)
    ee = []
    for off in (0.0, 0.15 * sigma):
        e = fit_empirical_psf(img + np.float32(off), valid)
        ee.append(e.diagnostics["encircled_energy"]["16"])
    assert abs(ee[1] - ee[0]) < 0.003, ee
