"""Regressions for defects found on a real OSC session (M1, 220 x 120 s), each checked against the
book's specification of the stage concerned."""

import numpy as np
import pytest
from scipy import fft as sfft

from meridian.coadd.proper import embed_psf
from meridian.contract.mask import MaskBit
from meridian.core.parallel import parallel_map
from meridian.denoise.starlet import sure_soft_threshold
from meridian.pipeline.stage34 import coadd_masks
from meridian.psf.empirical import fit_empirical_psf
from meridian.restore.deconv import restore, target_kernel


def _moffat(fwhm=3.4, beta=2.5, half=24):
    rM = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    p = (1 + (xx ** 2 + yy ** 2) / rM ** 2) ** -beta
    return (p / p.sum()).astype(np.float32)


def _blur(scene, psf):
    return sfft.irfft2(sfft.rfft2(scene) * sfft.rfft2(embed_psf(psf, scene.shape)), s=scene.shape)


def test_sure_threshold_is_chosen_on_large_arrays():
    """The risk comparison mixed normalized and unnormalized values, so on any real image (n > ~1000)
    the threshold stayed at 0 and chroma denoising did nothing."""
    rng = np.random.default_rng(0)
    tau, _ = sure_soft_threshold(rng.normal(0, 1, 1_000_000))
    assert tau > 2.5
    sparse = np.where(rng.random(1_000_000) < 0.05, rng.normal(0, 10, 1_000_000), 0) + rng.normal(0, 1, 1_000_000)
    tau, _ = sure_soft_threshold(sparse)
    assert 0.5 < tau < 3


def test_empirical_psf_recovers_wings_and_is_validated_on_held_out_stars():
    """Book §5.2: PSF from star stamps, non-negative and unit-sum, validated on held-out stars. A Moffat
    fit on real data had wings at half the measured level, which rings in restoration."""
    rng = np.random.default_rng(1)
    psf = _moffat()
    H, W = 600, 800
    scene = np.zeros((H, W))
    xs = rng.uniform(40, W - 40, 220)
    ys = rng.uniform(40, H - 40, 220)
    for x, y in zip(xs, ys):
        scene[int(y), int(x)] += 10 ** rng.uniform(4, 5.5)
    img = _blur(scene, psf) + rng.normal(0, 5, (H, W))
    emp = fit_empirical_psf(img.astype(np.float32), np.ones((H, W), bool), half=24)
    p = emp.at(W / 2, H / 2)
    assert p.min() >= 0 and abs(p.sum() - 1) < 1e-5
    assert abs(emp.fwhm_px - 3.4) < 0.5
    r = np.hypot(*np.mgrid[-24:25, -24:25])
    for rr in (2, 6, 10):
        ring = (r >= rr - 0.5) & (r < rr + 0.5)
        assert p[ring].mean() == pytest.approx(psf[ring].mean(), rel=0.25), rr
    assert emp.n_stars_heldout > 0 and emp.heldout_residual < 0.25


def test_no_trough_around_bright_stars_on_nebula():
    """Book §5.3: a multiplicative restoration carves troughs around bright stars; protecting them needs
    the stars fitted as point sources before deconvolution."""
    rng = np.random.default_rng(0)
    psf = _moffat()
    N = 256
    Y, X = np.mgrid[0:N, 0:N]
    scene = 300 * np.exp(-((X - 128) ** 2 + (Y - 128) ** 2) / (2 * 70 ** 2))
    stars = [(100, 100, 2e4), (150, 140, 2e5), (60, 190, 5e4)]
    for x, y, f in stars:
        scene[y, x] += f
    sd = 11.5
    obs = (_blur(scene, psf) + rng.normal(0, sd, (N, N))).astype(np.float32)
    var = np.full((N, N), sd ** 2, np.float32)
    res, _ = restore(obs, var, lambda a, b: psf, [0.5], np.ones((N, N), bool))
    r = res[0]
    assert r.flux_ratio == pytest.approx(1.0, abs=0.01)
    neb_T = _blur(scene - sum(np.where((X == x) & (Y == y), f, 0) for x, y, f in stars), target_kernel(psf, 0.5))
    for x, y, f in stars:
        ring = (np.hypot(X - x, Y - y) > 4) & (np.hypot(X - x, Y - y) < 9)
        # the restored image around the star is never far below the nebula it sits on
        assert np.min(r.image[ring] - neb_T[ring]) > -6 * sd, (x, y, f)


def test_restored_stars_keep_the_target_resolution():
    """eta is a resolution gain (book Fig. 5.3, 1-2): isolated stars come out at FWHM / g(eta), not as
    single pixels."""
    psf = _moffat()
    N = 128
    scene = np.zeros((N, N))
    scene[64, 64] = 1e5
    obs = _blur(scene, psf).astype(np.float32) + np.random.default_rng(3).normal(0, 1, (N, N)).astype(np.float32)
    res, _ = restore(obs, np.ones((N, N), np.float32), lambda a, b: psf, [0.0, 1.0], np.ones((N, N), bool))
    for r in res:
        s = r.image[40:89, 40:89]
        fwhm = 2 * np.sqrt((s >= 0.5 * s.max()).sum() / np.pi)
        assert fwhm == pytest.approx(3.4 / r.resolution_gain, rel=0.3), r.eta


def test_enclosed_edge_patches_are_data():
    """Coadds written before EDGE became geometric flag pixels around (near-)saturated cores as EDGE;
    treating them as no data rendered every bright star with a black ring."""
    m = np.zeros((100, 100), np.uint16)
    m[:, :3] = MaskBit.EDGE                       # a real edge: touches the border
    m[48:53, 48:53] = MaskBit.EDGE                # a hole around a star core
    m[50, 50] = MaskBit.SATURATED
    valid, filled, saturated = coadd_masks(m)
    assert not valid[:, :3].any()
    assert valid[48:53, 48:53].all()
    assert saturated[50, 50] and filled[50, 50]


_STATE = {}


def _set(v):
    _STATE["v"] = v


def _get(_):
    return _STATE.get("v")


def test_parallel_map_initializer_sets_worker_state():
    """Python 3.14 starts workers with forkserver: module globals set by the parent are not inherited,
    so per-worker state must come from an initializer."""
    _STATE.clear()
    assert parallel_map(_get, [1, 2, 3], 2, [], initializer=_set, initargs=(7,)) == [7, 7, 7]
