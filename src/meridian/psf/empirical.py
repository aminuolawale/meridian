"""Empirical eigen-PSF from star stamps on the coadd (book §5.2, Eq. 5.5; Table 8.1 'PSF').

P(x; u, v) = sum_j a_j(u, v) psi_j(x): psi_1 is the robust mean stamp of isolated,
unsaturated stars (a_1 = 1 everywhere), psi_2.. are principal components of the
stamps' departures from it, with low-degree polynomial amplitudes over the field.

The three caveats of §5.2 are handled as follows:
  1. a reconstructed PSF is projected onto non-negative, unit-sum kernels before use
     (`EmpiricalPSF.at`);
  2. the gather approximation of Eq. (5.6) is used per restoration block (the PSF is
     evaluated at each block centre); its error is not bounded here;
  3. the model is validated on stars held out of the fit: the number of modes is the
     one that predicts held-out stamps best, and the held-out residual is reported.

A parametric (Moffat) model is not used for restoration: on real coadds its wings were
half the measured ones at 8-12 px, and a PSF wrong by a few per cent leaves rings of
that size around every bright star (book §7.3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..contract.psf import PSFModel, n_poly_terms, poly_terms
from ..detect.stars import detect_stars


class PSFFitError(RuntimeError):
    pass


@dataclass
class EmpiricalPSF:
    model: PSFModel
    shape: tuple[int, int]              # (H, W) of the image the field coordinates refer to
    fwhm_px: float
    n_stars_fit: int
    n_stars_heldout: int
    heldout_residual: float             # median sum|stamp - aP| / sum(stamp) within 3 FWHM, bright held-out stars
    heldout_residual_mean_psf: float    # same with the single mean stamp (K = 1), for comparison
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def uv(self, x: float, y: float) -> tuple[float, float]:
        H, W = self.shape
        return 2 * x / max(W - 1, 1) - 1, 2 * y / max(H - 1, 1) - 1

    def at(self, x: float, y: float) -> np.ndarray:
        """Unit-sum, non-negative PSF stamp at image position (x, y)."""
        p = self.model.evaluate(*self.uv(x, y)).astype(np.float64)
        p = np.maximum(p, 0)
        s = p.sum()
        if not np.isfinite(s) or s <= 0:
            p = np.maximum(self.model.stamps[0].astype(np.float64), 0)
            s = p.sum()
        return (p / s).astype(np.float32)


def _radial_profile(stamp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = stamp.shape[0] // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    r = np.hypot(xx, yy)
    rb = np.round(r).astype(int)
    prof = ndimage.mean(stamp, labels=rb, index=np.arange(rb.max() + 1))
    return r, np.asarray(prof)


def _fwhm(stamp: np.ndarray) -> float:
    return float(2 * np.sqrt((stamp >= 0.5 * stamp.max()).sum() / np.pi))


# Radii below were set on a coadd with FWHM ~3.4 px and scale with the FWHM above that (a Bayer-drizzled
# coadd at native resolution has stars twice as wide in pixels).
REF_FWHM = 3.4
NORM_RADIUS = 12.0   # stamps are normalized by the flux inside this radius: the full-stamp sum is noise-dominated
HALF_REF = 24        # stamp half-size


def _cut_stamps(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, half: int,
                norm_radius: float = NORM_RADIUS) -> np.ndarray:
    """Sub-pixel centred stamps (cubic interpolation), normalized by the flux within NORM_RADIUS.
    No per-stamp background is removed (a per-stamp ring estimate has noise comparable to the wings
    themselves at 10-15 px); the caller removes one sky offset common to all stamps."""
    off = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(off, off, indexing="ij")
    ap = np.hypot(xx, yy) <= min(norm_radius, half)
    out = []
    for x, y in zip(xs, ys):
        s = ndimage.map_coordinates(img, [yy + y, xx + x], order=3, mode="nearest")
        out.append(s / s[ap].sum())
    return np.array(out)


def _recentre(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, half: int = 4,
              k: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """First-moment centroid inside a small window around the detection, twice (k: FWHM / REF_FWHM)."""
    half = int(round(half * k))
    off = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(off, off, indexing="ij")
    w = np.exp(-0.5 * (xx ** 2 + yy ** 2) / (1.5 * k) ** 2)
    for _ in range(2):
        nx, ny = [], []
        for x, y in zip(xs, ys):
            s = ndimage.map_coordinates(img, [yy + y, xx + x], order=1, mode="nearest")
            s = np.clip(s - np.median(s), 0, None) * w
            t = s.sum()
            nx.append(x + (s * xx).sum() / t if t > 0 else x)
            ny.append(y + (s * yy).sum() / t if t > 0 else y)
        xs, ys = np.array(nx), np.array(ny)
    return xs, ys


TAIL_FIT_MAX_PX = 15      # the weighted wing profile is reliable to about here; beyond, neighbours dominate


def _power_law_tail(prof: np.ndarray, fwhm: float) -> np.ndarray:
    """Replace the profile beyond TAIL_FIT_MAX_PX by a power law fitted between 2.5 FWHM and there.
    Past ~15 px the weighted profile levels off at the level of neighbours and nebula instead of
    falling, which would add a few per cent of spurious flux to every star."""
    r = np.arange(prof.size, dtype=np.float64)
    r0, r1 = 2.5 * fwhm, min(TAIL_FIT_MAX_PX * max(1.0, fwhm / REF_FWHM), prof.size - 2)
    sel = (r >= r0) & (r <= r1) & (prof > 0)
    if sel.sum() < 4:
        return prof
    b, a = np.polyfit(np.log(r[sel]), np.log(prof[sel]), 1)
    b = min(b, -2.0)                      # a finite-flux halo falls faster than r^-2
    out = prof.copy()
    far = r > r1
    out[far] = np.exp(a) * r[far] ** b
    return out


def _smooth_wings(mean: np.ndarray, fwhm: float, wing_profile: np.ndarray | None = None) -> np.ndarray:
    """Beyond ~3 FWHM the per-pixel median is noise-dominated: replace it by an azimuthal profile,
    blended smoothly, so wings are smooth and non-negative. wing_profile, if given, is a radial
    profile measured with brightness weighting (bright stars define the faint wings)."""
    r, prof = _radial_profile(mean)
    if wing_profile is not None:
        prof = wing_profile
    radial = np.interp(r, np.arange(prof.size), np.maximum(prof, 0))
    r0, r1 = 2.5 * fwhm, 3.5 * fwhm
    t = np.clip((r - r0) / max(r1 - r0, 1e-6), 0, 1)
    out = (1 - t) * mean + t * radial
    # circular cosine taper to zero at the stamp radius: a square cut of a non-zero halo leaves a
    # square step around every bright star once the star is subtracted
    h = mean.shape[0] // 2
    edge = np.clip((h - r) / (6.0 * max(1.0, fwhm / REF_FWHM)), 0, 1)
    return out * (0.5 - 0.5 * np.cos(np.pi * edge))


def fit_empirical_psf(img: np.ndarray, valid: np.ndarray, mask: np.ndarray | None = None,
                      half: int | None = None, max_modes: int = 5, order: int = 2, max_stars: int = 400,
                      min_stars: int = 12, seed: int = 0) -> EmpiricalPSF:
    """img: background-subtracted linear image (the luminance that will be restored)."""
    H, W = img.shape
    work = np.where(valid, img, 0).astype(np.float32)
    sat = None if mask is None else ((mask & 1) != 0)
    st = detect_stars(work, sat_mask=sat, k_sigma=5.0, max_stars=4000)
    if len(st) < min_stars:
        raise PSFFitError(f"only {len(st)} stars detected")
    good = ~st.saturated & (st.snr > 20)
    k = max(1.0, float(np.median(st.fwhm[good] if good.sum() >= 5 else st.fwhm)) / REF_FWHM)
    if half is None:
        half = int(round(HALF_REF * k))
    xy = st.xy()
    tree = cKDTree(xy)
    # isolation: no other detection brighter than 1% of the star within the stamp radius
    iso = np.ones(len(st), bool)
    for i, nb in enumerate(tree.query_ball_point(xy, r=half)):
        for j in nb:
            if j != i and st.flux[j] > 0.01 * st.flux[i]:
                iso[i] = False
                break
    inside = (st.x > half + 2) & (st.x < W - half - 3) & (st.y > half + 2) & (st.y < H - half - 3)
    cand = np.nonzero(iso & inside & ~st.saturated & (st.snr > 50))[0]
    # stamps fully valid and free of any masked pixel
    bad = ~valid if mask is None else (~valid | ((mask & 0x0001) != 0) | ((mask & 0x0200) != 0))
    bad = ndimage.binary_dilation(bad, iterations=2)
    cand = [i for i in cand if not bad[int(st.y[i]) - half:int(st.y[i]) + half + 1,
                                       int(st.x[i]) - half:int(st.x[i]) + half + 1].any()]
    cand = np.array(cand[:max_stars], int)
    # not sitting on bright extended emission: the outer ring must be close to the sky level
    if cand.size:
        xs, ys = _recentre(work, st.x[cand], st.y[cand], k=k)
        off = np.arange(-half, half + 1)
        yy, xx = np.meshgrid(off, off, indexing="ij")
        ring = np.hypot(xx, yy) >= half - 2
        lvl = np.array([np.median(work[int(round(y)) + yy[ring], int(round(x)) + xx[ring]]) for x, y in zip(xs, ys)])
        # One sky offset for every stamp: the median outer-ring level over all candidates. The stack's
        # zero is set from the sky between stars to a fraction of a sigma, and the remainder, summed over
        # a stamp of (2 half + 1)^2 pixels, became PSF wing: on M1 a +0.1 sigma level moved 1.5 % of the
        # encircled energy into the wings, and the restoration drew dark rings around one bright star in
        # five. Averaged over hundreds of stars this estimate has no noise to speak of, and the halo at
        # the stamp edge (encircled energy 0.9997 at 32 px) is below a hundredth of a count per pixel.
        sky0 = float(np.median(lvl[np.abs(lvl) < 3 * st.noise])) if (np.abs(lvl) < 3 * st.noise).sum() >= min_stars else 0.0
        sky_ok = np.abs(lvl - sky0) < 3 * st.noise
        cand, xs, ys = cand[sky_ok], xs[sky_ok], ys[sky_ok]
    else:
        sky0 = 0.0
    if cand.size < min_stars:
        raise PSFFitError(f"only {cand.size} isolated unsaturated stars with SNR > 50 on clean sky")
    stamps = _cut_stamps(work - np.float32(sky0), xs, ys, half, NORM_RADIUS * k)
    uv = np.column_stack([2 * xs / max(W - 1, 1) - 1, 2 * ys / max(H - 1, 1) - 1])
    flux = st.flux[cand]
    # hold out every third star (in brightness order) for validation
    held = np.zeros(cand.size, bool)
    held[1::3] = True
    fit, test = ~held, held

    def build(sel: np.ndarray, K: int) -> PSFModel:
        X = stamps[sel].reshape(sel.sum(), -1)
        mean = np.median(X, axis=0).reshape(2 * half + 1, -1)
        fw = _fwhm(mean)
        # wings: SNR^2-weighted mean of the stamps' azimuthal profiles. The median is noise-limited
        # beyond ~10 px, and a per-stamp outer-ring background estimate is as noisy as the wings; the
        # stamps carry only the one common sky offset removed above.
        wts = np.clip(st.snr[cand][sel], 0, None) ** 2
        profs = np.array([_radial_profile(x.reshape(mean.shape))[1] for x in X])
        wing = (profs * wts[:, None]).sum(0) / wts.sum()
        wing = _power_law_tail(wing, fw)
        mean = _smooth_wings(mean, fw, wing)
        mean = np.maximum(mean, 0)
        mean /= mean.sum()
        modes = [mean]
        use_order = order if sel.sum() >= 3 * n_poly_terms(order) else (1 if sel.sum() >= 9 else 0)
        rows = [np.r_[1.0, np.zeros(n_poly_terms(use_order) - 1)]]
        if K > 1:
            D = X - mean.ravel()[None]
            # weight by star SNR so faint, noisy stamps do not define the modes
            w = np.sqrt(np.clip(st.snr[cand][sel], 0, 1000))[:, None]
            _, _, vt = np.linalg.svd(D * w / w.mean(), full_matrices=False)
            r = np.hypot(*np.mgrid[-half:half + 1, -half:half + 1])
            taper = np.clip((3.5 * fw - r) / max(fw, 1e-6), 0, 1).ravel()   # modes vanish in the wings
            T = np.stack([poly_terms(u, v, use_order) for u, v in uv[sel]])
            for j in range(min(K - 1, vt.shape[0])):
                psi = vt[j] * taper
                a = D @ psi / max(psi @ psi, 1e-30)
                coef = np.linalg.lstsq(T, a, rcond=None)[0]
                modes.append(psi.reshape(mean.shape))
                rows.append(coef)
        return PSFModel(np.array(modes), np.array(rows), use_order)

    rr = np.hypot(*np.mgrid[-half:half + 1, -half:half + 1])
    core = rr <= 3.0 * float(np.median(st.fwhm[cand]))
    snr_test = st.snr[cand][test]
    bright_test = snr_test >= np.median(snr_test)      # the faint half is noise-limited at every K

    def heldout_error(m: PSFModel) -> float:
        """Median over bright held-out stars of sum|stamp - a P| / sum(stamp) within 3 FWHM, the
        amplitude a fitted by least squares (what restoration and star separation will do)."""
        errs = []
        for s, (u, v) in zip(stamps[test][bright_test], uv[test][bright_test]):
            p = np.maximum(m.evaluate(u, v), 0)
            a = (p[core] * s[core]).sum() / max((p[core] ** 2).sum(), 1e-30)
            errs.append(np.abs(s[core] - a * p[core]).sum() / max(s[core].sum(), 1e-30))
        return float(np.median(errs))

    scores = {}
    models = {}
    for K in range(1, max_modes + 1):
        if fit.sum() < 2 * K + 4:
            break
        models[K] = build(fit, K)
        scores[K] = heldout_error(models[K])
    # smallest K within 2% of the best held-out error: extra modes must earn their place
    best = min(scores.values())
    K = min(k for k, v in scores.items() if v <= best * 1.02)
    final = build(np.ones(cand.size, bool), K)
    mean_stamp = final.stamps[0]
    r, prof = _radial_profile(mean_stamp)
    diag = {"n_modes": K, "heldout_error_by_modes": {k: round(v, 4) for k, v in scores.items()},
            "stamp_half_px": half, "poly_order": final.order,
            "encircled_energy": {str(rr): round(float(mean_stamp[r <= rr].sum()), 4) for rr in (2, 4, 8, 16, 32)},
            "median_star_flux": float(np.median(flux)), "stamp_sky_offset": round(sky0, 4)}
    return EmpiricalPSF(final, (H, W), _fwhm(mean_stamp), int(fit.sum()), int(test.sum()),
                        scores[K], scores[1], diag)
