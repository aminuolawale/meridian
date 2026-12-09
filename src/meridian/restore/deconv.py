"""Luminance restoration (book §5.3-5.4, §8.2 Stage 3 step 2).

Data term: the Gaussian likelihood of the proper coadd, Eq. (5.9),
    -ln p(R | S) = 1/2 || R - P * S ||^2,   S >= 0.
Regularizer: the multiresolution support of Eq. (5.8), carried over to the Gaussian
objective. The iteration is the multiplicative ISRA form of method Gm (§5.4), with a
constant c added to data and model (least squares is unchanged by it), and the data
replaced, as in Eq. (5.8), by the model plus the *filtered* residual. The update acts on
U = S + c, the scene plus a pedestal kept inside the forward model (method Qb):

    r      = R - P*S
    r_bar  = c_J(r) + sum_j M_j w_j(r)              (coarse plane + significant details)
    U     <- U * P^T( max(0.05 P*U, P*U + r_bar) ) / P^T( P*U ),     S = U - c

M_j is |w_j| > k_sig sigma_j on the noise-normalized coadd, k_sig = 3.5, dilated by one
pixel; quiet sky has M_j = 0, so its noise is never fed back. S starts flat (S0 = mean),
keeps U positive (S >= -c), and K(eta) = round(12 + 128 eta^1.3) is the dial. c = 5 sigma_bg
(see sky_pedestal); its value is recorded. The delivered image is S convolved with a target
kernel T_eta, the PSF shrunk by the resolution gain g(eta) = 1 + eta (book Fig. 5.3 spans 1-2).

The image is processed in 512-px blocks with a 64-px halo, each with the PSF evaluated at
its centre (the gather approximation of Eq. 5.6). The forward residual z_res = (R - P*S)/sigma
is tested with Benjamini-Hochberg false-discovery control (§5.5); eta above a fixed policy
value is labelled 'fine detail not certified' because the residual cannot see structure
invented in the null space of the blur.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft, ndimage
from scipy import special
from scipy.signal import oaconvolve

from ..coadd.proper import embed_psf
from ..contract.mask import MaskBit
from ..denoise.starlet import noise_per_scale, starlet

PSF_MODEL_REL_ERR = 0.03    # relative PSF-model error folded into the residual test
ETA_CERTIFIED_MAX = 0.5     # policy (book §8.2): above this, fine detail is labelled not certified
K_SIG = 3.5                 # Eq. (5.7)
RATIO_FLOOR = 0.05          # epsilon_clip of Eq. (5.8)


def iterations_for(eta: float) -> int:
    return int(round(12 + 128 * eta ** 1.3))


REF_FWHM = 3.4
MIN_OUTPUT_FWHM_PX = 2.0     # Nyquist: a narrower delivered PSF is aliasing, not resolution


def _fwhm_px(psf: np.ndarray) -> float:
    return float(2 * np.sqrt((psf >= 0.5 * psf.max()).sum() / np.pi))


def resolution_gain(eta: float, psf_fwhm: float | None = None) -> float:
    """FWHM_obs / FWHM_out delivered at eta: 1 (no sharpening) to 2, the range of book Fig. 5.3, capped so
    that the delivered FWHM stays at or above MIN_OUTPUT_FWHM_PX."""
    g = 1.0 + float(eta)
    if psf_fwhm is not None:
        g = min(g, max(psf_fwhm / MIN_OUTPUT_FWHM_PX, 1.0))
    return g


def target_kernel(psf: np.ndarray, eta: float) -> np.ndarray:
    """T_eta(x) = P(g x): the measured PSF shrunk radially by the resolution gain g(eta), so restored
    stars keep the shape (core and halo) of real stars at the resolution eta asks for. Without a
    target, the iteration drives isolated stars to single pixels within a few dozen iterations.
    Integrated over each pixel (4x4 sub-samples), not point-sampled."""
    g = resolution_gain(eta, _fwhm_px(psf))
    h = psf.shape[0] // 2
    sub = 4
    o = (np.arange(sub) + 0.5) / sub - 0.5
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float64)
    t = np.zeros_like(yy)
    for dy in o:
        for dx in o:
            t += ndimage.map_coordinates(psf.astype(np.float64), [(yy + dy) * g + h, (xx + dx) * g + h],
                                         order=3, mode="constant")
    t = np.maximum(t, 0)
    return (t / t.sum()).astype(np.float32)


@dataclass
class RestoreResult:
    eta: float
    iterations: int
    image: np.ndarray            # restored scene S (background-subtracted, same units as the coadd)
    zres: np.ndarray
    chi2_nu: float
    fdr_discoveries: int         # in the background region: evidence of structure the data do not hold
    fdr_fraction: float
    certified: bool
    source_discoveries: int = 0  # around detected sources: under-fitting, the resolution eta did not reach
    source_fraction: float = 0.0
    pedestal_c: float = 0.0
    flux_ratio: float = 1.0      # sum(P*S) / sum(R) over the valid area
    stars: np.ndarray | None = None   # restored point-source layer (included in image); None if not split
    resolution_gain: float = 1.0      # FWHM_obs / FWHM_out of the delivered image
    interpolated: np.ndarray | None = None   # extended image interpolated (star-dominated or saturated)
    star_fit: object | None = None           # the fitted point sources (restore.stars.StarFit)
    star_notes: dict | None = None


def support_mask(y_norm: np.ndarray, J: int, k_sig: float = K_SIG) -> np.ndarray:
    """Eq. (5.7) on a noise-normalized image: (J, H, W) bool, each plane dilated by one pixel."""
    planes, _ = starlet(y_norm, J)
    sig = noise_per_scale(J)
    st = ndimage.generate_binary_structure(2, 2)
    return np.stack([ndimage.binary_dilation(np.abs(w) > k_sig * s, structure=st) for w, s in zip(planes, sig)])


def _filtered(r: np.ndarray, support: np.ndarray) -> np.ndarray:
    planes, coarse = starlet(r, support.shape[0])
    out = coarse
    for w, m in zip(planes, support):
        out = out + np.where(m, w, 0)
    return out


def _restore_block(y: np.ndarray, psf: np.ndarray, Ks: list[int], support: np.ndarray, c: float,
                   s0: float) -> dict[int, np.ndarray]:
    """One run to max(Ks), returning the iterate at each requested K (the dial is a stopping index)."""
    shape = y.shape
    ph = sfft.rfft2(embed_psf(psf, shape))

    def H(x):
        return sfft.irfft2(sfft.rfft2(x) * ph, s=shape)

    def Ht(x):
        return sfft.irfft2(sfft.rfft2(x) * np.conj(ph), s=shape)

    # The pedestal is kept inside the forward model (book §5.4, method Qb): the multiplicative update
    # acts on U = S + c >= 0, so the sky itself may go down to -c and positivity does not bias the
    # mean of noisy sky upward.
    U = np.full(shape, s0 + c, dtype=np.float64)
    snaps: dict[int, np.ndarray] = {}
    want = set(Ks)
    for it in range(1, max(Ks) + 1):
        model = H(U)                       # = P*S + c (unit-sum PSF)
        rbar = _filtered((y + c - model).astype(np.float32), support)
        num = Ht(np.maximum(RATIO_FLOOR * model, model + rbar))
        den = Ht(model)
        U = np.maximum(U * num / np.maximum(den, 1e-12 * c), 1e-9 * c)
        if it in want:
            snaps[it] = (U - c).astype(np.float32)
    return snaps


SAT_KEEP_SIGMA = 3.0
SAT_SMOOTH_SNR = 30.0        # saturated stars are kept as observed where their model exceeds this
PEDESTAL_SIGMA = 5.0        # c = 5 sigma_bg: S may reach -5 sigma, so negative noise excursions in the support can be fitted


def sky_pedestal(y: np.ndarray, var: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """(c, sigma_bg). Least squares and S >= 0 are unchanged by c (book §5.4, method Gm); c only has
    to keep the shifted data non-negative, and it sets the pace of the multiplicative iteration
    (the step on a pixel scales as signal / (signal + c)). The sky-equivalent pedestal
    sigma_bg^2 / a_eff of a deep stack is the sky of one exposure, ~2000 sigma_bg for 220 frames,
    at which the iteration barely moves, so the smallest safe value is used."""
    sig_bg = float(np.sqrt(np.median(var[valid])))
    return PEDESTAL_SIGMA * sig_bg, sig_bg


def bh_discoveries(z: np.ndarray, q: float = 0.05) -> int:
    p = special.erfc(np.abs(z.ravel()) / math.sqrt(2))
    p.sort()
    n = p.size
    below = p <= q * (np.arange(1, n + 1) / n)
    return int(np.nonzero(below)[0][-1] + 1) if below.any() else 0


def _fill(img: np.ndarray, bad: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Normalized convolution: replace bad pixels by a local average of the good ones."""
    if not bad.any():
        return img
    good = (~bad).astype(np.float32)
    num = ndimage.gaussian_filter(np.where(bad, 0, img), sigma)
    den = ndimage.gaussian_filter(good, sigma)
    return np.where(bad, num / np.maximum(den, 1e-6), img).astype(np.float32)


def restore(y: np.ndarray, var: np.ndarray, psf_at, etas: list[float], valid: np.ndarray,
            mask: np.ndarray | None = None, split_stars: bool = True,
            block: int = 512, halo: int = 64, J: int = 4, progress=None
            ) -> tuple[list[RestoreResult], np.ndarray]:
    """psf_at(x, y) -> unit-sum, non-negative PSF stamp at pixel (x, y). Returns results per eta and the
    support of the extended image."""
    from .stars import fit_stars, render_star_layer
    Hh, Ww = y.shape
    sd = np.sqrt(np.maximum(var, 1e-30)).astype(np.float32)
    y = np.where(valid, y, 0).astype(np.float32)
    mask = np.zeros(y.shape, np.uint16) if mask is None else mask
    c, sig_bg = sky_pedestal(y, var, valid)
    pc = psf_at(0.5 * Ww, 0.5 * Hh)
    psf_fwhm = float(2 * np.sqrt((pc >= 0.5 * pc.max()).sum() / np.pi))
    # pixel radii below were set for FWHM ~3.4 px; a Bayer-drizzled coadd at native resolution has
    # stars about twice as wide, and every radius, the block halo and the starlet depth scale with it
    k = max(1.0, psf_fwhm / REF_FWHM)
    J = J + int(round(math.log2(k)))
    halo = max(halo, 2 * (pc.shape[0] // 2) + 16)
    etas = sorted(etas)
    Ks = [iterations_for(e) for e in etas]
    star_fit, star_model = None, np.zeros_like(y)
    interpolated = np.zeros(y.shape, bool)
    sat_weight = np.zeros(y.shape, np.float32)
    sat_observed = np.zeros(y.shape, np.float32)
    ext = y
    if split_stars:
        star_fit, star_model = fit_stars(y, var, mask, valid, psf_at, psf_fwhm)
        if len(star_fit) == 0:
            star_fit = None
        else:
            ext = y - star_model
            # Where the star model exceeds sigma / PSF_MODEL_REL_ERR, a PSF error of that size is larger
            # than the noise: the extended image there is star residual, not sky, and restoring it turns
            # it into rings. Saturated cores hold a fill value, not a measurement. Both are interpolated
            # from the surrounding extended image and flagged.
            sat = ndimage.binary_dilation((mask & np.uint16(MaskBit.SATURATED)) != 0, iterations=int(round(2 * k)))
            star_dom = star_model > sd / PSF_MODEL_REL_ERR
            # Saturated stars: their halos (blooming, nonlinearity near saturation) differ from the PSF of
            # unsaturated stars by tens of per cent, so the region where they outshine the noise is kept
            # as observed (book §7.3: separate treatment of saturated cores) rather than restored.
            satfit = star_fit.subset(star_fit.saturated)
            unsat_model = star_model
            sat_region = np.zeros(y.shape, bool)
            if len(satfit):
                sat_model = render_star_layer(y.shape, satfit, np.array([1.0]), [pc])
                unsat_model = star_model - sat_model
                sat_region = sat_model > SAT_KEEP_SIGMA * sd
            interpolated = (sat | star_dom | sat_region) & valid
            ext = _fill(ext, interpolated, sigma=4.0 * k)
            # the saturated stars as observed, with a smooth edge
            sat_weight = np.clip(ndimage.gaussian_filter(sat_region.astype(np.float32), 2.0 * k) * 2, 0, 1)
            # Kept as observed, but not noisier than the restored image around it: below SAT_SMOOTH_SNR the
            # observed halo is blended toward a copy smoothed over half a FWHM (otherwise its raw per-pixel
            # noise shows as a speckled ring where the restored, regularized image takes over)
            y_s = ndimage.gaussian_filter(np.where(valid, y, 0), 0.5 * psf_fwhm)
            w_obs = np.clip(np.abs(y) / (SAT_SMOOTH_SNR * sd), 0, 1)
            y_obs = w_obs * y + (1 - w_obs) * y_s
            sat_observed = np.where(valid, y_obs - ext - unsat_model, 0) * sat_weight
    support = support_mask(ext / sd, J)
    s0 = max(float(np.mean(ext[valid])), sig_bg)
    outs = {e: np.zeros_like(y) for e in etas}
    nby, nbx = math.ceil(Hh / block), math.ceil(Ww / block)
    for by in range(nby):
        for bx in range(nbx):
            ys, xs = by * block, bx * block
            ye, xe = min(ys + block, Hh), min(xs + block, Ww)
            Y0, X0 = max(ys - halo, 0), max(xs - halo, 0)
            Y1, X1 = min(ye + halo, Hh), min(xe + halo, Ww)
            psf = psf_at(0.5 * (xs + xe), 0.5 * (ys + ye))
            # FFT convolution is circular: reflect-pad by more than the PSF radius so stars on one
            # edge of the image do not wrap onto the other
            P = psf.shape[0] // 2 + 8
            pw = ((P, P), (P, P))
            yb = np.pad(ext[Y0:Y1, X0:X1], pw, mode="reflect")
            sup = np.pad(support[:, Y0:Y1, X0:X1], ((0, 0),) + pw, mode="reflect")
            snaps = _restore_block(yb, psf, Ks, sup, c, s0)
            for e, K in zip(etas, Ks):
                cy, cx = slice(ys - Y0 + P, ye - Y0 + P), slice(xs - X0 + P, xe - X0 + P)
                outs[e][ys:ye, xs:xe] = snaps[K][cy, cx]
            if progress:
                progress(by * nbx + bx + 1, nby * nbx)
    star_layers: dict[float, np.ndarray | None] = {e: None for e in etas}
    notes = None
    if star_fit is not None:
        # point sources are delivered at the target resolution directly: a_s T_eta(x - x_s), where
        # T_eta is the PSF shrunk by the resolution gain (see target_kernel)
        unsat = star_fit.subset(~star_fit.saturated)
        satonly = star_fit.subset(star_fit.saturated)
        for e in etas:
            T = target_kernel(pc, e)
            # unsaturated stars sharp everywhere; saturated stars sharp only outside the region kept as observed
            sharp_u = render_star_layer(y.shape, unsat, np.array([1.0]), [T])
            sharp_s = render_star_layer(y.shape, satonly, np.array([1.0]), [T]) if len(satonly) else 0
            star_layers[e] = (sharp_u + sharp_s * (1 - sat_weight) + sat_observed).astype(np.float32)
        notes = dict(star_fit.notes)
        notes["extended_interpolated_fraction"] = round(float(interpolated[valid].mean()), 5)
        notes["psf_fwhm_px"] = round(psf_fwhm, 3)
    # forward model of every restored image, for the residual test: P*S_ext + sum_s a_s P(x - x_s)
    fwd = {}
    for e in etas:
        f = star_model.astype(np.float32).copy()
        for by in range(nby):
            for bx in range(nbx):
                ys, xs = by * block, bx * block
                ye, xe = min(ys + block, Hh), min(xs + block, Ww)
                Y0, X0 = max(ys - halo, 0), max(xs - halo, 0)
                Y1, X1 = min(ye + halo, Hh), min(xe + halo, Ww)
                psf = psf_at(0.5 * (xs + xe), 0.5 * (ys + ye))
                P = psf.shape[0] // 2 + 8
                xb = np.pad(outs[e][Y0:Y1, X0:X1], ((P, P), (P, P)), mode="reflect")
                hx = sfft.irfft2(sfft.rfft2(xb) * sfft.rfft2(embed_psf(psf, xb.shape)), s=xb.shape)
                f[ys:ye, xs:xe] += hx[ys - Y0 + P:ye - Y0 + P, xs - X0 + P:xe - X0 + P]
        fwd[e] = f
    # The test excludes a PSF-radius border of the image and of any coverage hole: there the blur
    # mixes in sky that was never observed, so the problem is unconstrained, not wrong.
    rad = pc.shape[0] // 2
    inner = np.zeros_like(valid)
    inner[rad:Hh - rad, rad:Ww - rad] = True
    tested = inner & ndimage.binary_erosion(valid, iterations=rad, border_value=0)
    # Early stopping (the eta dial) leaves bright sources under-converged: that is missing detail,
    # not invented detail, so it is reported separately. Certification tests the background, where
    # an over-fitting restoration would put structure that the data do not contain.
    src = ndimage.binary_dilation(support[1:].any(0) if support.shape[0] > 1 else support[0], iterations=rad)
    tested_bg, tested_src = tested & ~src, tested & src
    # deliver every image at the resolution its eta asks for: S convolved with T_eta
    sat_px = (mask & np.uint16(MaskBit.SATURATED)) != 0
    delivered, delivered_stars = {}, {}
    for e in etas:
        T = target_kernel(pc, e)
        delivered[e] = oaconvolve(outs[e], T, mode="same").astype(np.float32)
        delivered_stars[e] = star_layers[e]
        if star_layers[e] is not None:
            delivered[e] = delivered[e] + star_layers[e]
    tested &= ~ndimage.binary_dilation(sat_px, iterations=rad)
    tested_bg &= tested
    tested_src &= tested
    results = []
    for e, K in zip(etas, Ks):
        # model-error floor: a PSF known to a few per cent leaves residuals proportional to the signal
        # that are a property of the PSF model, not evidence against the restoration
        sd_eff = np.sqrt(sd ** 2 + (PSF_MODEL_REL_ERR * np.abs(fwd[e])) ** 2)
        z = np.where(valid, (y - fwd[e]) / sd_eff, 0).astype(np.float32)
        zt = z[tested]
        chi2 = float(np.mean(zt ** 2)) if zt.size else float("nan")
        zb, zs = z[tested_bg], z[tested_src]
        nd = bh_discoveries(zb) if zb.size else 0
        frac = nd / max(zb.size, 1)
        ns = bh_discoveries(zs) if zs.size else 0
        flux_ratio = float(fwd[e][tested].sum() / max(y[tested].sum(), 1e-30))
        results.append(RestoreResult(e, K, delivered[e], z, chi2, nd, frac,
                                     certified=(e <= ETA_CERTIFIED_MAX and frac < 1e-4),
                                     source_discoveries=ns, source_fraction=ns / max(zs.size, 1),
                                     pedestal_c=c, flux_ratio=flux_ratio, stars=delivered_stars[e],
                                     star_notes=notes, resolution_gain=resolution_gain(e, psf_fwhm),
                                     interpolated=interpolated, star_fit=star_fit))
    return results, support
