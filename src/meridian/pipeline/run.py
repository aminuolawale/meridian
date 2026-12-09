"""End-to-end run: raw folder -> linear coadd, eta-indexed science cubes, display masters,
and a provenance record (DESIGN §6, §12)."""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
from astropy.io import fits
from scipy import ndimage
from astropy.wcs import WCS
from astropy.wcs.utils import fit_wcs_from_points
from astropy.coordinates import SkyCoord
import astropy.units as u

from .. import __version__
from ..background.model import fit_surface
from ..contract import EvidenceLevel, GateAction, GateDecision, LedgerEntry, MaskBit, NoiseModel, Record
from ..core.context import RunContext
from ..ingest.session import scan
from ..psf.moffat import to_eigen
from .pass1 import BLOCK, GATES, GlobalModel, block_medians, run_pass1
from .pass2 import CoaddProduct, run_pass2
from .stage34 import finish

L = EvidenceLevel


def available_memory_bytes() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 8 << 30


@dataclass
class RunOptions:
    input: str
    out: str
    etas: list[float] = field(default_factory=lambda: [0.3, 0.5, 0.8])
    seed: int = 0
    workers: int = max(1, os.cpu_count() or 1)
    mem_bytes: int = 0                 # 0: half of the available memory
    star_split: bool = True
    exclude: list[str] = field(default_factory=list)
    keep_work: bool = False
    drizzle: bool = True               # OSC: Bayer-lattice drizzle at native resolution when dithering allows
    coadd_only: bool = False           # stop after coadd_linear.fits: no science cubes or display masters


class Reporter:
    def __init__(self, progress: Callable[[str], None]):
        self.progress = progress
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        self.progress(f"[{time.time() - self.t0:7.1f}s] {msg}")


def _output_wcs(gm: GlobalModel, log: list[str], scale: int = 1) -> WCS | None:
    info = gm.ref_info
    if not info.has_wcs:
        log.append("reference frame has no WCS in its header: products carry pixel coordinates only "
                   "(blind Gaia plate solving is not in this build)")
        return None
    try:
        w = WCS(info.header, naxis=2, relax=True)
    except Exception as e:
        log.append(f"reference WCS unreadable ({e}); products carry pixel coordinates only")
        return None
    bayer = gm.groups[gm.ref_group].bayer
    if not bayer or scale == 2:
        # mono, or Bayer drizzle: the output grid is the reference frame's own photosite grid
        return w
    H, W = gm.ref_shape
    ys, xs = np.meshgrid(np.linspace(0, H - 1, 15), np.linspace(0, W - 1, 15), indexing="ij")
    rx, ry = 2 * xs.ravel() + 0.5, 2 * ys.ravel() + 0.5       # superpixel centre on the raw grid
    ra, dec = w.all_pix2world(rx, ry, 0)
    sky = SkyCoord(ra * u.deg, dec * u.deg)
    out = fit_wcs_from_points((xs.ravel(), ys.ravel()), sky, proj_point="center", sip_degree=3)
    resid = out.world_to_pixel(sky)
    rms = float(np.sqrt(np.mean((resid[0] - xs.ravel()) ** 2 + (resid[1] - ys.ravel()) ** 2)))
    log.append(f"output WCS refitted from the capture software's solution for the 2x2 superpixel grid "
               f"(rms {rms:.3f} px)")
    return out


EMISSION_SCALES = (16.0, 32.0)    # px: nebulae (stars are handled by the clipped block medians)
EMISSION_K = 3.0                  # one-sided threshold, in the spread of each smoothed residual
EMISSION_MAX_SHARE = 0.35         # never mask more than this share of the field: the fit needs sky
VAR_RATIO_RANGE = (0.8, 1.25)     # measured/predicted noise accepted for the VAR calibration
PEDESTAL_QUANTILES = (2.275, 15.866)   # per cent: the noise's mu - 2 sigma and mu - sigma (book §4.2)


def emission_mask(resid: np.ndarray, sd: float, valid: np.ndarray) -> np.ndarray:
    """Extended emission in the background-subtracted stack: positive excursions of the Gaussian-smoothed
    residual above EMISSION_K times the larger of its noise (white noise of per-pixel sigma sd smoothed
    by width s: sd / (2 sqrt(pi) s)) and its own robust spread (background errors and unresolved stars
    fluctuate more than the noise at large scales, and are not emission), grown by one scale. If that
    covers more than EMISSION_MAX_SHARE of the field, the threshold is raised until it does not."""
    w = valid.astype(np.float32)
    v = np.where(valid, resid, 0).astype(np.float32)
    sms = []
    for s_ in EMISSION_SCALES:
        num = ndimage.gaussian_filter(v, s_)
        den = ndimage.gaussian_filter(w, s_)
        good = valid & (den > 0.5)
        if good.sum() < 100:
            continue
        sm = num / np.maximum(den, 1e-3)
        med = float(np.median(sm[good]))
        spread = 1.4826 * float(np.median(np.abs(sm[good] - med)))
        sms.append((s_, sm - med, good, max(sd / (2 * np.sqrt(np.pi) * s_), spread)))
    k = EMISSION_K
    for _ in range(8):
        out = np.zeros(resid.shape, bool)
        for s_, sm, good, base in sms:
            hit = good & (sm > k * base)
            if hit.any():
                out |= ndimage.binary_dilation(hit, iterations=int(round(s_)))
        if not valid.any() or out[valid].mean() <= EMISSION_MAX_SHARE:
            return out
        k *= 1.5
    return out


def _max_degree(gm, group_name: str, c: str) -> int:
    g = gm.groups[group_name]
    fit = g.background[g.channels.index(c)] if c in g.channels else None
    # The per-frame models fit only frame-to-frame differences, so a gradient common to all frames (the
    # time average) is left in the stack whichever model was accepted; GCV picks the degree needed to
    # remove it. After an accepted parallactic model what is left is the error of its mean slope and
    # curvature (book Eq. 4.3), a quadratic; after the free per-frame fallback, the time-averaged
    # background, whatever its shape. Fewer terms bend less into faint emission.
    return 2 if (fit is not None and fit.model == "parallactic") else 4


def shared_emission_mask(scis: list, vars_: list, valid: np.ndarray, degrees: list[int]) -> np.ndarray:
    """One emission mask for every channel, found on the inverse-variance weighted sum of the channels'
    residuals. Emission is where the sky is, whatever its colour; per-channel masks each catch their
    own noise excursions, and a polynomial fitted around different holes in each channel leaves the
    channels' backgrounds different (bench: block rms +0.03-0.05 sigma on OSC)."""
    emis = np.zeros(valid.shape, bool)
    for _ in range(2):
        num = np.zeros(valid.shape, np.float64)
        wsum = 0.0
        for sci, var, deg in zip(scis, vars_, degrees):
            surf, _ = _stack_surface(sci, var, valid, deg, emis=emis, level=False)
            w = 1.0 / float(np.nanmedian(np.where(valid, var, np.nan)))
            num += w * np.where(valid, sci - surf, 0)
            wsum += w
        emis = emission_mask((num / wsum).astype(np.float32), float(1 / np.sqrt(wsum)), valid)
    return emis


def _stack_surface(sci: np.ndarray, var: np.ndarray, valid: np.ndarray, max_degree: int,
                   emis: np.ndarray | None = None, level: bool = True):
    """Smooth background left in the stack, in two parts.

    Shape: a GCV-chosen polynomial on 32-px block medians, fitted on blocks free of extended emission
    (book §4.1: a surface fitted through a nebula bends up into it and carves a moat around it); the
    emission is found on the residual of the previous fit, twice over.
    Level: the median-based fit sits high wherever unresolved stars skew the sky, so the constant is
    re-anchored from the low quantiles of the emission- and star-free residual, as in book §4.2 (2nd
    percentile plus 2.054 sigma). Sigma is taken from the 16th percentile instead of second differences,
    which the stars between the masks inflate (measured: the anchor then over-corrects by ~0.06 sigma).
    The book notes the rule is biased when no part of the field is empty; the masked share is recorded."""
    H, W = sci.shape
    sd_pix = float(np.sqrt(np.nanmedian(np.where(valid, var, np.nan))))
    sd = sd_pix / BLOCK * 1.25
    yy, xx = np.mgrid[0:H, 0:W]
    xn_full, yn_full = 2 * xx / max(W - 1, 1) - 1, 2 * yy / max(H - 1, 1) - 1
    nby, nbx = H // BLOCK, W // BLOCK
    yc = (np.arange(nby) + 0.5) * BLOCK - 0.5
    xc = (np.arange(nbx) + 0.5) * BLOCK - 0.5
    YC, XC = np.meshgrid(yc, xc, indexing="ij")
    xn, yn = 2 * XC.ravel() / max(W - 1, 1) - 1, 2 * YC.ravel() / max(H - 1, 1) - 1
    fixed = emis is not None
    emis = emis.copy() if fixed else np.zeros((H, W), bool)
    fit = surf = None
    for it in range(1 if fixed else 3):
        vals = block_medians_nan(np.where(valid & ~emis, sci, np.nan)).ravel()
        if np.isfinite(vals).sum() < 12:
            break
        fit = fit_surface(vals, np.full(vals.shape, sd), xn, yn, max_degree=max_degree)
        surf = fit.evaluate(xn_full, yn_full)
        if it < 2 and not fixed:
            emis = emission_mask(sci - surf, sd_pix, valid)
    if fit is None:      # too little empty sky for a masked fit: the unmasked stack
        emis[:] = False
        vals = block_medians_nan(np.where(valid, sci, np.nan)).ravel()
        fit = fit_surface(vals, np.full(vals.shape, sd), xn, yn, max_degree=max_degree)
        surf = fit.evaluate(xn_full, yn_full)
    if not level:
        return surf.astype(np.float32), fit
    # the level is read on sky between the stars: compact sources (smoothed residual above 2 of its noise)
    # are left out
    res0 = np.where(valid, sci - surf, 0).astype(np.float32)
    sm = ndimage.gaussian_filter(res0, 1.5)
    stars = ndimage.binary_dilation(sm > 2 * sd_pix / (2 * np.sqrt(np.pi) * 1.5), iterations=3)
    use = valid & ~emis & ~stars
    r = np.where(use, sci - surf, np.nan)
    shift = 0.0
    if use.sum() > 1000:
        # mean of the noise from its lower tail only: q(2.28%) = mu - 2 sigma, q(15.87%) = mu - sigma, so
        # mu = 2 q(15.87) - q(2.28). Faint stars and emission skew the upper tail, not this one.
        q02, q16 = np.percentile(r[use], list(PEDESTAL_QUANTILES))
        shift = float(2 * q16 - q02)
        surf = surf + shift
        # the same lower-tail spread in units of the predicted noise: how far VAR is from the truth
        z = r[use] / np.sqrt(np.maximum(var[use], 1e-30))
        z02, z16 = np.percentile(z, list(PEDESTAL_QUANTILES))
        fit.noise_ratio = float(z16 - z02)
    fit.emission_fraction = float(emis[valid].mean()) if valid.any() else 0.0
    fit.pedestal_shift_sigma = shift / sd_pix if sd_pix > 0 else 0.0
    return surf.astype(np.float32), fit


def block_medians_nan(img: np.ndarray, block: int = BLOCK) -> np.ndarray:
    h, w = img.shape
    nby, nbx = h // block, w // block
    cut = img[: nby * block, : nbx * block].reshape(nby, block, nbx, block).transpose(0, 2, 1, 3).reshape(nby, nbx, -1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(cut, axis=2)
            mad = 1.4826 * np.nanmedian(np.abs(cut - med[..., None]), axis=2) + 1e-12
            clipped = np.where(np.abs(cut - med[..., None]) < 2.5 * mad[..., None], cut, np.nan)
            out = np.nanmedian(clipped, axis=2)
            frac = np.mean(np.isfinite(cut), axis=2)
    out[frac < 0.5] = np.nan
    return out


def _psf_lookup(prod: CoaddProduct):
    keys = np.array(list(prod.tile_psf.keys()))
    stamps = np.array([prod.tile_psf[tuple(k)] for k in keys])
    core = prod.geometry.core
    centers = (keys + 0.5) * core                     # (ty, tx) -> (y, x)

    def psf_at(x: float, y: float) -> np.ndarray:
        d = np.hypot(centers[:, 1] - x, centers[:, 0] - y)
        idx = np.argsort(d)[:4]
        wts = 1 / (d[idx] + 1.0)
        p = np.tensordot(wts / wts.sum(), stamps[idx], axes=1)
        return p / p.sum()
    return psf_at, keys, stamps


def run(opts: RunOptions, progress: Callable[[str], None] = print) -> dict[str, Any]:
    rep = Reporter(progress)
    os.makedirs(opts.out, exist_ok=True)
    work = os.path.join(opts.out, "_work")
    os.makedirs(work, exist_ok=True)
    mem = opts.mem_bytes or available_memory_bytes() // 2
    ctx = RunContext(root_seed=opts.seed)
    prov = ctx.provenance
    prov.versions.update({"astropy": __import__("astropy").__version__, "scipy": __import__("scipy").__version__})
    log: list[str] = []
    t_start = time.time()

    # ---- ingest -----------------------------------------------------------------------------
    excl = tuple(os.path.abspath(p) for p in opts.exclude) + (os.path.abspath(opts.out),)
    session = scan(opts.input, exclude=excl)
    if not session.groups:
        raise SystemExit(f"no light frames found under {opts.input}")
    rep("Ingest:\n" + session.summary())
    prov.append(LedgerEntry("ingest.scan", "header-classifier/0.1", L.L0,
                            params_in={"input": os.path.abspath(opts.input)},
                            params_inferred={g.name: len(g.lights) for g in session.groups.values()}))

    # ---- pass 1 -----------------------------------------------------------------------------
    gm = run_pass1(session, work, opts.workers, log, progress=rep)
    for name, g in gm.groups.items():
        prov.append(LedgerEntry(f"pass1a.calibrate[{name}]", "masters+first-order-variance/0.1", L.L1,
                                params_inferred={"gain_e_per_adu": round(g.gain.gain, 4), "gain_source": g.gain.source,
                                                 "masters": g.masters_notes}))
        if g.gain.source in ("lights", "assumed"):
            prov.append(LedgerEntry(f"pass1a.gain[{name}]", f"gain-{g.gain.source}/0.1", L.L0,
                                    params_inferred=g.gain.detail,
                                    gate=GateDecision("gain_source", GateAction.WARN,
                                                      f"gain {g.gain.gain:.3f} e-/ADU from {g.gain.source} "
                                                      "(no EGAIN header, no flat/bias pairs)")))
        if any("no flat" in n for n in g.masters_notes):
            prov.append(LedgerEntry(f"pass1a.flat[{name}]", "none", L.L0,
                                    gate=GateDecision("flat_field", GateAction.WARN,
                                                      "no flat: vignetting and dust remain (multiplicative)")))
        acc = g.accepted
        fw = [p.fwhm for p in acc]
        rms = [p.reg.rms for p in acc]
        prov.append(LedgerEntry(f"pass1b.register[{name}]", "triangle+poly/0.1", L.L0,
                                params_inferred={"accepted": len(acc), "rejected": len(g.frames) - len(acc),
                                                 "registration_rms_px_median": round(float(np.median(rms)), 3),
                                                 "fwhm_px_median": round(float(np.median(fw)), 3)}))
        for p in g.frames:
            if not p.ok:
                prov.append(LedgerEntry(f"pass1b.frame_gate[{name}]", "quality-gates/0.1", L.L0,
                                        params_in={k: v for k, v in GATES.items()},
                                        gate=GateDecision("frame_quality", GateAction.FAIL,
                                                          f"{os.path.basename(p.path)}: {p.reason}")))
        for c, fit in zip(g.channels, g.background):
            ev = L.L2P if fit.model == "parallactic" else L.L0
            action = GateAction.ACCEPT if fit.model == "parallactic" else GateAction.FALLBACK
            prov.append(LedgerEntry(f"pass1b.background[{name}/{c}]", f"{fit.model}/0.1", ev,
                                    params_inferred=fit.diagnostics(),
                                    gate=GateDecision("background_model", action, " | ".join(fit.notes))))
    # ---- pass 2 -----------------------------------------------------------------------------
    products = run_pass2(gm, work, opts.workers, mem, log, progress=rep, drizzle=opts.drizzle)
    output_wcs = _output_wcs(gm, log, products[gm.ref_group].scale)
    for name, prod in products.items():
        st = prod.tile_stats
        whit = {}
        for c in prod.channels:
            lx = [s.get(f"lag1_x_{c}") for s in st if s.get(f"lag1_x_{c}") is not None]
            rn = [s.get(f"bg_rms_norm_{c}") for s in st if s.get(f"bg_rms_norm_{c}") is not None]
            rj = [s.get(f"rejected_frac_{c}", 0) for s in st]
            whit[c] = {"null_lag1_median": round(float(np.median(lx)), 4) if lx else None,
                       "null_rms_norm_median": round(float(np.median(rn)), 4) if rn else None,
                       "rejected_fraction": round(float(np.mean(rj)), 6)}
        prov.append(LedgerEntry(f"pass2.reject[{name}]", "tukey-irls+substitution/0.1", L.L2,
                                params_in={"k_sigma": 4.0, "c": 4.685, "model_rel_err": 0.03},
                                params_inferred={c: whit[c]["rejected_fraction"] for c in whit}))
        bad_white = [c for c in whit if whit[c]["null_lag1_median"] is not None and
                     (abs(whit[c]["null_lag1_median"]) > 0.05 or abs(whit[c]["null_rms_norm_median"] - 1) > 0.15)]
        if prod.bayer_coverage is not None:
            cov = prod.bayer_coverage
            prov.append(LedgerEntry(f"pass2.osc_sampling[{name}]",
                                    "bayer-drizzle-point/0.1" if prod.scale == 2 else "superpixel-2x2/0.1", L.L0,
                                    params_in={"min_samples": 8, "min_share": 0.3},
                                    params_inferred={k: v for k, v in cov.items() if k != "reason"},
                                    gate=GateDecision("bayer_dither_coverage",
                                                      GateAction.ACCEPT if prod.scale == 2 else GateAction.FALLBACK,
                                                      cov["reason"])))
        impl = "drizzle-ivw-mean/0.1" if prod.scale == 2 else "zackay-ofek+spline-psd/0.1"
        prov.append(LedgerEntry(f"pass2.coadd[{name}]", impl, L.L1,
                                params_inferred={"tiles": len(st), "core": prod.geometry.core,
                                                 "halo": prod.geometry.halo, "null_coadd": whit,
                                                 "output_scale": prod.scale},
                                gate=GateDecision("coadd_whiteness",
                                                  GateAction.WARN if bad_white else GateAction.ACCEPT,
                                                  f"null coadd not white/unit in {bad_white}" if bad_white else
                                                  "null coadd white with unit variance")))

    # ---- assemble channels, stack surface ---------------------------------------------------
    H, W = products[gm.ref_group].sci.shape[1:]
    if any(pr.sci.shape[1:] != (H, W) for pr in products.values()):
        # a mixed session (OSC drizzled with a mono group, or groups falling back differently) would need
        # resampling between grids, which this build does not do
        raise RuntimeError("groups produced coadds on different grids; rerun with --superpixel")
    names, scis, vars_, groups_of = [], [], [], []
    mask = np.zeros((H, W), np.uint16)
    coverage = np.ones((H, W), np.float32)
    for name, prod in products.items():
        for ci, c in enumerate(prod.channels):
            names.append(c)
            scis.append(np.array(prod.sci[ci]))
            vars_.append(np.array(prod.var[ci]))
            groups_of.append(name)
        mask |= prod.mask
        coverage = np.minimum(coverage, prod.coverage)
    saturated = (mask & np.uint16(MaskBit.SATURATED)) != 0
    filled = saturated | ((mask & np.uint16(MaskBit.LOW_CONFIDENCE)) != 0)
    valid = ((coverage > 0.5) | filled) & ((mask & np.uint16(MaskBit.NO_COVERAGE)) == 0)
    bg_diag: dict[str, Any] = {}
    degrees = [_max_degree(gm, groups_of[i], c) for i, c in enumerate(names)]
    # one emission mask for all channels (a single channel finds its own, inside _stack_surface)
    emis_all = shared_emission_mask(scis, vars_, valid, degrees) if len(names) > 1 else None
    for i, c in enumerate(names):
        g = gm.groups[groups_of[i]]
        fit = g.background[g.channels.index(c)] if c in g.channels else None
        max_deg = degrees[i]
        surf, sfit = _stack_surface(scis[i], vars_[i], valid, max_deg, emis=emis_all)
        scis[i] = scis[i] - surf
        amp = float(np.ptp(surf[valid]) / np.median(np.sqrt(vars_[i][valid])))
        # VAR calibration (book §8.1, metric 6): the blank sky's measured spread over the predicted one.
        # The per-frame noise is measured on frames full of faint stars and comes out high; a ratio
        # outside VAR_RATIO_RANGE means something else is wrong, and VAR is left alone with a warning.
        nr = sfit.noise_ratio
        var_ok = bool(np.isfinite(nr) and VAR_RATIO_RANGE[0] <= nr <= VAR_RATIO_RANGE[1])
        if var_ok:
            vars_[i] = (vars_[i] * nr * nr).astype(np.float32)
        prov.append(LedgerEntry(f"stage2.var_calibration[{c}]", "blank-sky-lower-tail/0.1", L.L1,
                                params_in={"accepted_range": list(VAR_RATIO_RANGE)},
                                params_inferred={"measured_over_predicted_sigma": round(nr, 4) if np.isfinite(nr) else None,
                                                 "applied": var_ok},
                                gate=GateDecision("var_calibration", GateAction.ACCEPT if var_ok else GateAction.WARN,
                                                  f"{c}: blank-sky noise is {nr:.3f} of VAR's prediction; "
                                                  + ("VAR rescaled" if var_ok else "outside the accepted range, "
                                                     "VAR kept as predicted"))))
        bg_diag[c] = {"frame_model": fit.diagnostics() if fit else None, "stack_surface_degree": sfit.degree,
                      "stack_surface_gcv": sfit.gcv, "stack_surface_blocks_used": [sfit.n_used, sfit.n_total],
                      "stack_surface_peak_to_peak_in_noise_units": round(amp, 2),
                      "stack_surface_emission_masked_fraction": round(sfit.emission_fraction, 4),
                      "stack_surface_pedestal_shift_sigma": round(sfit.pedestal_shift_sigma, 4)}
        reason = (f"{c}: sky pedestal and static gradient removed by a degree-{sfit.degree} surface on the stack "
                  f"(peak-to-peak {amp:.1f} sigma), fitted outside the {100 * sfit.emission_fraction:.0f}% of the "
                  "field masked as extended emission; a background static on the sky is not identifiable from "
                  "the frames, so faint emission on scales comparable to the field may be removed with it")
        prov.append(LedgerEntry(f"stage2.stack_surface[{c}]", "gcv-poly-emission-masked/0.2", L.L0,
                                params_in={"max_degree": max_deg, "emission_scales_px": list(EMISSION_SCALES),
                                           "emission_k_sigma": EMISSION_K, "emission_max_share": EMISSION_MAX_SHARE,
                                           "pedestal_quantiles_pct": list(PEDESTAL_QUANTILES)},
                                params_inferred={"degree": sfit.degree, "peak_to_peak_sigma": round(amp, 2),
                                                 "emission_masked_fraction": round(sfit.emission_fraction, 4),
                                                 "pedestal_shift_sigma": round(sfit.pedestal_shift_sigma, 4)},
                                gate=GateDecision("static_background", GateAction.WARN, reason)))

    ref_prod = products[gm.ref_group]
    psf_at, psf_keys, psf_stamps = _psf_lookup(ref_prod)
    uv = np.column_stack([2 * (psf_keys[:, 1] + 0.5) * ref_prod.geometry.core / max(W - 1, 1) - 1,
                          2 * (psf_keys[:, 0] + 0.5) * ref_prod.geometry.core / max(H - 1, 1) - 1])
    psf_model = to_eigen(psf_stamps, uv, n_modes=3, order=2)
    common = {}
    for name, g in gm.groups.items():
        for k, v in g.common_mode_adu2.items():
            common[f"{name}:{k}"] = float(v * g.gain.gain ** 2)
    noise = NoiseModel(common_mode=common)
    unit = "e- (per flux-reference exposure)"

    coadd_rec = Record(np.stack(scis), np.stack(vars_), mask, psf=psf_model, wcs=output_wcs, noise=noise,
                       meta=prov, bg_diag=bg_diag, channels=names, bunit=unit)
    coadd_path = os.path.join(opts.out, "coadd_linear.fits")
    outputs = finish(coadd_rec, opts.out, opts.etas, opts.star_split, rep, log, fallback_psf_at=psf_at,
                     coadd_path=coadd_path, coadd_only=opts.coadd_only)

    # ---- run record -------------------------------------------------------------------------
    frames = {name: [p.summary() for p in g.frames] for name, g in gm.groups.items()}
    run_json = {
        "meridian_version": __version__,
        "options": {**asdict(opts), "mem_bytes": mem},
        "evidence": prov.evidence().label,
        "session": {"root": session.root, "groups": {k: len(v.lights) for k, v in session.groups.items()},
                    "skipped": session.skipped},
        "reference_frame": os.path.basename(gm.ref_info.path),
        "frames": frames,
        "log": log,
        "outputs": {k: v if isinstance(v, str) else {str(e): p for e, p in v.items()} for k, v in outputs.items()},
        "wall_time_s": round(time.time() - t_start, 1),
        "provenance": prov.to_dict(),
    }
    with open(os.path.join(opts.out, "run.json"), "w") as f:
        json.dump(run_json, f, indent=1, default=str)
    if not opts.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    rep(f"done: evidence level {prov.evidence().label}; outputs in {opts.out}")
    return run_json
