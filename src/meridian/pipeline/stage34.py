"""Stages 3-4 on the linear proper coadd (book §8.2 'Stages 3-4'; DESIGN §6.4).

Fixed ordering:
  1. colour calibration fitted on the linear coadd (diagonal; star ratios until a Gaia
     catalogue is available offline);
  2. empirical eigen-PSF of the luminance from star stamps, validated on held-out stars (§5.2);
  3. chrominance denoising (starlet, per-scale SURE) of the linear colour coadds;
  4. luminance restoration: stars fitted as point sources with the PSF, the extended image
     restored with the multiresolution support of Eq. (5.8) under the Gaussian data term,
     residual tested with FDR at every eta (§5.3-5.5);
  5. linear Science cube (Stage 4a), then the display render with the restoration's own star
     layer as the star/nebula split and the SNR-gated, ratio-capped stretch (Stage 4b, §7.2-7.3).

Runs from a coadd Record, so it can be repeated on an archived coadd_linear.fits
(`meridian restore`) without recomputing Pass 1 and Pass 2.
"""

from __future__ import annotations

import os
from typing import Any, Callable

import numpy as np
from scipy import ndimage

from .. import __version__
from ..color.calibrate import star_ratio_gains
from ..contract import EvidenceLevel, GateAction, GateDecision, LedgerEntry, MaskBit, Record, write_record
from ..denoise.starlet import denoise
from ..psf.empirical import PSFFitError, fit_empirical_psf
from ..render.stretch import render
from ..render.tiff import write_tiff16
from ..pipeline.pass1 import aperture_flux
from ..restore.deconv import ETA_CERTIFIED_MAX, _fill, restore, target_kernel
from ..restore.stars import StarFit, render_star_layer

L = EvidenceLevel
HELDOUT_PSF_MAX = 0.25      # held-out core residual above which the PSF model is flagged


def coadd_masks(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(valid, filled, saturated) from the coadd MASK plane."""
    saturated = (mask & np.uint16(MaskBit.SATURATED)) != 0
    lowc = (mask & np.uint16(MaskBit.LOW_CONFIDENCE)) != 0
    filled = saturated | lowc
    # Coadds written before Pass 2 flagged clip-filled pixels SATURATED marked them LOW_CONFIDENCE: in a
    # filled patch that touches a saturated core, the values are the clip level times each colour's gain
    # (blue-magenta on OSC), not a measurement
    if saturated.any() and lowc.any():
        lab, n = ndimage.label(filled)
        hit = np.zeros(n + 1, bool)
        hit[np.unique(lab[saturated])] = True
        hit[0] = False
        saturated = saturated | (hit[lab] & lowc)
    edge = (mask & np.uint16(MaskBit.EDGE)) != 0
    nocov = (mask & np.uint16(MaskBit.NO_COVERAGE)) != 0
    # Coadds written before EDGE became geometric (Pass 2) also flag pixels whose samples were masked in
    # most frames (around saturated or near-saturated star cores) as EDGE. Those hold data. A real edge
    # touches the image border or an uncovered area; an enclosed EDGE patch is such a hole.
    lab, n = ndimage.label(edge)
    if n:
        touch = ndimage.binary_dilation(nocov, iterations=2)
        touch[0, :] = touch[-1, :] = True
        touch[:, 0] = touch[:, -1] = True
        geometric = np.zeros(n + 1, bool)
        geometric[np.unique(lab[touch & edge])] = True
        geometric[0] = False
        edge = geometric[lab]
    valid = ~edge & ~nocov
    return valid, filled, saturated


def display_crop(valid: np.ndarray, min_frac: float = 0.995) -> tuple[slice, slice]:
    """Trim edge rows/columns (dither and meridian-flip borders) until each kept edge line is covered."""
    y0, y1, x0, x1 = 0, valid.shape[0], 0, valid.shape[1]
    while y1 - y0 > 16 and x1 - x0 > 16:
        sub = valid[y0:y1, x0:x1]
        fr = {"top": sub[0].mean(), "bottom": sub[-1].mean(), "left": sub[:, 0].mean(), "right": sub[:, -1].mean()}
        side = min(fr, key=fr.get)
        if fr[side] >= min_frac:
            break
        if side == "top":
            y0 += 1
        elif side == "bottom":
            y1 -= 1
        elif side == "left":
            x0 += 1
        else:
            x1 -= 1
    return slice(y0, y1), slice(x0, x1)


def star_colours(fit: StarFit, cal_chans: dict[str, np.ndarray], fwhm: float) -> dict[str, np.ndarray]:
    """One colour per star: aperture flux ratios in the calibrated linear coadds, normalized to mean 1.
    Saturated stars are measured in an annulus outside the filled core."""
    names = list(cal_chans)
    r_in, r_out = 2.0 * fwhm, 4.0 * fwhm
    flux = {}
    for c in names:
        full = aperture_flux(cal_chans[c], fit.x, fit.y, r_out)
        core = aperture_flux(cal_chans[c], fit.x, fit.y, r_in)
        flux[c] = np.where(fit.saturated, full - core, core)
    F = np.array([flux[c] for c in names])
    mean = F.mean(0)
    ok = np.all(np.isfinite(F), axis=0) & (mean > 0) & np.all(F > 0, axis=0)
    col = np.where(ok[None], F / np.where(ok, mean, 1)[None], 1.0)
    col = np.clip(col, 0.2, 5.0)
    col = col / col.mean(0, keepdims=True)
    return {c: col[i] for i, c in enumerate(names)}


CHROMA_SNR = 15.0          # a chroma scale is used where the smoothed luminance reaches this SNR:
CHROMA_SNR_LO = 8.0        # colour noise ~ sqrt(3)/SNR, ~10 % (fading in from 8); at SNR 5 faint stars
                           # were speckled red and green (M1 star field)
CHROMA_SCALES = 5          # Gaussian widths 1.5, 3, 6, 12, 24 px (x FWHM / 3.4 for wide PSFs)


def chroma_map(chans: dict[str, np.ndarray], L: np.ndarray, sigma_L: float, fwhm: float) -> dict[str, np.ndarray]:
    """Colour ratio c/L of the extended emission, unbiased at every brightness (book §7.3: linear RGB
    ratios are preserved). The ratio is measured on Gaussian-smoothed planes, the scale growing where
    the luminance is faint: each pixel takes the finest scale at which the smoothed luminance reaches
    CHROMA_SNR (blended in from CHROMA_SNR_LO). Only where even the widest scale holds no signal (SNR < 3,
    i.e. blank sky) does the colour go to neutral, so noise is not given a colour.

    The previous map, (c + k) / (L + k) with k = 2 sigma_L, pulled every faint ratio toward 1: a red
    nebula at 1-5 sigma lost a quarter of its R in the science planes."""
    names = list(chans)
    s0 = 1.5 * max(1.0, fwhm / 3.4)
    chroma = {c: np.ones(L.shape, np.float32) for c in names}
    snr_wide = None
    for i in reversed(range(CHROMA_SCALES)):            # widest first, finer scales overwrite
        s = s0 * 2 ** i
        sm_L = ndimage.gaussian_filter(L.astype(np.float32), s)
        snr = sm_L / (sigma_L / (2 * np.sqrt(np.pi) * s))
        if snr_wide is None:
            snr_wide = snr
        w = np.clip((snr - CHROMA_SNR_LO) / (CHROMA_SNR - CHROMA_SNR_LO), 0, 1) if i < CHROMA_SCALES - 1 \
            else np.ones_like(snr)
        Lpos = np.maximum(sm_L, 1e-30)
        for c in names:
            r = np.maximum(ndimage.gaussian_filter(chans[c].astype(np.float32), s), 0) / Lpos
            r = np.where(sm_L > 0, r, 1.0)
            chroma[c] = (w * r + (1 - w) * chroma[c]).astype(np.float32)
    # blank sky (no signal even at the widest scale): neutral
    wn = np.clip((snr_wide - 1.0) / 2.0, 0, 1)
    for c in names:
        chroma[c] = np.clip(wn * chroma[c] + (1 - wn), 0, 10).astype(np.float32)
    return chroma


def colour_planes(res, cal_dn: dict[str, np.ndarray], color_names: list[str], psf_at, fwhm: float,
                  sigma_L: float, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rgb, rgb_stars): linear colour planes coupled to the restored luminance (Stage 4a/4b).
    Stars: the restoration's star layer times each star's own colour. Extended emission: the restored
    extended luminance times a smooth chroma map of the denoised colour coadds with the fitted stars
    removed and their cores interpolated. The mean of the three planes is the restored luminance."""
    uniq = list(dict.fromkeys(color_names))
    H, W = res.image.shape
    star_layer = res.stars if res.stars is not None else np.zeros_like(res.image)
    neb_L = res.image - star_layer
    fit = res.star_fit
    rgb_st = {c: np.zeros_like(res.image) for c in uniq}
    ext = {c: cal_dn[c].astype(np.float32) for c in uniq}
    star_P = None                    # the stars in the coadd (luminance, PSF P), and per colour
    star_Pc: dict[str, np.ndarray] = {}
    if fit is not None and len(fit):
        cols = star_colours(fit, cal_dn, fwhm)
        T = target_kernel(psf_at(0.5 * W, 0.5 * H), res.eta)
        P = psf_at(0.5 * W, 0.5 * H)
        den = render_star_layer((H, W), fit, np.array([1.0]), [T])
        for c in uniq:
            colfit = StarFit(fit.x, fit.y, fit.amp * cols[c], fit.saturated, fit.half)
            num = render_star_layer((H, W), colfit, np.array([1.0]), [T])
            cmap = np.where(den > 1e-6 * max(float(den.max()), 1e-30), num / np.maximum(den, 1e-30), 1.0)
            rgb_st[c] = (star_layer * cmap).astype(np.float32)
            # stars out of the colour coadds before their chroma is measured
            star_Pc[c] = render_star_layer((H, W), colfit, np.array([1.0]), [P])
            ext[c] = ext[c] - star_Pc[c]
        star_P = render_star_layer((H, W), fit, np.array([1.0]), [P])
    hole = res.interpolated if res.interpolated is not None else np.zeros((H, W), bool)
    hole = ndimage.binary_dilation(hole, iterations=2) & valid
    Lext = sum(ext[c] for c in uniq) / len(uniq)
    chroma = chroma_map({c: _fill(ext[c], hole) for c in uniq}, _fill(Lext, hole), sigma_L, fwhm)
    if star_P is not None:
        # Where a star outshines the noise, the colour of whatever the extended image holds there (the
        # restoration's residual halo, interpolated cores) is the star's own colour, not the chroma of the
        # colour coadds minus a single-PSF star model: the channels' PSFs differ (on M1, FWHM R 7.05,
        # G 7.23, B 7.53 px), so that difference is a ring of opposite sign in R and B, which rendered as
        # coloured fringes and crescents on every bright star.
        w = star_P ** 2 / (star_P ** 2 + sigma_L ** 2)
        for c in uniq:
            cstar = np.where(star_P > 1e-6 * max(float(star_P.max()), 1e-30),
                             star_Pc[c] / np.maximum(star_P, 1e-30), 1.0)
            chroma[c] = (1 - w) * chroma[c] + w * cstar
    norm = sum(chroma[c] for c in uniq) / len(uniq)
    rgb = np.stack([neb_L * chroma[c] / norm + rgb_st[c] for c in color_names]).astype(np.float32)
    rgb_stars = np.stack([rgb_st[c] for c in color_names]).astype(np.float32)
    return rgb, rgb_stars


def finish(coadd: Record, out_dir: str, etas: list[float], star_split: bool, rep: Callable[[str], None],
           log: list[str], fallback_psf_at: Callable[[float, float], np.ndarray] | None = None,
           coadd_path: str | None = None, coadd_only: bool = False) -> dict[str, Any]:
    """Stages 3-4. Appends to coadd.meta. If coadd_path is given, the coadd is written there once its
    PSF HDU holds the empirical model. coadd_only stops there: no science cubes or display masters."""
    prov = coadd.meta
    names = list(coadd.channels)
    scis = [np.asarray(coadd.sci[i], dtype=np.float32) for i in range(len(names))]
    vars_ = [np.asarray(coadd.var[i], dtype=np.float32) for i in range(len(names))]
    mask = coadd.mask
    valid, filled, saturated = coadd_masks(mask)
    H, W = mask.shape
    chans = {c: (scis[i], vars_[i]) for i, c in enumerate(names)}
    outputs: dict[str, Any] = {"science": {}, "display": {}}

    # ---- 1. colour calibration on the linear coadd ---------------------------------------------
    has_rgb = all(k in chans for k in ("R", "G", "B"))
    nb = [k for k in ("Ha", "OIII", "SII") if k in chans]
    mode = "rgb" if has_rgb else ("narrowband" if len(nb) >= 2 else "mono")
    color_names: list[str] = []
    detect_on = scis[0]
    if mode == "rgb":
        color_names = ["R", "G", "B"]
        detect_on = chans["L"][0] if "L" in chans else sum(chans[c][0] for c in color_names)
    elif mode == "narrowband":
        color_names = (["SII", "Ha", "OIII"] if "SII" in nb and "OIII" in nb and "Ha" in nb
                       else ["Ha", "OIII", "OIII"] if "Ha" in nb and "OIII" in nb else nb[:3])
        detect_on = sum(chans[c][0] for c in set(color_names))
    # a provisional FWHM for aperture photometry: from the stored PSF if any, else 3 px
    fwhm0 = 3.0
    if coadd.psf is not None:
        p0 = np.maximum(coadd.psf.evaluate(0.0, 0.0), 0)
        fwhm0 = float(2 * np.sqrt((p0 >= 0.5 * p0.max()).sum() / np.pi))
    cal = None
    if mode == "rgb":
        cal = star_ratio_gains({c: chans[c][0] for c in color_names}, "G", detect_on, valid, fwhm0,
                               "median-star-white (no Gaia catalogue)")
    elif mode == "narrowband":
        cal = star_ratio_gains({c: chans[c][0] for c in set(color_names)}, color_names[1], detect_on, valid,
                               fwhm0, "continuum-normalized (stars)")
    if cal is not None:
        prov.append(LedgerEntry("stage3.color_fit", cal.method.split(" ")[0] + "/0.1", L.L0,
                                params_inferred={"gains": {k: round(v, 5) for k, v in cal.gains.items()},
                                                 "n_stars": cal.n_stars,
                                                 "log_ratio_scatter": {k: round(v, 4) for k, v in cal.scatter.items()}},
                                gate=GateDecision("color_reference", GateAction.WARN,
                                                  "colour balance assumes the median field star is white; "
                                                  "Gaia DR3 spectrophotometric calibration is not available offline")))
    if "Ha" in chans and mode == "rgb":
        log.append("Ha present with RGB: kept as its own linear channel; HaRGB blending is not implemented")

    # luminance to restore: the L coadd, or synthesized from the calibrated colour coadds
    if "L" in chans:
        Lsci, Lvar, Lsrc = chans["L"][0], chans["L"][1], "L coadd"
    else:
        use = color_names if color_names else [names[0]]
        gains = cal.gains if cal else {use[0]: 1.0}
        uniq = list(dict.fromkeys(use))
        Lsci = sum(gains[c] * chans[c][0] for c in uniq) / len(uniq)
        Lvar = sum(gains[c] ** 2 * chans[c][1] for c in uniq) / len(uniq) ** 2
        Lsrc = f"synthesized from {'+'.join(uniq)}"

    # ---- 2. empirical eigen-PSF, validated on held-out stars -------------------------------------
    psf_at = fallback_psf_at
    try:
        emp = fit_empirical_psf(Lsci, valid, mask)
        psf_at = emp.at
        coadd.psf = emp.model
        ok = emp.heldout_residual <= HELDOUT_PSF_MAX
        prov.append(LedgerEntry("stage3.psf", "empirical-eigen-psf/0.1", L.L0,
                                params_inferred={"fwhm_px": round(emp.fwhm_px, 3), "n_stars_fit": emp.n_stars_fit,
                                                 "n_stars_heldout": emp.n_stars_heldout,
                                                 "heldout_core_residual": round(emp.heldout_residual, 4),
                                                 **emp.diagnostics},
                                gate=GateDecision("psf_heldout", GateAction.ACCEPT if ok else GateAction.WARN,
                                                  f"held-out stars fitted to {emp.heldout_residual:.1%} within 3 FWHM"
                                                  + ("" if ok else f" (> {HELDOUT_PSF_MAX:.0%}: restoration and star "
                                                                   "separation will leave residuals around stars)"))))
        fwhm = emp.fwhm_px
    except PSFFitError as e:
        if psf_at is None:
            raise
        prov.append(LedgerEntry("stage3.psf", "coadd-moffat-model/0.1", L.L0,
                                gate=GateDecision("psf_heldout", GateAction.FALLBACK,
                                                  f"empirical PSF not available ({e}); using the coadd's "
                                                  "Moffat-based PSF, which is not validated on held-out stars")))
        pc = psf_at(0.5 * W, 0.5 * H)
        fwhm = float(2 * np.sqrt((pc >= 0.5 * pc.max()).sum() / np.pi))
    if coadd_path:
        write_record(coadd, coadd_path, overwrite=True)
        outputs["coadd"] = coadd_path
        rep(f"wrote {coadd_path}")
        if coadd_only:
            rep("coadd only: Stages 3-4 skipped (run `meridian restore` on the coadd to make them later)")
            return outputs

    # ---- 3. chrominance denoising --------------------------------------------------------------
    dn: dict[str, np.ndarray] = {}
    if color_names:
        rep("Stage 3: chrominance denoising (starlet, per-scale SURE)")
        keep = ndimage.binary_dilation(filled, iterations=2)
        for c in dict.fromkeys(color_names):
            d, info = denoise(chans[c][0], chans[c][1], J=5, valid=valid)
            # filled pixels (saturated cores, masked everywhere) have no noise estimate; denoising
            # would zero them, so they keep their measured values
            dn[c] = np.where(keep, chans[c][0], d)
            prov.append(LedgerEntry(f"stage3.denoise[{c}]", "starlet-sure-soft/0.1", L.L2,
                                    params_inferred={"tau_per_scale": [round(t, 3) for t in info["tau_per_scale"]]}))

    # ---- 4. luminance restoration --------------------------------------------------------------
    rep(f"Stage 3: restoring luminance ({Lsrc}) for eta = {etas}")

    def rprog(i, n):
        if i == n or i % max(1, n // 5) == 0:
            rep(f"  restoration block {i}/{n}")
    results, support = restore(Lsci, Lvar, psf_at, etas, valid, mask=mask, split_stars=star_split,
                               progress=rprog)
    undersampled = fwhm < 2.0

    for res in results:
        cert_reason = (f"eta={res.eta}: K={res.iterations}, resolution gain {res.resolution_gain:.2f}, "
                       f"chi2_nu={res.chi2_nu:.3f}, background FDR discoveries {res.fdr_discoveries} "
                       f"({res.fdr_fraction:.2e}); sources under-fitted at {res.source_fraction:.1%} of their "
                       f"pixels; coadd PSF FWHM {fwhm:.2f} px")
        if undersampled:
            gd = GateDecision("restoration_residual", GateAction.WARN, cert_reason +
                              "; PSF undersampled (FWHM < 2 px): restoration is NOT CERTIFIED at any eta, "
                              "the PSF cannot be modelled to the precision the residual test needs")
        elif res.certified:
            gd = GateDecision("restoration_residual", GateAction.ACCEPT, cert_reason)
        else:
            why = []
            if res.eta > ETA_CERTIFIED_MAX:
                why.append(f"eta above {ETA_CERTIFIED_MAX}: fine detail NOT CERTIFIED (null-space structure is "
                           "not constrained by the data)")
            if res.fdr_fraction >= 1e-4:
                why.append("residual shows structure in the background at FDR 5%: the restoration "
                           "put there something the data do not hold")
            gd = GateDecision("restoration_residual", GateAction.WARN, cert_reason + "; " + "; ".join(why))
        meta = type(prov).from_dict(prov.to_dict())
        meta.append(LedgerEntry(f"stage3.restore[eta={res.eta}]", "multires-support-isra-starsplit/0.4", L.L1,
                                params_in={"eta": res.eta},
                                params_inferred={"iterations": res.iterations, "chi2_nu": round(res.chi2_nu, 4),
                                                 "resolution_gain": round(res.resolution_gain, 3),
                                                 "output_fwhm_px": round(fwhm / res.resolution_gain, 3),
                                                 "pedestal_c": round(res.pedestal_c, 4),
                                                 "forward_flux_ratio": round(res.flux_ratio, 4),
                                                 "stars": res.star_notes,
                                                 "note": "measure fluxes on coadd_linear.fits"},
                                gate=gd))
        prov.append(meta.entries[-1])

        planes, pvars, pnames = [res.image], [Lvar], ["L"]
        rgb = rgb_stars = None
        if color_names:
            g = cal.gains
            cal_dn = {c: g[c] * dn[c] for c in dict.fromkeys(color_names)}
            rgb, rgb_stars = colour_planes(res, cal_dn, color_names, psf_at, fwhm,
                                           float(np.median(np.sqrt(Lvar[valid]))), valid)
            for k, c in enumerate(color_names):
                planes.append(rgb[k])
                pvars.append(g[c] ** 2 * chans[c][1])
                pnames.append(["R", "G", "B"][k] if mode == "narrowband" else c)
            if mode == "narrowband":
                pnames[1:] = [f"{a}({b})" for a, b in zip(["R", "G", "B"], color_names)]
        sci_cube = np.stack(planes)
        resid = np.zeros_like(sci_cube)
        resid[0] = res.zres
        smask = mask.copy()
        if res.interpolated is not None:
            # extended emission under star cores was interpolated, not restored
            smask[res.interpolated] |= np.uint16(MaskBit.LOW_CONFIDENCE)
        rec = Record(sci_cube, np.stack(pvars), smask, psf=coadd.psf, wcs=coadd.wcs, noise=coadd.noise, meta=meta,
                     resid=resid, support=support.astype(np.uint8), bg_diag=coadd.bg_diag, channels=pnames,
                     bunit=coadd.bunit)
        spath = os.path.join(out_dir, f"science_eta{res.eta:g}.fits")
        write_record(rec, spath, overwrite=True)
        outputs["science"][res.eta] = spath

        # ---- 5. display ----------------------------------------------------------------------
        rep(f"Stage 4b: rendering eta={res.eta}")
        disp, rparams = render(rgb, res.image, Lvar, valid, stars=res.stars if star_split else None,
                               rgb_stars=rgb_stars if star_split else None)
        # saturated cores hold a lower bound, not a measurement: render them white, with a soft edge
        # (a hard step reads as a flat disc pasted onto the star)
        core = saturated & valid
        if core.any():
            w = np.clip(2.0 * ndimage.gaussian_filter(core.astype(np.float32), 0.35 * fwhm), 0, 1)
            disp = (disp * (1 - w) + w).astype(np.float32)
        cy, cx = display_crop(valid)
        disp = disp[..., cy, cx]
        dpath = os.path.join(out_dir, f"display_eta{res.eta:g}.tif")
        write_tiff16(dpath, disp, f"MERIDIAN {__version__} eta={res.eta} evidence={meta.evidence().label} "
                                  f"crop y={cy.start}:{cy.stop} x={cx.start}:{cx.stop} of the FITS grid")
        outputs["display"][res.eta] = dpath
        prov.append(LedgerEntry(f"stage4b.render[eta={res.eta}]", "snr-gated-ratio-cap/0.2", L.L1,
                                params_inferred={"white_point": rparams.white, "sigma_bg_norm": rparams.sigma_bg,
                                                 "c0": rparams.c0, "T0": rparams.T0, "star_split": rparams.star_split,
                                                 "white_point_nebula": rparams.white_neb,
                                                 "display_crop_yx": [cy.start, cy.stop, cx.start, cx.stop],
                                                 "notes": rparams.notes}))
    return outputs
