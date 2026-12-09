"""Checks on a real session's products that need no truth (bench/METRICS.md, "Real data").

    python -m meridian.bench.real OUT_DIR [OUT_DIR ...] [--eta 0.5]

For each run folder: null-coadd whiteness (ledger), blank-sky z = sci / sqrt(VAR), background flatness,
the moat around the largest extended object, faint-nebula colour fidelity of the restored planes
against the linear coadd, chi2_nu, star FWHM, wall time. Every run is measured with the same masks,
computed once from the first folder's coadd, so the numbers compare like with like.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy import ndimage

from ..contract import MaskBit, read_record


def _gains(rec) -> dict[str, float]:
    for e in rec.meta.entries:
        if e.stage == "stage3.color_fit":
            return e.params_inferred["gains"]
    return {c: 1.0 for c in rec.channels}


def _masks(co):
    """(valid, star mask, nebula mask, nebula centre and radius, luminance, sigma) from a coadd. The
    nebula is the connected region of 30-sigma emission at a 24-px scale holding the brightest point."""
    mask = co.mask if co.mask.ndim == 2 else np.bitwise_or.reduce(co.mask, axis=0)
    valid = ((mask & np.uint16(MaskBit.NO_COVERAGE | MaskBit.EDGE)) == 0) & np.isfinite(co.sci).all(0)
    valid = ndimage.binary_erosion(valid, iterations=40)
    g = _gains(co)
    L = sum(g.get(c, 1.0) * co.sci[i] for i, c in enumerate(co.channels)) / len(co.channels)
    sd = float(np.sqrt(np.median(sum(g.get(c, 1.0) ** 2 * co.var[i] for i, c in enumerate(co.channels))[valid]))
               / len(co.channels))
    Lz = np.where(valid, L, 0).astype(np.float32)
    # stars: compact excess over the 8-px surroundings (a difference of Gaussians), so nebulae are not stars
    dog = ndimage.gaussian_filter(Lz, 2.0) - ndimage.gaussian_filter(Lz, 8.0)
    stars = ndimage.binary_dilation(dog > 4 * sd / (2 * math.sqrt(math.pi) * 2.0), iterations=6)
    # extended emission: heavy smoothing of the star-free image
    w = (valid & ~stars).astype(np.float32)
    big = ndimage.gaussian_filter(np.where(valid & ~stars, L, 0), 24) / np.maximum(ndimage.gaussian_filter(w, 24), 1e-3)
    big = big - np.median(big[valid])
    noise_big = sd / (2 * math.sqrt(math.pi) * 24)
    neb = valid & (big > 30 * noise_big)       # the object itself, not the faint large-scale structure
    lab, n = ndimage.label(neb)
    centre, radius = None, None
    if n:
        peaks = ndimage.maximum(big, lab, range(1, n + 1))       # the brightest object, not the widest patch
        k = int(np.argmax(peaks)) + 1
        obj = lab == k
        yy, xx = np.nonzero(obj)
        centre = (float(xx.mean()), float(yy.mean()))
        radius = float(math.sqrt(obj.sum() / math.pi))
        neb = obj
    return valid, stars, neb, centre, radius, L, sd


def bright_stars(co, r_iso: int = 45) -> list[tuple[int, int]]:
    """Bright (peak > 15 sigma), isolated stars of the coadd luminance: no other source above 30 % of the
    star's peak/4 (Gaussian-smoothed) beyond 12 px within r_iso px."""
    L = co.sci.sum(0)
    sd = float(np.sqrt(np.median(co.var.sum(0))))
    pk = (L == ndimage.maximum_filter(L, 41)) & (L > 15 * sd)
    ys, xs = np.nonzero(pk)
    H, W = L.shape
    R = 50
    ok = (ys > R) & (xs > R) & (ys < H - R) & (xs < W - R)
    Y, X = np.mgrid[-r_iso:r_iso + 1, -r_iso:r_iso + 1]
    r = np.hypot(Y, X)
    keep = []
    for y, x in zip(ys[ok], xs[ok]):
        cut = L[y - r_iso:y + r_iso + 1, x - r_iso:x + r_iso + 1]
        if np.max(np.where(r > 12, ndimage.gaussian_filter(cut, 2), 0)) < 0.3 * L[y, x] / 4:
            keep.append((int(y), int(x)))
    return keep


def star_rings(sc, stars: list[tuple[int, int]], sd_sum: float) -> dict:
    """Dark rings round bright stars in the restored luminance: the lowest 3-px annulus mean between 6
    and 40 px, relative to the median beyond 40 px, in units of the noise of a 30-pixel mean."""
    Ls = sc.sci.sum(0) if "L" not in sc.channels else sc.sci[sc.channels.index("L")] * 3
    R = 50
    Y, X = np.mgrid[-R:R + 1, -R:R + 1]
    r = np.hypot(Y, X)
    d = []
    for y, x in stars:
        a = Ls[y - R:y + R + 1, x - R:x + R + 1]
        far = np.median(a[r > 40])
        d.append(min(np.mean(a[(r >= k) & (r < k + 3)]) - far for k in range(6, 40, 3)) / (sd_sum / math.sqrt(30)))
    d = np.array(d)
    return {"n_stars": int(d.size), "median_sigma": round(float(np.median(d)), 2),
            "p10_sigma": round(float(np.percentile(d, 10)), 2), "frac_below_minus5": round(float(np.mean(d < -5)), 3)}


def measure(out_dir: str, masks, eta: float, bright=None, sd_sum: float = 1.0) -> dict:
    co = read_record(os.path.join(out_dir, "coadd_linear.fits"))
    valid, stars, neb, centre, radius, _, _ = masks
    g = _gains(co)
    res: dict = {}
    rj = json.load(open(os.path.join(out_dir, "run.json")))
    res["wall_time_s"] = rj.get("wall_time_s")
    for e in rj["provenance"]["entries"]:
        if e["stage"].startswith("pass2.coadd"):
            res["null_coadd"] = e["params_inferred"]["null_coadd"]
        if e["stage"].startswith("stage2.var_calibration"):
            res.setdefault("var_calibration", {})[e["stage"]] = e["params_inferred"]
        if e["stage"].startswith("stage2.stack_surface"):
            res.setdefault("stack_surface", {})[e["stage"]] = e["params_inferred"]
    sky = valid & ~stars & ~ndimage.binary_dilation(neb, iterations=60)
    L = sum(g.get(c, 1.0) * co.sci[i] for i, c in enumerate(co.channels)) / len(co.channels)
    for i, c in enumerate(co.channels):
        sd = np.sqrt(np.maximum(co.var[i], 1e-30))
        z = (co.sci[i] / sd)[sky]
        q02, q16, q50 = np.percentile(z, [2.275, 15.866, 50])
        res.setdefault("blank_sky", {})[c] = {"z_sigma_lower_tail": round(float(q16 - q02), 4),
                                              "median_sigma": round(float(q50), 4)}
        # flatness: 64-px block medians of the masked sky
        img = np.where(sky, co.sci[i], np.nan)
        B = 64
        H, W = img.shape
        blk = img[: H // B * B, : W // B * B].reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3).reshape(H // B, W // B, -1)
        cnt = np.isfinite(blk).sum(-1)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(np.where(cnt[..., None] > B * B // 4, blk, np.nan), axis=-1)
        sdp = float(np.sqrt(np.median(co.var[i][sky])))
        res.setdefault("flatness_block64_rms_sigma", {})[c] = round(float(np.nanstd(med)) / sdp, 4)
    # moat: azimuthal means of the luminance around the nebula, in units of the ring mean's noise
    if centre is not None:
        H, W = L.shape
        yy, xx = np.mgrid[0:H, 0:W]
        rr = np.hypot(xx - centre[0], yy - centre[1])
        sdL = float(np.sqrt(np.median(sum(g.get(c, 1.0) ** 2 * co.var[k] for k, c in enumerate(co.channels))[sky]))
                    / len(co.channels))
        outer = sky & (rr > 3 * radius) & (rr < 4 * radius)
        ref = float(np.median(L[outer])) if outer.sum() > 100 else 0.0
        prof = []
        for f0 in np.arange(1.1, 3.0, 0.1):
            ring = valid & ~stars & (rr >= f0 * radius) & (rr < (f0 + 0.1) * radius)
            if ring.sum() > 50:
                prof.append((round(float(f0), 2), (float(np.mean(L[ring])) - ref) / (sdL / math.sqrt(ring.sum()))))
        res["moat"] = {"centre_xy": [round(centre[0], 1), round(centre[1], 1)], "radius_px": round(radius, 1),
                       "min_ring_sigma": round(min(p[1] for p in prof), 2) if prof else None,
                       "profile_sigma": [(a, round(b, 1)) for a, b in prof]}
    sp = os.path.join(out_dir, f"science_eta{eta:g}.fits")
    if os.path.exists(sp):
        sc = read_record(sp)
        for e in sc.meta.entries:
            if e.stage.startswith("stage3.restore"):
                res["chi2_nu"] = e.params_inferred.get("chi2_nu")
                res["output_fwhm_px"] = e.params_inferred.get("output_fwhm_px")
            if e.stage == "stage3.psf":
                res["coadd_psf_fwhm_px"] = e.params_inferred.get("fwhm_px")
        if bright:
            res["bright_star_rings"] = star_rings(sc, bright, sd_sum)
        # faint-nebula colour: science planes vs the calibrated coadd, smoothed, where the nebula is
        # 2-20 sigma per pixel in the coadd luminance
        if centre is not None and {"R", "G", "B"} <= set(sc.channels):
            sm = lambda a: ndimage.gaussian_filter(np.where(valid & ~stars, a, 0), 4) / \
                np.maximum(ndimage.gaussian_filter((valid & ~stars).astype(np.float32), 4), 1e-3)
            cal = {c: sm(g[c] * co.sci[co.channels.index(c)]) for c in "RGB"}
            scs = {c: sm(sc.sci[sc.channels.index(c)]) for c in "RGB"}
            Lc = (cal["R"] + cal["G"] + cal["B"]) / 3
            sdL = float(np.sqrt(np.median(sum(g[c] ** 2 * co.var[co.channels.index(c)] for c in "RGB")[sky])) / 3)
            out = {}
            for lo, hi in ((2, 5), (5, 20), (20, 1e9)):
                sel = ndimage.binary_dilation(neb, iterations=20) & ~stars & (Lc > lo * sdL) & (Lc < hi * sdL)
                if sel.sum() < 200:
                    continue
                band = {}
                for a in ("R", "B"):
                    r_co = float(np.median(cal[a][sel] / cal["G"][sel]))
                    r_sc = float(np.median(scs[a][sel] / np.maximum(scs["G"][sel], 1e-30)))
                    band[f"{a}/G_coadd"] = round(r_co, 4)
                    band[f"{a}/G_science"] = round(r_sc, 4)
                    band[f"{a}/G_error_pct"] = round(100 * (r_sc / r_co - 1), 2)
                band["n_px"] = int(sel.sum())
                out[f"{lo}-{hi if hi < 1e8 else 'inf'}_sigma"] = band
            res["nebula_colour_vs_coadd"] = out
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--eta", type=float, default=0.5)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    co0 = read_record(os.path.join(a.runs[0], "coadd_linear.fits"))
    masks = _masks(co0)
    stars = bright_stars(co0)
    sd_sum = float(np.sqrt(np.median(co0.var.sum(0))))
    out = {r: measure(r, masks, a.eta, stars, sd_sum) for r in a.runs}
    text = json.dumps(out, indent=1)
    if a.json:
        open(a.json, "w").write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
