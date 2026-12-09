"""Truth-aligned quality metrics for a simulated session (book §2.1; declared in bench/METRICS.md).

Everything here reads only the products a run writes (coadd_linear.fits, science_eta*.fits,
display_eta*.tif, run.json) and the simulator's truth (truth/truth.fits, truth/truth.json), so the
same code scores any version of the pipeline on identical inputs (book §9.2: "every method should
receive identical inputs").

The coadd is on the reference frame's grid, which is in general not the truth grid (frame 0): the
truth catalogue is matched to stars measured in the coadd and an affine map fitted. Fluxes are
compared through one scale g per channel and product (coadd units per true e- of a frame-0
exposure), measured on bright, isolated, unsaturated stars; every flux metric is relative to it.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct

import numpy as np
from astropy.io import fits
from scipy import ndimage
from scipy.spatial import cKDTree

from ..contract import MaskBit, read_record
from ..register.match import register
from ..register.transform import PolyTransform

SAT_E = (65535 - 500) * 1.4          # simulator full well in e- (bias 500 ADU, gain 1.4), see sim.SimConfig


# --------------------------------------------------------------------------- small helpers

def read_tiff16(path: str) -> tuple[np.ndarray, str]:
    """(H, W, C) float in [0, 1] and the ImageDescription of a MERIDIAN 16-bit TIFF."""
    b = open(path, "rb").read()
    ifd = struct.unpack_from("<I", b, 4)[0]
    n = struct.unpack_from("<H", b, ifd)[0]
    tags, desc = {}, ""
    for i in range(n):
        code, typ, cnt = struct.unpack_from("<HHI", b, ifd + 2 + 12 * i)
        raw = b[ifd + 2 + 12 * i + 8: ifd + 2 + 12 * i + 12]
        val = struct.unpack("<H", raw[:2])[0] if typ == 3 else struct.unpack("<I", raw)[0]
        tags[code] = val
        if code == 270:
            desc = b[val: val + cnt].split(b"\0")[0].decode("ascii", "replace") if cnt > 4 else raw[:cnt].decode()
    w, h, spp, off = tags[256], tags[257], tags[277], tags[273]
    a = np.frombuffer(b, "<u2", w * h * spp, off).reshape(h, w, spp)
    return a.astype(np.float32) / 65535, desc


def _moffat_alpha(fwhm: float, beta: float) -> float:
    return fwhm / (2 * math.sqrt(2 ** (1 / beta) - 1))


def _ring_stats(img: np.ndarray, x: float, y: float, r0: float, r1: float):
    h, w = img.shape
    R = int(math.ceil(r1)) + 1
    xi, yi = int(round(x)), int(round(y))
    if xi - R < 0 or yi - R < 0 or xi + R >= w or yi + R >= h:
        return None
    win = img[yi - R: yi + R + 1, xi - R: xi + R + 1]
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(xx + xi - x, yy + yi - y)
    sel = (rr >= r0) & (rr < r1) & np.isfinite(win)
    return win[sel] if sel.any() else None


def _aperture(img: np.ndarray, x: np.ndarray, y: np.ndarray, r: float, r_in: float, r_out: float):
    """Aperture sums with a local median background; NaN where the stamp leaves the image."""
    out = np.full(len(x), np.nan)
    for k, (a, b) in enumerate(zip(x, y)):
        ap = _ring_stats(img, a, b, 0, r)
        bg = _ring_stats(img, a, b, r_in, r_out)
        if ap is None or bg is None:
            continue
        out[k] = ap.sum() - np.median(bg) * ap.size
    return out


def _centroid(img: np.ndarray, x: float, y: float, sig: float, it: int = 6):
    h, w = img.shape
    R = int(math.ceil(3 * sig)) + 1
    for _ in range(it):
        xi, yi = int(round(x)), int(round(y))
        if xi - R - 4 < 0 or yi - R - 4 < 0 or xi + R + 4 >= w or yi + R + 4 >= h:
            return None
        win = img[yi - R: yi + R + 1, xi - R: xi + R + 1].astype(float)
        if not np.isfinite(win).all():
            return None
        win = win - np.median(img[yi - R - 4: yi + R + 5, xi - R - 4: xi + R + 5])
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1] + 0.0
        g = np.exp(-((xx + xi - x) ** 2 + (yy + yi - y) ** 2) / (2 * sig * sig))
        wt = np.clip(win, 0, None) * g
        s = wt.sum()
        if s <= 0:
            return None
        x, y = xi + (wt * xx).sum() / s, yi + (wt * yy).sum() / s
    return x, y


def _stack_psf(img: np.ndarray, x: np.ndarray, y: np.ndarray, half: int) -> np.ndarray | None:
    """Mean of sub-pixel-recentred, flux-normalized stamps (local median background removed)."""
    acc, n = np.zeros((2 * half + 1, 2 * half + 1)), 0
    for a, b in zip(x, y):
        xi, yi = int(round(a)), int(round(b))
        if xi - half - 6 < 0 or yi - half - 6 < 0 or xi + half + 6 >= img.shape[1] or yi + half + 6 >= img.shape[0]:
            continue
        big = img[yi - half - 6: yi + half + 7, xi - half - 6: xi + half + 7].astype(float)
        if not np.isfinite(big).all():
            continue
        big = ndimage.shift(big - np.median(big[:4]), (yi - b, xi - a), order=3, mode="nearest")
        st = big[6:-6, 6:-6]
        s = st.sum()
        if s > 0:
            acc += st / s
            n += 1
    return acc / n if n >= 3 else None


def _fwhm(stamp: np.ndarray) -> float:
    """FWHM from the area above half maximum of a centred stamp (bilinear-upsampled 4x)."""
    up = ndimage.zoom(stamp, 4, order=1)
    return float(2 * math.sqrt((up >= 0.5 * up.max()).sum() / 16 / math.pi))


def _matched(img, x, y, K, kern=None, bg: float | None = None):
    """Matched-filter flux a = sum K (img - local bg), K = P / sum P^2, the background being the median of
    a 5-px ring outside the kernel. kern(dx, dy) gives K at a sub-pixel offset (the data are not
    resampled, which would smooth them); without it K is used as is at the nearest pixel."""
    half = K.shape[0] // 2
    out = np.full(len(x), np.nan)
    for k, (a, b) in enumerate(zip(x, y)):
        xi, yi = int(round(a)), int(round(b))
        if xi - half - 8 < 0 or yi - half - 8 < 0 or xi + half + 8 >= img.shape[1] or yi + half + 8 >= img.shape[0]:
            continue
        big = img[yi - half - 8: yi + half + 9, xi - half - 8: xi + half + 9].astype(float)
        if not np.isfinite(big).all():
            continue
        if bg is None:
            ring = np.concatenate([big[:5].ravel(), big[-5:].ravel(), big[5:-5, :5].ravel(), big[5:-5, -5:].ravel()])
            st = big[8:-8, 8:-8] - np.median(ring)
        else:
            st = big[8:-8, 8:-8] - bg
        Kk = kern(a - xi, b - yi) if kern is not None else K
        out[k] = (Kk * st).sum()
    return out


def _robust_std(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


# --------------------------------------------------------------------------- truth on the coadd grid

class Truth:
    def __init__(self, raw_dir: str):
        with fits.open(os.path.join(raw_dir, "truth", "truth.fits")) as h:
            st = h["STARS"].data
            self.channels = [n[5:] for n in st.columns.names if n.startswith("FLUX_")]
            ts = 2.0 if h[0].header["OSC"] else 1.0
            self.osc = bool(h[0].header["OSC"])
            sh = 0.5 if self.osc else 0.0
            self.xr = np.asarray(st["X"], float) * ts + sh          # frame-0 raw pixel coordinates
            self.yr = np.asarray(st["Y"], float) * ts + sh
            self.flux = {c: np.asarray(st[f"FLUX_{c}"], float) * ts * ts for c in self.channels}  # e-, F = 1
        self.meta = json.load(open(os.path.join(raw_dir, "truth", "truth.json")))
        self.W, self.H = self.meta["width"], self.meta["height"]
        self.total = sum(self.flux.values())

    def sampling(self, c: str) -> float:
        return {"R": 0.25, "G": 0.5, "B": 0.25}[c] if self.osc else 1.0

    def crlb_sigma(self, c: str) -> float:
        """Cramer-Rao flux sigma (e- of a frame-0 exposure) of a faint point source, background-limited,
        over every exposure of the session (book Eq. 2.1)."""
        m = self.meta
        beta = m["beta"]
        info = 0.0
        for f in m["frames"]:
            a = _moffat_alpha(f["fwhm"], beta)
            neff = math.pi * a * a * (2 * beta - 1) / (beta - 1) ** 2
            var = m["sky_e"] * f["F"] * m["sky_mult"][c] + m["dark_current"] * m["exptime"] + m["read_noise"] ** 2
            info += f["F"] ** 2 * self.sampling(c) / (neff * var)
        return 1.0 / math.sqrt(info)

    def peak_e(self) -> np.ndarray:
        """Brightest per-pixel signal (e-) a star reaches in the best-seeing frame, any channel."""
        beta = self.meta["beta"]
        a = _moffat_alpha(self.meta["seeing_ref"], beta)
        frac = (beta - 1) / (math.pi * a * a)
        cmax = np.max([self.flux[c] for c in self.channels], axis=0)
        return cmax * frac + self.meta["sky_e"] * 1.1


def _align(t: Truth, L: np.ndarray, valid: np.ndarray, s_c: float, fwhm_guess: float):
    """Affine map truth raw coords -> coadd pixels, and the matched star positions measured in L."""
    from ..detect.stars import detect_stars
    det = detect_stars(np.nan_to_num(np.where(valid, L, np.nan), nan=float(np.nanmedian(L))), k_sigma=10,
                       max_stars=400)
    ok = ~det.saturated
    dxy = np.column_stack([det.x[ok], det.y[ok]])[np.argsort(-det.flux[ok])]
    inside = (t.xr > 15) & (t.xr < t.W - 15) & (t.yr > 15) & (t.yr < t.H - 15) & (t.peak_e() < 0.5 * SAT_E)
    order = np.argsort(-t.total * inside)
    txy = np.column_stack([t.xr, t.yr])[order[:200]] / s_c
    reg = register(txy, dxy, n_bright=40, tol_px=2.0, max_order=1)
    T = reg.forward
    # refine on windowed centroids of every unsaturated, isolated truth star that lands on the image
    px, py = T(t.xr / s_c, t.yr / s_c)
    sig = fwhm_guess / 2.3548
    src, dst = [], []
    for k in np.nonzero(inside)[0]:
        c = _centroid(L, px[k], py[k], sig)
        if c is not None and math.hypot(c[0] - px[k], c[1] - py[k]) < 1.5:
            src.append((t.xr[k] / s_c, t.yr[k] / s_c))
            dst.append(c)
    src, dst = np.array(src), np.array(dst)
    T = PolyTransform.fit(src, dst, 1)
    return T


# --------------------------------------------------------------------------- the metrics

def _moffat_kernel(fwhm: float, beta: float, half: int):
    """kern(dx, dy): matched filter P / sum P^2 of a circular Moffat centred at (dx, dy)."""
    from ..psf.moffat import moffat_stamp
    a = _moffat_alpha(fwhm, beta)

    def kern(dx, dy):
        P = moffat_stamp(np.eye(2) / a ** 2, beta, half, dx, dy, oversample=5)
        P = P / P.sum()
        return P / (P * P).sum()
    return kern


def _fit_moffat_stars(img: np.ndarray, X, Y, half: int) -> tuple[float, float]:
    """Circular Moffat (FWHM, beta) fitted jointly to bright isolated stars at their known sub-pixel
    positions, each with a free flux and background (no resampling of the data)."""
    from scipy.optimize import least_squares
    from ..psf.moffat import moffat_stamp
    stamps, offs = [], []
    for a, b in zip(X, Y):
        xi, yi = int(round(a)), int(round(b))
        if xi - half < 0 or yi - half < 0 or xi + half >= img.shape[1] or yi + half >= img.shape[0]:
            continue
        st = img[yi - half: yi + half + 1, xi - half: xi + half + 1].astype(float)
        if np.isfinite(st).all():
            stamps.append(st.ravel())
            offs.append((a - xi, b - yi))
    if len(stamps) < 3:
        raise ValueError(f"too few stars to fit a PSF ({len(stamps)})")
    D = np.array(stamps)

    def resid(p):
        fw, beta = p
        al = _moffat_alpha(fw, beta)
        out = []
        for d, (dx, dy) in zip(D, offs):
            m = moffat_stamp(np.eye(2) / al ** 2, beta, half, dx, dy, oversample=5).ravel()
            A = np.column_stack([m, np.ones_like(m)])
            coef, *_ = np.linalg.lstsq(A, d, rcond=None)
            out.append((d - A @ coef) / max(float(d.max() - np.median(d)), 1e-30))   # fixed per-star weight
        return np.concatenate(out)
    st0 = (D - np.median(D, axis=1, keepdims=True)).sum(0).reshape(2 * half + 1, 2 * half + 1)
    r = least_squares(resid, x0=[max(_fwhm(st0), 1.0), 3.0], bounds=([0.8, 1.3], [4 * half, 12.0]))
    return float(r.x[0]), float(r.x[1])


def _star_model(X, Y, flux, fwhm: float, beta: float, H: int, W: int) -> np.ndarray:
    """Sum of Moffat stars of the given total fluxes on an (H, W) grid, out to where they fade below
    1e-5 of their peak (bright stars) or 8 FWHM."""
    alpha = _moffat_alpha(fwhm, beta)
    out = np.zeros((H, W))
    pk = (beta - 1) / (math.pi * alpha ** 2)
    for k in np.nonzero((X > -60) & (X < W + 60) & (Y > -60) & (Y < H + 60) & (flux > 0))[0]:
        R = int(min(80, max(4 * fwhm, alpha * math.sqrt(max((flux[k] * pk / 1e-3) ** (1 / beta) - 1, 0)))))
        xi, yi = int(round(X[k])), int(round(Y[k]))
        y0, y1, x0, x1 = max(0, yi - R), min(H, yi + R + 1), max(0, xi - R), min(W, xi + R + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        r2 = (xx - X[k]) ** 2 + (yy - Y[k]) ** 2
        out[y0:y1, x0:x1] += flux[k] * pk * (1 + r2 / alpha ** 2) ** (-beta)
    return out


def snr_efficiency(img, valid, t: Truth, c: str, X, Y, iso, fwhm: float, scene_e, sd_pix: float):
    """(eta_SNR, faint-star flux bias in per cent) of one channel (book §2.1 metric 1).

    scene_e: every truth star (Moffat) plus the nebula, in true e- per image pixel. The matched filter's
    noise is its spread at random positions where that scene contributes less than 3% of the filter's
    noise (so neither stars nor nebula count as noise); the flux scale g comes from bright isolated
    stars. Checked on single calibrated simulated frames, where it gives 1 within a few per cent."""
    snr_est = t.flux[c] / (sd_pix * 2 * fwhm)
    bright = iso & (snr_est > np.percentile(snr_est[iso], 50)) if iso.sum() >= 6 else iso
    half = int(math.ceil(3 * fwhm))
    fw_b = _fit_moffat_stars(img, X[bright], Y[bright], half)   # an empirical filter's noise would cost SNR
    kern = _moffat_kernel(*fw_b, half)
    K = kern(0.0, 0.0)
    from scipy.signal import fftconvolve
    a_st = _matched(img, X[bright], Y[bright], K, kern)               # first pass, local background
    g = float(np.nanmedian(a_st / t.flux[c][bright]))
    resp = fftconvolve(np.nan_to_num(scene_e) * g, K[::-1, ::-1], mode="same")   # filter response to truth
    sig_white = sd_pix * math.sqrt(float((K * K).sum()))
    ok = valid & (np.abs(resp) < 0.03 * sig_white)
    ok = ndimage.binary_erosion(ok, iterations=2) & ndimage.binary_erosion(valid, iterations=half + 9)
    py, px = np.nonzero(ok)
    if py.size < 50:
        raise ValueError(f"snr_efficiency: only {py.size} empty positions")
    rng = np.random.default_rng(0)
    pick = rng.choice(py.size, size=min(800, py.size), replace=False)
    # one background level for the whole image (the coadd is background-subtracted; a local estimate
    # would add its own noise to the measurement)
    bg0 = float(np.nanmedian(img[ok]))
    a_st = _matched(img, X[bright], Y[bright], K, kern, bg=bg0)
    g = float(np.nanmedian(a_st / t.flux[c][bright]))
    sig_a = _robust_std(_matched(img, px[pick].astype(float), py[pick].astype(float), K, bg=bg0))
    sig_f = sig_a / g
    eta = round(t.crlb_sigma(c) / sig_f, 4)
    if os.environ.get("MERIDIAN_BENCH_DEBUG"):
        print(f"[snr_eff {c}] fit fwhm,beta {fw_b}, g {g:.4f}, sig_a {sig_a:.3f}, white {sig_white:.3f}, "
              f"n_bright {int(bright.sum())}")
    # faint stars (SNR 5-20, isolated): matched-filter flux against truth
    snr = t.flux[c] / sig_f
    faint = iso & (snr > 5) & (snr < 20)
    bias = None
    if faint.sum() >= 8:
        a_f = _matched(img, X[faint], Y[faint], K, kern, bg=bg0)
        bias = round(100 * (float(np.nanmedian(a_f / (g * t.flux[c][faint]))) - 1), 2)
    return eta, bias, int(py.size)


def evaluate(raw_dir: str, out_dir: str, eta: float = 0.5) -> dict:
    t = Truth(raw_dir)
    co = read_record(os.path.join(out_dir, "coadd_linear.fits"))
    chans = list(co.channels)
    H, W = co.shape
    s_c = t.W / W                                    # raw pixels per coadd pixel
    mask = co.mask if co.mask.ndim == 2 else np.bitwise_or.reduce(co.mask, axis=0)
    bad = MaskBit.NO_COVERAGE | MaskBit.EDGE
    valid = ((mask & np.uint16(bad)) == 0) & np.isfinite(co.sci).all(0)
    L = np.nansum(co.sci, axis=0)
    beta = t.meta["beta"]

    # coadd FWHM first (needed to align and to size apertures): from the brightest detections
    from ..detect.stars import detect_stars
    det = detect_stars(np.nan_to_num(L), k_sigma=20, max_stars=60)
    keep = ~det.saturated
    st0 = _stack_psf(L, det.x[keep][:40], det.y[keep][:40], 12)
    fwhm_guess = _fwhm(st0) if st0 is not None else 3.0
    T = _align(t, L, valid, s_c, fwhm_guess)
    X, Y = T(t.xr / s_c, t.yr / s_c)                  # every truth star on the coadd grid

    on = (X > 20) & (X < W - 20) & (Y > 20) & (Y < H - 20)
    on &= np.array([valid[int(round(b)), int(round(a))] if 0 <= int(round(a)) < W and 0 <= int(round(b)) < H
                    else False for a, b in zip(X, Y)])
    unsat = t.peak_e() < 0.5 * SAT_E
    sat = t.peak_e() > SAT_E
    # far from the nebula blobs: their gradient biases a local-annulus background
    sc_raw = s_c
    neb_far = np.ones(len(X), bool)
    Ti = PolyTransform.fit(np.column_stack([X, Y]), np.column_stack([t.xr, t.yr]), 1)   # coadd -> raw
    for bx, by, s, amp in t.meta["blobs"]:
        neb_far &= np.hypot(t.xr - bx, t.yr - by) > 3 * s

    # star model and nebula truth on the coadd grid (for masks and LSB)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    rx, ry = Ti(xx.ravel(), yy.ravel())
    rx, ry = rx.reshape(H, W), ry.reshape(H, W)
    s_psf_raw = fwhm_guess * sc_raw / 2.3548
    neb = {}
    for c in chans:
        m = np.zeros((H, W))
        for bx, by, s, amp in t.meta["blobs"]:
            se = math.sqrt(s * s + s_psf_raw ** 2)
            m += amp * t.meta["neb_color"][c] * (s / se) ** 2 * np.exp(-((rx - bx) ** 2 + (ry - by) ** 2) / (2 * se * se))
        neb[c] = m                                      # e- per raw pixel per frame-0 exposure
    alpha = _moffat_alpha(fwhm_guess, beta)
    star_mod = np.zeros((H, W))                       # sum of unit-peak-normalized Moffats x flux (e-, raw)
    for k in np.nonzero(((X > -30) & (X < W + 30) & (Y > -30) & (Y < H + 30)))[0]:
        R = int(min(60, max(8, 4 * fwhm_guess * (1 + math.log10(max(t.total[k], 1) / 1e3)))))
        xi, yi = int(round(X[k])), int(round(Y[k]))
        y0, y1, x0, x1 = max(0, yi - R), min(H, yi + R + 1), max(0, xi - R), min(W, xi + R + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        r2 = (xx[y0:y1, x0:x1] - X[k]) ** 2 + (yy[y0:y1, x0:x1] - Y[k]) ** 2
        star_mod[y0:y1, x0:x1] += t.total[k] / (sc_raw ** 2) * (beta - 1) / (math.pi * alpha ** 2) * \
            (1 + r2 / alpha ** 2) ** (-beta)

    r_ap, r_in, r_out = 2.5 * fwhm_guess, 3.5 * fwhm_guess, 5.0 * fwhm_guess
    # isolation: neighbours add less than 1% to the star's background-subtracted aperture flux
    def _own(k):
        R = int(math.ceil(r_out)) + 1
        xi, yi = int(round(X[k])), int(round(Y[k]))
        ys, xs = np.mgrid[yi - R: yi + R + 1, xi - R: xi + R + 1].astype(float)
        r2 = (xs - X[k]) ** 2 + (ys - Y[k]) ** 2
        own = t.total[k] / sc_raw ** 2 * (beta - 1) / (math.pi * alpha ** 2) * (1 + r2 / alpha ** 2) ** (-beta)
        return xi, yi, R, own, np.sqrt(r2)
    iso = np.zeros(len(X), bool)
    for k in range(len(X)):
        if not (r_out + 2 < X[k] < W - r_out - 2 and r_out + 2 < Y[k] < H - r_out - 2):
            continue
        xi, yi, R, own, rr = _own(k)
        oth = star_mod[yi - R: yi + R + 1, xi - R: xi + R + 1] - own
        ap_, an_ = rr < r_ap, (rr >= r_in) & (rr < r_out)
        c = (oth[ap_].sum() - np.median(oth[an_]) * ap_.sum()) / max(own[ap_].sum(), 1e-30)
        iso[k] = abs(c) < 0.01
    res: dict = {"grid": {"shape": [H, W], "raw_px_per_coadd_px": round(s_c, 3)},
                 "coadd": {"fwhm_px": round(fwhm_guess, 3), "fwhm_raw_px": round(fwhm_guess * s_c, 3)}}

    sel_phot = iso & on & unsat & neb_far
    g, sd_pix = {}, {}
    for i, c in enumerate(chans):
        img = co.sci[i].astype(float)
        sd_pix[c] = float(np.sqrt(np.nanmedian(co.var[i][valid])))
        ap = _aperture(img, X[sel_phot], Y[sel_phot], r_ap, r_in, r_out)
        f = t.flux[c][sel_phot]
        snr = ap / (sd_pix[c] * math.sqrt(math.pi) * r_ap)
        br = np.isfinite(ap) & (snr > 50)
        g[c] = float(np.median(ap[br] / f[br])) if br.sum() >= 5 else float("nan")
    res["coadd"]["n_phot_stars"] = int(sel_phot.sum())

    # M1: point-source SNR efficiency against the CRLB, per channel
    eta_snr, phot_lin = {}, {}
    for i, c in enumerate(chans):
        # the star model in this channel's true e- per coadd pixel
        sm_c = _star_model(X, Y, t.flux[c] / s_c ** 2, fwhm_guess, beta, H, W)
        try:
            eta_snr[c], phot_lin[c], _ = snr_efficiency(co.sci[i].astype(float), valid, t, c, X, Y, sel_phot,
                                                        fwhm_guess, sm_c + neb[c] * s_c * s_c, sd_pix[c])
        except ValueError as e:
            res.setdefault("notes", []).append(f"M1 {c}: {e}")
    res["M1_eta_snr"] = eta_snr
    res["M1_faint_flux_bias_pct"] = phot_lin

    # M2: low-surface-brightness bias and background flatness (coadd)
    lsb, bgoff, flat = {}, {}, {}
    for i, c in enumerate(chans):
        img = co.sci[i].astype(float)
        nm = neb[c] * g[c] * s_c * s_c                       # truth nebula in coadd units
        smask = star_mod * g[c] < 0.1 * sd_pix[c]
        sel = valid & smask & (nm > 1 * sd_pix[c]) & (nm < 5 * sd_pix[c])
        if sel.sum() > 200:
            lsb[c] = round(100 * float((img[sel] - nm[sel]).sum() / nm[sel].sum()), 2)
        bl = valid & smask & (nm < 0.05 * sd_pix[c])
        bgoff[c] = round(float(np.median(img[bl])) / sd_pix[c], 4)
        # 16x16 block medians of the residual over blank sky, in units of per-pixel sigma
        rr = np.where(bl, img - nm, np.nan)
        nb = 16
        hb, wb = H // nb, W // nb
        blk = rr[:hb * nb, :wb * nb].reshape(hb, nb, wb, nb).transpose(0, 2, 1, 3).reshape(hb, wb, -1)
        cnt = np.isfinite(blk).sum(-1)
        med = np.nanmedian(np.where(cnt[..., None] > nb * nb // 3, blk, np.nan), axis=-1)
        flat[c] = round(float(np.nanstd(med)) / sd_pix[c], 4)
    res["M2_lsb_bias_pct"] = lsb
    res["M2_blank_sky_offset_sigma"] = bgoff
    res["M2_bg_block_rms_sigma"] = flat

    # M4: astrometric residual of the coadd (raw pixels)
    cens = [(_centroid(L, X[k], Y[k], fwhm_guess / 2.3548), k) for k in np.nonzero(sel_phot)[0]]
    d = np.array([math.hypot(cc[0] - X[k], cc[1] - Y[k]) for cc, k in cens if cc is not None])
    snrk = np.array([t.total[k] for cc, k in cens if cc is not None])
    brk = snrk > np.percentile(snrk, 50) if snrk.size else snrk
    res["M4_astrometric_rms_raw_px"] = round(float(np.sqrt(np.mean(d[brk] ** 2))) * s_c, 4) if d.size else None

    # M5: colour (only with R, G, B)
    if {"R", "G", "B"} <= set(chans):
        ix = {c: chans.index(c) for c in chans}
        res["M5_channel_scale_err_pct"] = {"R/G": round(100 * (g["R"] / g["G"] - 1), 2),
                                           "B/G": round(100 * (g["B"] / g["G"] - 1), 2)}
        aps = {c: _aperture(co.sci[ix[c]].astype(float), X, Y, r_ap, r_in, r_out) / g[c] for c in "RGB"}
        snr_min = np.min([aps[c] / (sd_pix[c] / g[c] * math.sqrt(math.pi) * r_ap) for c in "RGB"], axis=0)
        sel = iso & on & unsat & neb_far & (snr_min > 30)
        err = []
        for a, b in (("R", "G"), ("B", "G")):
            e = np.log((aps[a] / aps[b]) / (t.flux[a] / t.flux[b]))[sel]
            err.append(np.abs(e[np.isfinite(e)]))
        res["M5_star_colour_err_pct"] = round(100 * float(np.median(np.concatenate(err))), 3) if sel.sum() >= 5 else None
        # saturated stars: colour of the halo annulus (2-4 FWHM) against truth
        ssel = sat & on & iso
        if ssel.sum() >= 2:
            ring = {c: np.array([np.nanmedian(_ring_stats(co.sci[ix[c]].astype(float), a, b, 2 * fwhm_guess,
                                                            4 * fwhm_guess)) if _ring_stats(co.sci[ix[c]], a, b, 0, 4 * fwhm_guess) is not None else np.nan
                                 for a, b in zip(X[ssel], Y[ssel])]) / g[c] for c in "RGB"}
            e = [np.abs(np.log((ring[a] / ring["G"]) / (t.flux[a][ssel] / t.flux["G"][ssel]))) for a in "RB"]
            res["M5_saturated_halo_colour_err_pct"] = round(100 * float(np.nanmedian(np.concatenate(e))), 3)

    # M6: noise whiteness of the coadd on blank sky
    white = {}
    for i, c in enumerate(chans):
        img = co.sci[i].astype(float)
        nm = neb[c] * g[c] * s_c * s_c
        bl = valid & (star_mod * g[c] < 0.02 * sd_pix[c]) & (nm < 0.02 * sd_pix[c])
        z = np.where(bl, (img - nm) / np.sqrt(np.maximum(co.var[i], 1e-30)), np.nan)
        zc = z - np.nanmedian(z)
        lag = []
        for ax in (0, 1):
            a, b = (zc[:-1], zc[1:]) if ax == 0 else (zc[:, :-1], zc[:, 1:])
            ok = np.isfinite(a) & np.isfinite(b)
            lag.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
        # variance of k x k box sums against the sum of per-pixel variances (1 for white noise)
        ratios = {}
        for k in (4, 8):
            hb, wb = H // k, W // k
            blk = zc[:hb * k, :wb * k].reshape(hb, k, wb, k).transpose(0, 2, 1, 3).reshape(hb, wb, -1)
            full = np.isfinite(blk).all(-1)
            if full.sum() > 30:
                sums = blk[full].sum(-1)
                ratios[k] = round(float(_robust_std(sums) ** 2 / (k * k * _robust_std(zc[np.isfinite(zc)]) ** 2)), 3)
        white[c] = {"z_std": round(_robust_std(zc[np.isfinite(zc)]), 3), "lag1_y": round(lag[0], 4),
                    "lag1_x": round(lag[1], 4), "box_var_ratio": ratios}
    res["M6_noise_whiteness"] = white

    # M3: the restored science image
    sp = os.path.join(out_dir, f"science_eta{eta:g}.fits")
    if os.path.exists(sp):
        sci = read_record(sp)
        sch = list(sci.channels)
        Ls = sci.sci[sch.index("L")].astype(float) if "L" in sch else sci.sci[0].astype(float)
        sdL = float(np.sqrt(np.nanmedian(sci.var[sch.index("L") if "L" in sch else 0][valid])))
        bright = sel_phot & (t.total / max(t.total[sel_phot].max(), 1) > 0) & \
            (t.total > np.percentile(t.total[sel_phot], 70))
        Ps = _stack_psf(Ls, X[bright], Y[bright], 12)
        Pc = _stack_psf(L, X[bright], Y[bright], 12)
        m3 = {"fwhm_coadd_px": round(_fwhm(Pc), 3) if Pc is not None else None,
              "fwhm_science_px": round(_fwhm(Ps), 3) if Ps is not None else None}
        # ellipticity from second moments of the stacked science PSF
        if Ps is not None:
            yy2, xx2 = np.mgrid[-12:13, -12:13]
            w = np.clip(Ps, 0, None) * (np.hypot(xx2, yy2) < 3 * fwhm_guess)
            mxx, myy, mxy = (w * xx2 * xx2).sum() / w.sum(), (w * yy2 * yy2).sum() / w.sum(), (w * xx2 * yy2).sum() / w.sum()
            tr_, det_ = mxx + myy, mxx * myy - mxy * mxy
            l1 = tr_ / 2 + math.sqrt(max(tr_ * tr_ / 4 - det_, 0))
            l2 = tr_ / 2 - math.sqrt(max(tr_ * tr_ / 4 - det_, 0))
            m3["ellipticity"] = round(1 - math.sqrt(max(l2, 1e-12) / l1), 4)
        # Gibbs troughs around stars: deepest annular mean (1-5 FWHM) below the local background,
        # in units of that annulus' noise; unsaturated bright stars and saturated stars separately
        for name, sel in (("bright", sel_phot & (t.total > np.percentile(t.total[sel_phot], 85))),
                          ("saturated", sat & on & iso)):
            depth, rel = [], []
            for a, b in zip(X[sel], Y[sel]):
                bgv = _ring_stats(Ls, a, b, 6 * fwhm_guess, 8 * fwhm_guess)
                if bgv is None:
                    continue
                bg = np.median(bgv)
                worst = 0.0
                for r0 in np.arange(1.0, 5.0, 0.5) * fwhm_guess:
                    v = _ring_stats(Ls, a, b, r0, r0 + 0.5 * fwhm_guess)
                    if v is None or v.size < 4:
                        continue
                    z = (np.mean(v) - bg) / (sdL / math.sqrt(v.size))
                    worst = min(worst, z)
                depth.append(-worst)
            if depth:
                m3[f"trough_sigma_{name}_median"] = round(float(np.median(depth)), 2)
                m3[f"trough_over_3sigma_{name}_frac"] = round(float(np.mean(np.array(depth) > 3)), 3)
                m3[f"n_{name}"] = len(depth)
        # flux conservation of the restoration (per colour channel present in both)
        cons = {}
        for c in chans:
            if c in sch:
                # a 5-FWHM aperture holds the flux of both the coadd and the sharper restored star
                R5, R6, R8 = 5 * fwhm_guess, 6 * fwhm_guess, 8 * fwhm_guess
                a1 = _aperture(sci.sci[sch.index(c)].astype(float), X[sel_phot], Y[sel_phot], R5, R6, R8)
                a0 = _aperture(co.sci[chans.index(c)].astype(float), X[sel_phot], Y[sel_phot], R5, R6, R8)
                ok = np.isfinite(a1) & np.isfinite(a0) & (a0 > 180 * R5 * sd_pix[c])   # SNR > 100 in the aperture
                if ok.sum() >= 5:
                    cons[c] = round(100 * (float(np.median(a1[ok] / a0[ok])) - 1), 3)
        m3["flux_change_pct"] = cons
        for e in sci.meta.entries:
            if e.stage.startswith("stage3.restore"):
                m3["chi2_nu"] = e.params_inferred.get("chi2_nu")
        # LSB bias in the restored colour channels (relative to each channel's own star scale)
        lsb_s = {}
        for c in chans:
            if c not in sch:
                continue
            img = sci.sci[sch.index(c)].astype(float)
            a1 = _aperture(img, X[sel_phot], Y[sel_phot], r_ap, r_in, r_out)
            f = t.flux[c][sel_phot]
            ok = np.isfinite(a1) & (a1 > 50 * sd_pix[c])
            if ok.sum() < 5:
                continue
            gs = float(np.median(a1[ok] / f[ok]))
            nm = neb[c] * gs * s_c * s_c
            sel = valid & (star_mod * gs < 0.1 * sd_pix[c]) & (nm > sd_pix[c]) & (nm < 5 * sd_pix[c])
            if sel.sum() > 200:
                lsb_s[c] = round(100 * float((img[sel] - nm[sel]).sum() / nm[sel].sum()), 2)
        m3["lsb_bias_pct"] = lsb_s
        res["M3_science"] = m3

    # display: star colour fidelity (core and 1-2.5 FWHM ring) and dark rings around stars
    dp = os.path.join(out_dir, f"display_eta{eta:g}.tif")
    if os.path.exists(dp) and {"R", "G", "B"} <= set(chans):
        disp, desc = read_tiff16(dp)
        m = re.search(r"crop y=(\d+):(\d+) x=(\d+):(\d+)", desc)
        oy, ox = (int(m.group(1)), int(m.group(3))) if m else (0, 0)
        Dx, Dy = X - ox, Y - oy
        out_d = {}
        for name, sel in (("bright", sel_phot & (t.total > np.percentile(t.total[sel_phot], 70))),
                          ("saturated", sat & iso & on)):
            col = {"core": [], "ring": []}
            truth_rg = []
            ring_dark = []
            for k in np.nonzero(sel)[0]:
                a, b = Dx[k], Dy[k]
                bgs = [ _ring_stats(disp[..., j], a, b, 6 * fwhm_guess, 8 * fwhm_guess) for j in range(3)]
                if any(v is None for v in bgs):
                    continue
                bg = np.array([np.median(v) for v in bgs])
                for reg_, (r0, r1) in (("core", (0, 0.6 * fwhm_guess)), ("ring", (1.0 * fwhm_guess, 2.5 * fwhm_guess))):
                    v = np.array([np.mean(_ring_stats(disp[..., j], a, b, r0, r1)) for j in range(3)]) - bg
                    col[reg_].append(v)
                truth_rg.append([t.flux["R"][k] / t.flux["G"][k], t.flux["B"][k] / t.flux["G"][k]])
                lum = disp.mean(-1)
                bgl = float(np.mean(bg))
                worst = 0.0
                for r0 in np.arange(1.0, 5.0, 0.5) * fwhm_guess:
                    v = _ring_stats(lum, a, b, r0, r0 + 0.5 * fwhm_guess)
                    if v is not None:
                        worst = min(worst, float(np.mean(v)) - bgl)
                ring_dark.append(-worst)
            if not truth_rg:
                continue
            tr_ = np.array(truth_rg)
            entry = {"n": len(truth_rg)}
            for reg_ in ("core", "ring"):
                v = np.array(col[reg_])
                with np.errstate(divide="ignore", invalid="ignore"):
                    lr = np.log(np.clip(v[:, [0, 2]], 1e-6, None) / np.clip(v[:, [1]], 1e-6, None) / tr_)
                lr = lr - np.nanmedian(lr, axis=0)            # one white balance for all stars
                entry[f"colour_err_{reg_}_pct"] = round(100 * float(np.nanmedian(np.abs(lr))), 2)
            entry["dark_ring_permille_median"] = round(1000 * float(np.median(ring_dark)), 2)
            entry["dark_ring_permille_max"] = round(1000 * float(np.max(ring_dark)), 2)
            out_d[name] = entry
        res["display_stars"] = out_d

    rj = json.load(open(os.path.join(out_dir, "run.json")))
    res["wall_time_s"] = rj.get("wall_time_s")
    res["frames_accepted"] = {g_: sum(1 for f in fr if f["ok"]) for g_, fr in rj["frames"].items()}
    for e in rj["provenance"]["entries"]:
        if e["stage"].startswith("pass2.osc_sampling"):
            res["osc_sampling"] = e["impl"]
    return res
