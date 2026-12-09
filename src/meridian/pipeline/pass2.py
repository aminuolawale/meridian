"""Pass 2: fused out-of-core tile streaming and proper coaddition (book §8.2; DESIGN §6.2).

For each 256x256 core tile (plus halo) of the output grid, every accepted frame's
matching raw rectangle is read, calibrated, resampled onto the tile, background-
subtracted and flux-normalized; samples are rejected and substituted per pixel;
then the tile is coadded in the Fourier domain. No calibrated or registered frame
is ever written to disk.

OSC sessions (book §8.2): the R, G1, G2, B photosites are four sparse streams drizzled
onto a sky grid at the sensor's native resolution, without demosaicking. Each output
pixel takes, from each frame, the one photosite whose area contains it (a point
kernel): no photosite is shared between output pixels, so per-frame noise stays white,
and each frame supplies one colour per output pixel. Dithering must put every colour
on every output pixel often enough; `bayer_drizzle_coverage` checks that first, and
without it Pass 2 falls back to 2x2 superpixels on the half-resolution channel grid.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from ..calib.calibrate import calibrated_cfa, calibrated_channels, load_masters
from ..coadd.proper import ProperCoadd
from ..contract.mask import MaskBit
from ..core.parallel import parallel_map
from ..io.frames import bayer_offsets, read_data
from ..psf.moffat import moffat_stamp
from ..reject.robust import tukey_reject
from .memory import GIB, TileGeometry, pass2_concurrent_tiles, pass2_tile_bytes
from .pass1 import GlobalModel, GroupModel

PSF_HALF = 16
BOX12 = np.array([1 / 24, 22 / 24, 1 / 24])     # discrete kernel with variance 1/12 px^2
REJECT_K = 4.0
REJECT_MODEL_REL_ERR = 0.03
REJECT_CHUNK = 8192          # pixels per rejection block
# Bayer drizzle needs each colour on each output pixel in at least DRIZZLE_MIN_SAMPLES frames (the
# rejection's minimum) on all but DRIZZLE_MAX_LOW_FRAC of the pixels, and no systematic lock of colour to
# pixel parity: the median share of a colour must be at least DRIZZLE_MIN_SHARE of what an even dither
# gives (1/4 of the frames for R and B, 1/2 for G). An undithered session gives each pixel one colour.
DRIZZLE_MIN_SAMPLES = 5
DRIZZLE_MAX_LOW_FRAC = 0.01
DRIZZLE_MIN_SHARE = 0.5

_GM: GlobalModel | None = None
_OUT: dict[str, Any] = {}


@dataclass
class CoaddProduct:
    group: str
    channels: list[str]
    sci: np.ndarray            # (C, H, W) e- per flux-reference exposure
    var: np.ndarray            # (C, H, W)
    mask: np.ndarray           # (H, W) uint16
    coverage: np.ndarray       # (H, W) float32: fraction of total weight that covered each pixel
    tile_psf: dict[tuple[int, int], np.ndarray]
    tile_stats: list[dict[str, Any]]
    gain: float
    FR: np.ndarray             # (C,) flux scale of the coadd at full coverage
    geometry: TileGeometry
    notes: list[str] = field(default_factory=list)
    scale: int = 1             # output pixels per Pass 1 (channel-grid) pixel: 2 for Bayer drizzle
    bayer_coverage: dict[str, Any] | None = None


def _open_outputs(spec: dict[str, Any], mode: str) -> dict[str, Any]:
    """Output mosaics as memory maps. Workers reopen them by path (mode r+): a pickled memmap
    would arrive as a private copy and the tile writes would be lost."""
    mm = np.lib.format.open_memmap
    out = {"geom": spec["geom"], "scale": spec["scale"], "shape": spec["shape"]}
    for k, (path, dtype, shape) in spec["files"].items():
        out[k] = mm(path, mode, dtype, shape) if mode == "w+" else mm(path, mode)
    return out


def _init(gm: GlobalModel, specs: dict[str, dict[str, Any]]) -> None:
    global _GM, _OUT
    _GM = gm
    _OUT = {name: _open_outputs(spec, "r+") for name, spec in specs.items()}


def _tile_task(args: tuple) -> dict[str, Any]:
    gname, ty, tx = args
    gm = _GM
    group = gm.groups[gname]
    out = _OUT[gname]
    geom: TileGeometry = out["geom"]
    H, W = gm.ref_shape                 # Pass 1 (channel) grid: registration, PSF and background live here
    s_out = out["scale"]
    drizzle = s_out == 2
    Ho, Wo = out["shape"]               # output grid
    core, halo = geom.core, geom.halo
    T = geom.buffered
    y0, x0 = ty * core - halo, tx * core - halo
    yy, xx = np.mgrid[y0: y0 + T, x0: x0 + T].astype(np.float64)
    if drizzle:
        # native pixel X is at (X - 0.5) / 2 on the superpixel grid (superpixel i spans photosites 2i, 2i+1)
        xx, yy = (xx - 0.5) / 2, (yy - 0.5) / 2
        offs = bayer_offsets(group.bayer)
        CIDX = np.zeros((2, 2), np.intp)
        for ci, cname in enumerate(group.channels):
            for dy, dx in offs[cname]:
                CIDX[dy, dx] = ci
        nsc = np.array([math.sqrt(len(offs[cname])) for cname in group.channels])
    else:
        nsc = np.ones(len(group.channels))
    ph = PSF_HALF * s_out
    xn = 2 * xx / max(W - 1, 1) - 1
    yn = 2 * yy / max(H - 1, 1) - 1
    masters = load_masters(group.masters_dir)
    frames = group.accepted
    C = len(group.channels)
    M = len(frames)
    X = np.full((C, M, T, T), np.nan, dtype=np.float32)
    # Running fill-in values for pixels that end up with no valid sample: the brightest saturated
    # sample (star cores), and the mean of masked samples (pixels next to masked ones).
    SATMAX = np.full((C, T, T), -np.inf, dtype=np.float32)
    MSUM = np.zeros((C, T, T), dtype=np.float64)
    MCNT = np.zeros((C, T, T), dtype=np.float32)
    FLAT = np.ones((M, T, T), dtype=np.float32)        # resampled flat, for the source-noise term
    SATN = np.zeros((T, T), dtype=np.int32)    # frames saturated at the pixel
    COVN = np.zeros((T, T), dtype=np.int32)    # frames covering the pixel
    GEO = np.zeros((M, T, T), dtype=bool)       # frame m covers the pixel geometrically (masked or not)
    resampled = np.ones(M, bool)
    # Sky pedestal left in V (= (I - B)/F) for each frame and channel, in reference units: the frame-mean
    # sky minus the part of it the background model B already removes. Shot noise of the sky is in the
    # measured per-frame sigma, so only signal above this pedestal adds a source term to the variance.
    PED = np.zeros((C, M), dtype=np.float64)
    zero = np.zeros(1)
    psfs = []
    g = group.gain.gain
    tcx, tcy = float(xx[T // 2, T // 2]), float(yy[T // 2, T // 2])
    for m, p in enumerate(frames):
        info = group.infos[p.index]
        fx, fy = p.reg.inverse(xx.ravel(), yy.ravel())
        fx, fy = fx.reshape(T, T), fy.reshape(T, T)
        h, w = p.shape
        bx0, bx1 = int(math.floor(np.nanmin(fx))) - 4, int(math.ceil(np.nanmax(fx))) + 5
        by0, by1 = int(math.floor(np.nanmin(fy))) - 4, int(math.ceil(np.nanmax(fy))) + 5
        bx0, by0 = max(bx0, 0), max(by0, 0)
        bx1, by1 = min(bx1, w), min(by1, h)
        cfx, cfy = p.reg.inverse(np.array([tcx]), np.array([tcy]))
        J = p.reg.forward.jacobian(float(cfx[0]), float(cfy[0]))
        Qr = p.psf.Q_ref(float(np.clip(cfx[0], 0, w - 1)), float(np.clip(cfy[0], 0, h - 1)), J)
        # output coordinates are s_out times the channel grid's: Q scales by 1/s_out^2
        psfs.append(moffat_stamp(Qr / s_out ** 2, p.psf.beta, ph))
        resampled[m] = not (gname == gm.ref_group and p.index == gm.ref_index)
        if drizzle:
            # nearest photosite on the raw grid; its colour is fixed by its row and column parity
            with np.errstate(invalid="ignore"):
                ix = np.floor(2 * fx + 1.0)
                iy = np.floor(2 * fy + 1.0)
            fin = np.isfinite(ix) & np.isfinite(iy)
            if not fin.any():
                continue
            hn, wn = 2 * h, 2 * w
            bx0 = max(int(ix[fin].min()) - 2, 0) & ~1
            by0 = max(int(iy[fin].min()) - 2, 0) & ~1
            bx1 = min(int(ix[fin].max()) + 3, wn)
            by1 = min(int(iy[fin].max()) + 3, hn)
            if bx1 - bx0 < 8 or by1 - by0 < 8:
                continue
            sec = (slice(by0, by1), slice(bx0, bx1))
            raw = read_data(info, sec)
            I, flat, mask = calibrated_cfa(raw, masters, sec, info.saturation_adu)
            del raw
            inside = fin & (ix >= bx0) & (ix < bx1) & (iy >= by0) & (iy < by1)
            li = np.where(inside, ix - bx0, 0).astype(np.intp)
            lj = np.where(inside, iy - by0, 0).astype(np.intp)
            vals = np.where(inside, I[lj, li], np.nan)
            # dilation by 2 photosites = 1 superpixel, as on the channel grid; clipped star cores much wider
            badw = ndimage.binary_dilation(mask != 0, iterations=2)[lj, li] | ~inside
            satw = ((mask & np.uint16(MaskBit.SATURATED)) != 0)[lj, li] & inside
            col = CIDX[(lj + by0) % 2, (li + bx0) % 2]
            GEO[m] = inside
            FLAT[m] = np.where(inside, np.maximum(flat[lj, li], 0.05), 1.0)
            chan = [np.where(col == c, vals, np.nan) for c in range(C)]
            del I, flat, mask
        else:
            if bx1 - bx0 < 8 or by1 - by0 < 8:
                continue
            f = 2 if group.bayer else 1
            sec = (slice(by0 * f, by1 * f), slice(bx0 * f, bx1 * f))
            raw = read_data(info, sec)
            I, flat, mask = calibrated_channels(raw, masters, group.bayer, sec, info.saturation_adu)
            coords = [fy - by0, fx - bx0]
            bad = ndimage.binary_dilation(mask != 0)
            badw = ndimage.map_coordinates(bad.astype(np.float32), coords, order=0, mode="constant", cval=1.0) > 0
            satw = ndimage.map_coordinates(((mask & np.uint16(MaskBit.SATURATED)) != 0).astype(np.float32), coords,
                                           order=0, mode="constant", cval=0.0) > 0
            GEO[m] = np.isfinite(fx) & (fx >= bx0) & (fx < bx1 - 1) & (fy >= by0) & (fy < by1 - 1)
            FLAT[m] = np.maximum(ndimage.map_coordinates(flat.mean(0), coords, order=1, mode="nearest"), 0.05)
            chan = [ndimage.map_coordinates(I[c], coords, order=3, mode="constant", cval=np.nan) for c in range(C)]
        SATN += satw
        COVN += GEO[m]
        for c in range(C):
            v = chan[c]
            Fm = p.flux_scale[c]
            bgfit = group.background[c]
            bm = group.bg_index[p.index]
            B = Fm * bgfit.evaluate(bm, xn, yn, p.par_angle)
            PED[c, m] = (p.sky[c] - Fm * float(np.ravel(bgfit.evaluate(bm, zero, zero, p.par_angle))[0])) / Fm
            v = v - B
            vf = v / Fm
            fin = np.isfinite(vf)
            SATMAX[c] = np.where(satw & fin, np.maximum(SATMAX[c], vf), SATMAX[c])
            mb = badw & fin
            MSUM[c][mb] += vf[mb]
            MCNT[c][mb] += 1
            v[badw] = np.nan
            X[c, m] = v / Fm

    cs = slice(halo, halo + core)
    ys, xs = ty * core, tx * core
    ye, xe = min(ys + core, Ho), min(xs + core, Wo)
    ny, nx = ye - ys, xe - xs
    stats: dict[str, Any] = {"tile": [ty, tx], "frames": M}
    rej_any = np.zeros((T, T), bool)
    lowconf = np.zeros((T, T), bool)
    satfill = np.zeros((T, T), bool)     # filled from clipped samples: a lower bound, with no colour
    # coverage: fraction of the total weight whose frame has a usable sample at the pixel, in any
    # colour (in drizzle mode a frame supplies one colour per output pixel)
    w_all = np.array([p.flux_scale[0] ** 2 / (p.noise[0] * nsc[0]) ** 2 for p in frames])
    FIN = np.isfinite(X).any(axis=0)
    cov_frac = (np.tensordot(w_all, FIN.astype(np.float32), axes=1) / max(float(w_all.sum()), 1e-30))
    covered = (cov_frac > 0).ravel()
    del FIN
    FR_list = []
    for c in range(C):
        Fc = np.array([p.flux_scale[c] for p in frames], dtype=np.float32)
        # per-sample noise: a superpixel G averages two photosites, so one photosite has sqrt(2) times its sigma
        sig = np.array([p.noise[c] * nsc[c] for p in frames], dtype=np.float32)
        V = X[c].reshape(M, -1)
        fl = FLAT.reshape(M, -1)
        ped = PED[c].astype(np.float32)[:, None]
        # Rejection runs on blocks of pixels so its temporaries stay small whatever the tile and frame count
        # (book §8.3: the memory model counts the frame stack, not full-stack float64 work arrays).
        N = V.shape[1]
        mu = np.empty(N, np.float32)
        rej = np.zeros((M, N), bool)
        for j0 in range(0, N, REJECT_CHUNK):
            j1 = min(N, j0 + REJECT_CHUNK)
            Vc, flc = V[:, j0:j1], fl[:, j0:j1]
            above = np.maximum(np.nan_to_num(Vc) - ped, 0)
            # sky + read noise (measured per frame; it scales as 1/flat across the field, the measured sigma
            # being that of a median, flat = 1, pixel), the source's own shot noise (I - sky)/(g flat), and a
            # model-error term proportional to the signal: seeing, registration and flux-scale differences
            # between frames make bright structure disagree by a few per cent, which is not an outlier
            var_c = sig[:, None] ** 2 / flc + above * Fc[:, None] / (np.float32(g) * flc)
            var_c += (above * np.float32(REJECT_MODEL_REL_ERR) * Fc[:, None]) ** 2
            S = np.sqrt(var_c) / Fc[:, None]
            del var_c, above
            mu[j0:j1], rej[:, j0:j1] = tukey_reject(Vc, S, k=REJECT_K)
            del S
        valid = np.isfinite(V) & ~rej
        rej_any |= rej.any(0).reshape(T, T)
        stats[f"rejected_frac_{group.channels[c]}"] = float(rej.sum() / max(np.isfinite(V).sum(), 1))
        mu_f = np.where(np.isfinite(mu), mu, 0.0)
        # star cores saturated in every frame: no measurement exists, but a hole renders as a black
        # core. Fill with the (lower-bound) saturated level; the pixel stays flagged SATURATED.
        none_valid = ~np.isfinite(mu)
        gap = np.zeros(T * T, bool)
        if none_valid.any():
            sat_level = SATMAX[c].ravel()
            masked_mean = (MSUM[c] / np.maximum(MCNT[c], 1)).ravel()
            fill_sat = none_valid & np.isfinite(sat_level)
            fill_mask = none_valid & ~fill_sat & (MCNT[c].ravel() > 0)
            mu_f = np.where(fill_sat, sat_level, np.where(fill_mask, masked_mean, mu_f))
            lowconf |= fill_mask.reshape(T, T)
            satfill |= fill_sat.reshape(T, T)
            # covered, but no frame put this colour here (sparse dithering in drizzle mode): interpolate
            # from neighbouring pixels of the same colour and flag it
            gap = none_valid & ~fill_sat & ~fill_mask & covered
            if gap.any():
                known = (~gap & ~none_valid | fill_sat | fill_mask).reshape(T, T).astype(np.float32)
                num = ndimage.gaussian_filter(mu_f.reshape(T, T) * known, 1.0)
                den = ndimage.gaussian_filter(known, 1.0)
                mu_f = np.where(gap, (num / np.maximum(den, 1e-6)).ravel(), mu_f)
                lowconf |= gap.reshape(T, T)
        # Drizzle mode coadds in the pixel domain: the inverse-variance weighted mean of each pixel's valid
        # samples. Zackay-Ofek needs complete frames with independent noise; a sparse stream filled with the
        # common substituted location is neither, and its Fourier combination smooths and correlates the
        # noise (measured: z std 0.64, lag-1 0.19 on a simulated session).
        pc = None if drizzle else ProperCoadd((T, T))
        NUMP = np.zeros(T * T)       # drizzle: sum a_m F_m V_m over valid samples
        PMIX = np.zeros((2 * ph + 1, 2 * ph + 1))
        Fv, sv = Fc.astype(np.float64), sig.astype(np.float64)
        wsum = np.zeros(T * T)       # sum F^2/sigma^2 over valid samples
        NUL = np.zeros(T * T)        # drizzle mode: pixel-domain null coadd numerator
        NULV = np.zeros(T * T)       # and its noise variance
        A = np.zeros(T * T)          # sum a_m F_m, a_m = F_m / sigma_m^2 the coadd's weight
        Bbg = np.zeros(T * T)        # sum a_m^2 sigma_m(px)^2
        Bsrc = np.zeros(T * T)       # sum a_m^2 F_m / (g flat_m(px)): multiplies the source flux
        # signs alternate down the weight order (each adjacent pair randomly oriented), so the
        # signed weights nearly cancel and nebulae leak into the null far less than with free signs
        rng_s = np.random.default_rng(1_000_003 * ty + tx)
        order = np.argsort(-(Fv ** 2 / sv ** 2))
        signs = np.empty(M)
        for i in range(0, M, 2):
            flip = rng_s.choice([-1.0, 1.0])
            signs[order[i]] = flip
            if i + 1 < M:
                signs[order[i + 1]] = -flip
        if drizzle:
            # Each pixel has its own subset of frames (one colour per frame per pixel; neighbouring pixels
            # get complementary subsets for G), so frame-wide signs do not cancel the signal pixel by pixel.
            # Pair the valid samples of each pixel down the weight order, + then -; an unpaired last one
            # is left out.
            vo = valid[order]
            rk = np.cumsum(vo, axis=0, dtype=np.int32)
            used = vo & (rk <= 2 * (rk[-1] // 2))
            sg_o = np.where(used, np.where(rk % 2 == 1, 1, -1), 0).astype(np.int8)
            SG = np.empty_like(sg_o)
            SG[order] = sg_o
            del vo, rk, used, sg_o
        for m in range(M):
            vm = valid[m]
            a = Fv[m] / sv[m] ** 2
            if drizzle:
                NUMP += a * Fv[m] * np.where(vm, V[m], 0.0)
                # a resampled frame's photosite lands anywhere within +-1/2 px of the pixel centre:
                # a one-pixel box blur, variance 1/12 px^2 per axis
                pm = ndimage.convolve1d(ndimage.convolve1d(psfs[m], BOX12, 0), BOX12, 1) if resampled[m] else psfs[m]
                PMIX += a * Fv[m] * pm
            else:
                x = np.where(valid[m], V[m], mu_f) * Fv[m]
                pc.add(x.reshape(T, T), psfs[m], float(Fv[m]), float(sv[m]), bool(resampled[m]), float(signs[m]))
            wsum += vm * Fv[m] ** 2 / sv[m] ** 2
            if drizzle:
                NUL += SG[m] * a * Fv[m] * np.where(vm, V[m] - PED[c][m], 0.0)
                NULV += (SG[m] != 0) * a * a * sv[m] ** 2 / fl[m]
            A += vm * a * Fv[m]
            Bbg += vm * a * a * sv[m] ** 2 / fl[m]
            Bsrc += vm * a * a * Fv[m] / (g * fl[m])
        if drizzle:
            Av = A.reshape(T, T)
            img = np.where(Av > 0, NUMP.reshape(T, T) / np.maximum(Av, 1e-300), mu_f.reshape(T, T)).astype(np.float32)
            psf_r = (PMIX / PMIX.sum()).astype(np.float32)
            FR = float(np.sqrt((Fv ** 2 / sv ** 2).sum()))
        else:
            img, psf_r, FR = pc.result(ph)
        FR_list.append(FR)
        wsum2 = wsum.reshape(T, T)
        w_m = Fv ** 2 / sv ** 2
        ped_ref = float((w_m * PED[c]).sum() / w_m.sum())
        s_pos = np.maximum(img - ped_ref, 0)
        A2 = A.reshape(T, T)
        var = np.where(A2 > 0, (Bbg.reshape(T, T) + s_pos * Bsrc.reshape(T, T)) / np.maximum(A2 * A2, 1e-300), np.inf)
        if gap.any():
            # interpolated pixels: the variance of their neighbours, doubled
            ok = np.isfinite(var)
            num = ndimage.gaussian_filter(np.where(ok, var, 0), 1.0)
            den = ndimage.gaussian_filter(ok.astype(np.float64), 1.0)
            var = np.where(gap.reshape(T, T), 2 * num / np.maximum(den, 1e-6), var)
        out["sci"][c, ys:ye, xs:xe] = (img[cs, cs][:ny, :nx] * g)
        out["var"][c, ys:ye, xs:xe] = np.minimum(var[cs, cs][:ny, :nx] * g * g, 1e30)
        if c == 0 or C == 1:
            stats["psf"] = psf_r
        # Whiteness and variance calibration on the null coadd (book metric 6). Its normalized
        # values should have unit variance and no pixel-to-pixel correlation.
        if drizzle:
            # each frame fills three quarters (R, B) or half (G) of its pixels with the substituted
            # location, so the Fourier null would mix common signal into every frame; the sparse
            # streams' null is formed on the valid samples alone
            # in units of the coadd's own noise, so the test below reads it like the Fourier null
            zn = np.where(NULV > 0, NUL / np.sqrt(np.maximum(NULV, 1e-300)), 0.0).reshape(T, T)
            null = zn * np.sqrt(Bbg.reshape(T, T) / np.maximum(A2 * A2, 1e-300))
        else:
            null = pc.null_image()
        # remove the O(1/sqrt(M)) leak of the sky pedestal and large-scale signal before testing
        null = null - ndimage.gaussian_filter(null, 8)
        var_bg = Bbg.reshape(T, T) / np.maximum(A2 * A2, 1e-300)
        z = null / np.sqrt(np.maximum(var_bg, 1e-30))
        zc = z[cs, cs][:ny, :nx]
        # exclude sources: with few frames the sign-flipped stars do not cancel exactly
        sig_img = (img - ped_ref) / np.sqrt(np.maximum(var, 1e-30))
        src_px = ndimage.maximum_filter(ndimage.gaussian_filter(sig_img, 1.0) > 1.5, size=7)
        q = (np.abs(zc) < 5) & (cov_frac[cs, cs][:ny, :nx] > 0.9) & ~src_px[cs, cs][:ny, :nx]
        if q.sum() > 1000:
            zz = np.where(q, zc, 0)
            stats[f"lag1_x_{group.channels[c]}"] = float((zz[:, 1:] * zz[:, :-1]).sum() / max((zz * zz).sum(), 1e-30))
            stats[f"lag1_y_{group.channels[c]}"] = float((zz[1:] * zz[:-1]).sum() / max((zz * zz).sum(), 1e-30))
            stats[f"bg_rms_norm_{group.channels[c]}"] = float(np.sqrt((zz * zz).sum() / q.sum()))
    m_out = np.zeros((T, T), dtype=np.uint16)
    m_out[rej_any] |= np.uint16(MaskBit.SUBSTITUTED)
    # saturated in the coadd: at least half of the covering frames saturated (a satellite or a
    # cosmic ray saturating one frame is an outlier the rejection already handled)
    SAT = ((SATN > 0) & (2 * SATN >= np.maximum(COVN, 1))) | satfill
    m_out[SAT] |= np.uint16(MaskBit.SATURATED)
    m_out[lowconf & ~SAT] |= np.uint16(MaskBit.LOW_CONFIDENCE)
    filled = SAT | lowconf
    # EDGE is geometric: few frames cover the pixel (mosaic and dither borders). A pixel the frames
    # cover but whose samples were mostly masked (next to saturated cores, hot pixels) has data of
    # lower weight, not an edge: LOW_CONFIDENCE.
    geo_frac = np.tensordot(w_all, GEO.astype(np.float32), axes=1) / max(float(w_all.sum()), 1e-30)
    m_out[(geo_frac < 0.5) & (cov_frac > 0) & ~filled] |= np.uint16(MaskBit.EDGE)
    m_out[(geo_frac >= 0.5) & (cov_frac < 0.5) & (cov_frac > 0) & ~filled] |= np.uint16(MaskBit.LOW_CONFIDENCE)
    m_out[(cov_frac <= 0) & ~filled] |= np.uint16(MaskBit.NO_COVERAGE)
    out["mask"][ys:ye, xs:xe] = m_out[cs, cs][:ny, :nx]
    out["coverage"][ys:ye, xs:xe] = cov_frac[cs, cs][:ny, :nx]
    stats["FR"] = FR_list
    return stats


def bayer_drizzle_coverage(gm: GlobalModel, group: GroupModel, ny: int = 9, nx: int = 13) -> dict[str, Any]:
    """Does the dither put every colour on every output pixel often enough (book §8.2)? Tested on a grid
    of 2x2 output-pixel blocks across the field: for each frame, the colour of the photosite nearest each
    output pixel. Returns {"ok", "min_share", "min_samples", ...}."""
    H, W = gm.ref_shape
    offs = bayer_offsets(group.bayer)
    cidx = np.zeros((2, 2), np.intp)
    for ci, cname in enumerate(group.channels):
        for dy, dx in offs[cname]:
            cidx[dy, dx] = ci
    share = np.array([len(offs[c]) / 4 for c in group.channels])
    Y0, X0 = np.meshgrid(np.round(np.linspace(0.08, 0.92, ny) * (2 * H - 2)),
                         np.round(np.linspace(0.08, 0.92, nx) * (2 * W - 2)), indexing="ij")
    Yo = (Y0.ravel()[:, None] + np.array([0, 0, 1, 1])).ravel()
    Xo = (X0.ravel()[:, None] + np.array([0, 1, 0, 1])).ravel()
    xx, yy = (Xo - 0.5) / 2, (Yo - 0.5) / 2
    C = len(group.channels)
    counts = np.zeros((C, Xo.size))
    n_cov = np.zeros(Xo.size)
    for p in group.accepted:
        fx, fy = p.reg.inverse(xx, yy)
        h, w = p.shape
        with np.errstate(invalid="ignore"):
            ix, iy = np.floor(2 * fx + 1.0), np.floor(2 * fy + 1.0)
            ok = np.isfinite(ix) & np.isfinite(iy) & (ix >= 0) & (iy >= 0) & (ix < 2 * w) & (iy < 2 * h)
        col = cidx[np.where(ok, iy, 0).astype(np.intp) % 2, np.where(ok, ix, 0).astype(np.intp) % 2]
        for c in range(C):
            counts[c] += ok & (col == c)
        n_cov += ok
    if n_cov.max() < 4 * DRIZZLE_MIN_SAMPLES:
        return {"ok": False, "min_share": 0.0, "low_fraction": 1.0,
                "reason": f"{int(n_cov.max())} frames are too few to put every colour on every pixel"}
    use = n_cov >= 0.5 * n_cov.max()
    ratio = counts[:, use] / (share[:, None] * n_cov[use][None, :])
    med_share = np.median(ratio, axis=1)
    low = (counts[:, use] < DRIZZLE_MIN_SAMPLES).any(axis=0)
    low_frac = float(low.mean())
    ok = low_frac <= DRIZZLE_MAX_LOW_FRAC and float(med_share.min()) >= DRIZZLE_MIN_SHARE
    worst = group.channels[int(np.argmin(med_share))]
    out = {"ok": bool(ok), "test_pixels": int(use.sum()), "low_fraction": round(low_frac, 4),
           "median_share": {c: round(float(v), 3) for c, v in zip(group.channels, med_share)},
           "min_samples": int(counts[:, use].min())}
    if ok:
        out["reason"] = (f"dithering puts every colour on every tested output pixel ({100 * low_frac:.1f}% with "
                         f"fewer than {DRIZZLE_MIN_SAMPLES} samples of a colour)")
    else:
        out["reason"] = (f"dithering does not spread the colours over the pixels: {100 * low_frac:.1f}% of tested "
                         f"output pixels get fewer than {DRIZZLE_MIN_SAMPLES} samples of some colour, median share "
                         f"of {worst} {float(med_share.min()):.2f} of an even dither")
    return out


def run_pass2(gm: GlobalModel, work_dir: str, workers: int, mem_bytes: int, log: list[str],
              progress=print, drizzle: bool = True) -> dict[str, CoaddProduct]:
    H, W = gm.ref_shape
    products: dict[str, CoaddProduct] = {}
    specs: dict[str, dict[str, Any]] = {}
    outs: dict[str, Any] = {}
    plan: dict[str, dict[str, Any]] = {}
    for name, group in gm.groups.items():
        # drizzle doubles the grid of the reference group; with a mono group in the session the grids differ
        all_osc = all(g.bayer for g in gm.groups.values())
        cov = bayer_drizzle_coverage(gm, group) if (group.bayer and drizzle and all_osc) else None
        s_out = 2 if (cov is not None and cov["ok"]) else 1
        if group.bayer:
            if cov is None:
                log.append(f"[{name}] OSC: Bayer drizzle disabled; 2x2 superpixels at half resolution")
            elif s_out == 2:
                log.append(f"[{name}] OSC: Bayer-lattice drizzle at native resolution: {cov['reason']}")
            else:
                log.append(f"[{name}] OSC: falling back to 2x2 superpixels at half resolution: {cov['reason']}")
        max_fwhm = max(p.fwhm for p in group.accepted)
        geom = TileGeometry.for_psf_radius(min(PSF_HALF * s_out, int(math.ceil(2 * max_fwhm * s_out))))
        Ho, Wo = H * s_out, W * s_out
        plan[name] = {"scale": s_out, "geom": geom, "coverage": cov}
        C = len(group.channels)
        d = os.path.join(work_dir, f"coadd_{name}")
        os.makedirs(d, exist_ok=True)
        specs[name] = {"geom": geom, "scale": s_out, "shape": (Ho, Wo), "files": {
            "sci": (os.path.join(d, "sci.npy"), np.float32, (C, Ho, Wo)),
            "var": (os.path.join(d, "var.npy"), np.float32, (C, Ho, Wo)),
            "mask": (os.path.join(d, "mask.npy"), np.uint16, (Ho, Wo)),
            "coverage": (os.path.join(d, "coverage.npy"), np.float32, (Ho, Wo)),
        }}
        outs[name] = _open_outputs(specs[name], "w+")
    for name, group in gm.groups.items():
        M, C = len(group.accepted), len(group.channels)
        geom, s_out = plan[name]["geom"], plan[name]["scale"]
        Ho, Wo = specs[name]["shape"]
        nty, ntx = math.ceil(Ho / geom.core), math.ceil(Wo / geom.core)
        admit = pass2_concurrent_tiles(M, C, mem_bytes, geom=geom)
        n_work = max(1, min(workers, admit))
        if admit == 0:
            log.append(f"[{name}] one tile of {M} frames x {C} channels exceeds the memory budget; "
                       "running one tile at a time anyway (frame-chunked rejection is not implemented)")
        mode = " Bayer drizzle," if s_out == 2 else (" superpixels," if group.bayer else "")
        progress(f"Pass 2 [{name}]:{mode} {Wo}x{Ho} output, {nty * ntx} tiles of {geom.core}px "
                 f"(+{geom.halo}px halo), {M} frames x {C} channel(s), {n_work} concurrent tile(s) of "
                 f"~{pass2_tile_bytes(M, C, geom) / GIB:.2f} GiB within a {mem_bytes / GIB:.1f} GiB budget")
        tasks = [(name, ty, tx) for ty in range(nty) for tx in range(ntx)]
        stats = parallel_map(_tile_task, tasks, n_work, log, initializer=_init, initargs=(gm, specs))
        o = outs[name]
        for k in ("sci", "var", "mask", "coverage"):
            o[k].flush()
        tile_psf = {tuple(s["tile"]): s.pop("psf") for s in stats if "psf" in s}
        FR = np.array([np.median([s["FR"][c] for s in stats]) for c in range(C)])
        prod = CoaddProduct(name, group.channels, np.asarray(o["sci"]), np.asarray(o["var"]),
                            np.asarray(o["mask"]), np.asarray(o["coverage"]), tile_psf, stats,
                            group.gain.gain, FR, geom, scale=s_out)
        prod.bayer_coverage = plan[name]["coverage"]
        products[name] = prod
    return products
