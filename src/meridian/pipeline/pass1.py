"""Pass 1: lightweight global profiling (book §8.2; DESIGN §6.1).

Each frame is read once, calibrated in memory and reduced to compact products:
stars, PSF, per-channel noise and sky, flux of the brightest stars, and a 32x32
block grid for the background solve. Nothing full-resolution is written.
Then, globally: reference frame, registration of every frame to it, relative
flux scales, quality gates, gain, and the multi-frame background model.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from ..background.model import BackgroundFit, fit_background
from ..core.parallel import parallel_map
from ..calib.calibrate import (GainEstimate, Masters, build_masters, calibrated_channels,
                               estimate_gain_from_lights, load_masters, ptc_gain, read_data, robust_std,
                               save_masters)
from ..detect.stars import background_map, detect_stars
from ..ingest.session import LightGroup, Session
from ..io.frames import FrameInfo, altitude_deg, parallactic_angle_deg
from ..psf.moffat import FramePSF, fit_frame_psf
from ..register.match import Registration, RegistrationError, register

BLOCK = 32
GATES = {
    "registration_rms_px": 1.5,
    "min_flux_scale_rel": 0.5,      # transparency: frames below half the median are rejected
    "max_fwhm_rel": 1.6,            # seeing/focus: frames above 1.6x the median FWHM are rejected
    "min_stars_rel": 0.35,          # clouds: frames with < 35% of the median star count are rejected
    "background_cond_limit": 1e3,
    "background_chi2_sigma": 3.0,
}


@dataclass
class FrameProfile:
    index: int
    path: str
    group: str
    ok: bool = True
    reason: str = ""
    shape: tuple[int, int] = (0, 0)
    n_stars: int = 0
    fwhm: float = float("nan")
    ellipticity: float = float("nan")
    noise: np.ndarray | None = None          # (C,) background noise per channel, ADU
    sky: np.ndarray | None = None            # (C,) median sky per channel, ADU
    stars_xy: np.ndarray | None = None       # (N, 2) channel-grid positions, brightest first
    star_flux: np.ndarray | None = None      # (C, N)
    star_ok: np.ndarray | None = None        # (N,) unsaturated with SNR > 20
    psf: FramePSF | None = None
    blocks: np.ndarray | None = None         # (C, nby, nbx)
    mid_time: Any = None
    par_angle: float | None = None
    altitude: float | None = None
    reg: Registration | None = None
    flux_scale: np.ndarray | None = None     # (C,) relative to the group's flux reference frame
    weight: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "file": os.path.basename(self.path), "ok": self.ok, "reason": self.reason,
            "n_stars": self.n_stars, "fwhm_px": round(self.fwhm, 3) if np.isfinite(self.fwhm) else None,
            "ellipticity": round(self.ellipticity, 3) if np.isfinite(self.ellipticity) else None,
            "noise_adu": None if self.noise is None else [round(float(v), 3) for v in self.noise],
            "flux_scale": None if self.flux_scale is None else [round(float(v), 4) for v in self.flux_scale],
            "registration_rms_px": None if self.reg is None else round(self.reg.rms, 3),
            "rotation_deg": None if self.reg is None else round(self.reg.rotation_deg, 2),
            "parallactic_deg": None if self.par_angle is None else round(self.par_angle, 2),
            "altitude_deg": None if self.altitude is None else round(self.altitude, 2),
        }


def aperture_flux(img: np.ndarray, x: np.ndarray, y: np.ndarray, r: float) -> np.ndarray:
    half = int(math.ceil(r)) + 1
    off = np.arange(-half, half + 1)
    xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    h, w = img.shape
    ok = (xi > half) & (xi < w - half - 1) & (yi > half) & (yi < h - half - 1)
    out = np.full(x.size, np.nan)
    if not ok.any():
        return out
    wy = yi[ok, None, None] + off[None, :, None]
    wx = xi[ok, None, None] + off[None, None, :]
    win = img[wy, wx]
    r2 = (wx - x[ok, None, None]) ** 2 + (wy - y[ok, None, None]) ** 2
    out[ok] = (win * (r2 <= r * r)).sum(axis=(1, 2))
    return out


def block_medians(img: np.ndarray, block: int = BLOCK) -> np.ndarray:
    h, w = img.shape
    nby, nbx = h // block, w // block
    cut = img[: nby * block, : nbx * block].reshape(nby, block, nbx, block).transpose(0, 2, 1, 3).reshape(nby, nbx, -1)
    med = np.median(cut, axis=2)
    mad = 1.4826 * np.median(np.abs(cut - med[..., None]), axis=2) + 1e-12
    clipped = np.where(np.abs(cut - med[..., None]) < 2.5 * mad[..., None], cut, np.nan)
    return np.nanmedian(clipped, axis=2).astype(np.float32)


def profile_frame(args: tuple) -> FrameProfile:
    index, info, group_name, masters_dir, bayer = args
    prof = FrameProfile(index, info.path, group_name)
    try:
        masters = load_masters(masters_dir)
        raw = read_data(info)
        I, flat, mask = calibrated_channels(raw, masters, bayer, None, info.saturation_adu)
        del raw
        C, h, w = I.shape
        prof.shape = (h, w)
        lum = I.sum(0) if C > 1 else I[0]
        sat = (mask & 1).astype(bool)
        stars = detect_stars(lum, sat_mask=sat)
        prof.n_stars = len(stars)
        if len(stars) < 8:
            prof.ok, prof.reason = False, f"only {len(stars)} stars detected"
            return prof
        bg_l, _ = background_map(lum)
        psf = fit_frame_psf(lum - bg_l, stars)
        if psf is None:
            prof.ok, prof.reason = False, "PSF fit failed (too few isolated unsaturated stars)"
            return prof
        prof.psf, prof.fwhm, prof.ellipticity = psf, psf.fwhm, psf.ellipticity
        top = stars.take(np.arange(min(len(stars), 600)))
        prof.stars_xy = top.xy()
        r_ap = max(2.0, 1.5 * psf.fwhm)
        noise, sky, fluxes, blocks = [], [], [], []
        for c in range(C):
            bg_c, n_c = background_map(I[c])
            noise.append(n_c)
            sky.append(float(np.median(bg_c)))
            fluxes.append(aperture_flux(I[c] - bg_c, top.x, top.y, r_ap))
            blocks.append(block_medians(I[c]))
        prof.noise = np.array(noise)
        prof.sky = np.array(sky)
        prof.star_flux = np.array(fluxes)
        prof.star_ok = (~top.saturated) & (top.snr > 20)
        prof.blocks = np.array(blocks)
        if info.mid_time and info.site_lat is not None and info.site_lon is not None and info.ra_deg is not None:
            prof.mid_time = info.mid_time
            prof.par_angle = parallactic_angle_deg(info.mid_time, info.site_lon, info.site_lat,
                                                   info.ra_deg, info.dec_deg)
            prof.altitude = altitude_deg(info.mid_time, info.site_lon, info.site_lat, info.ra_deg, info.dec_deg)
    except Exception as e:  # one bad file must not stop the run; it is reported
        prof.ok, prof.reason = False, f"profiling error: {type(e).__name__}: {e}"
    return prof


@dataclass
class GroupModel:
    name: str
    bayer: str | None
    channels: list[str]
    masters_dir: str
    masters_notes: list[str]
    common_mode_adu2: dict[str, float]
    gain: GainEstimate
    frames: list[FrameProfile]              # all frames, accepted or not
    infos: list[FrameInfo]
    flux_ref_index: int
    background: list[BackgroundFit]          # per channel
    block_grid: tuple[int, int] = (0, 0)
    bg_index: dict[int, int] = field(default_factory=dict)   # profile index -> row of the background fit

    @property
    def accepted(self) -> list[FrameProfile]:
        return [f for f in self.frames if f.ok]


@dataclass
class GlobalModel:
    ref_group: str
    ref_index: int
    ref_shape: tuple[int, int]               # (H, W) of the output (reference channel) grid
    ref_info: FrameInfo
    groups: dict[str, GroupModel]
    log: list[str] = field(default_factory=list)


def _choose_gain(session: Session, group: LightGroup, profiles: list[FrameProfile], masters: Masters,
                 log: list[str]) -> GainEstimate:
    egains = [f.egain for f in group.lights if f.egain]
    if egains:
        g = float(np.median(egains))
        return GainEstimate(g, "header", None, {"keyword": "EGAIN", "n_frames": len(egains)})
    raw_flats = [f for f in session.flats if not f.is_master and f.shape == group.shape]
    raw_bias = [f for f in session.bias if not f.is_master and f.shape == group.shape]
    if len(raw_flats) >= 2 and len(raw_bias) >= 2:
        try:
            est = ptc_gain(read_data(raw_flats[0]), read_data(raw_flats[1]),
                           read_data(raw_bias[0]), read_data(raw_bias[1]))
            if 0.01 < est.gain < 100:
                return est
            log.append(f"[{group.name}] PTC gain {est.gain:.3g} implausible; ignored")
        except Exception as e:
            log.append(f"[{group.name}] PTC failed: {e}")
    samples = [(float(p.sky[0]), float(p.noise[0]) ** 2) for p in profiles if p.ok and p.sky is not None]
    est = estimate_gain_from_lights(samples)
    if est is not None and 0.01 < est.gain < 100:
        return est
    log.append(f"[{group.name}] gain unknown; assuming 1 e-/ADU (affects only the source-noise term of VAR)")
    return GainEstimate(1.0, "assumed", None, {})


def _flux_scales(prof: FrameProfile, ref: FrameProfile) -> np.ndarray | None:
    """Median ratio of matched star fluxes, per channel."""
    if prof.reg is None or ref.reg is None:
        return None
    # both star lists to the global reference grid (the group's flux reference is in general not
    # the global reference frame, e.g. an R frame when the reference is an L frame)
    px, py = prof.reg.forward(prof.stars_xy[:, 0], prof.stars_xy[:, 1])
    rx, ry = ref.reg.forward(ref.stars_xy[:, 0], ref.stars_xy[:, 1])
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([rx, ry]))
    d, j = tree.query(np.column_stack([px, py]), distance_upper_bound=1.5)
    ok = np.isfinite(d)
    ok[ok] &= prof.star_ok[ok] & ref.star_ok[j[ok]]
    if ok.sum() < 5:
        return None
    out = []
    for c in range(prof.star_flux.shape[0]):
        a, b = prof.star_flux[c, ok], ref.star_flux[c, j[ok]]
        good = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
        out.append(float(np.median(a[good] / b[good])) if good.sum() >= 5 else np.nan)
    return np.array(out)


def _background_inputs(group: GroupModel, ref_shape: tuple[int, int], c: int):
    H, W = ref_shape
    nby, nbx = H // BLOCK, W // BLOCK
    yc = (np.arange(nby) + 0.5) * BLOCK - 0.5
    xc = (np.arange(nbx) + 0.5) * BLOCK - 0.5
    YC, XC = np.meshgrid(yc, xc, indexing="ij")
    rows, sig = [], []
    for p in group.accepted:
        fx, fy = p.reg.inverse(XC.ravel(), YC.ravel())
        v = ndimage.map_coordinates(p.blocks[c], [(fy + 0.5) / BLOCK - 0.5, (fx + 0.5) / BLOCK - 0.5],
                                    order=1, mode="constant", cval=np.nan)
        F = p.flux_scale[c]
        rows.append(v / F)
        sig.append(np.full(v.shape, 1.25 * p.noise[c] / BLOCK / F))
    Y, S = np.array(rows), np.array(sig)
    valid = np.all(np.isfinite(Y), axis=0)
    xn = 2 * XC.ravel() / max(W - 1, 1) - 1
    yn = 2 * YC.ravel() / max(H - 1, 1) - 1
    # Blocks holding sources (galaxies, nebulae, bright stars) are not sky: their medians change
    # with seeing and with the interpolation of a coarse block grid across a moving field. Mask
    # blocks that stand above a smooth fit to the mean sky, and their neighbours.
    if valid.sum() > 30:
        mean = np.nanmedian(Y, axis=0)
        A = np.column_stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn])
        keep = valid.copy()
        for _ in range(4):
            coef, *_ = np.linalg.lstsq(A[keep], mean[keep], rcond=None)
            dev = mean - A @ coef
            mad = 1.4826 * np.median(np.abs(dev[keep] - np.median(dev[keep]))) + 1e-12
            keep = valid & (np.abs(dev) < 4 * mad)
        src = (~keep & valid).reshape(nby, nbx)
        src = ndimage.binary_dilation(src, iterations=1)
        valid = valid & ~src.ravel()
    return Y[:, valid], S[:, valid], xn[valid], yn[valid], (nby, nbx)


def run_pass1(session: Session, work_dir: str, workers: int, log: list[str],
              progress=print) -> GlobalModel:
    groups: dict[str, GroupModel] = {}
    all_profiles: dict[str, list[FrameProfile]] = {}
    for name, group in session.groups.items():
        mdir = os.path.join(work_dir, f"masters_{name}")
        masters = build_masters(session, group, log)
        save_masters(masters, mdir)
        progress(f"Pass 1 [{name}]: profiling {len(group.lights)} frames on {workers} worker(s)")
        args = [(i, f, name, mdir, group.bayer) for i, f in enumerate(group.lights)]
        profiles = parallel_map(profile_frame, args, workers, log)
        all_profiles[name] = profiles
        gain = _choose_gain(session, group, profiles, masters, log)
        channels = ["R", "G", "B"] if group.bayer else [group.name]
        groups[name] = GroupModel(name, group.bayer, channels, mdir, masters.notes, masters.common_mode_adu2,
                                  gain, profiles, list(group.lights), -1, [])

    # One camera, several filters: a group whose own gain could not be measured borrows the median of
    # the groups that measured one (same sensor geometry, so presumably the same camera).
    measured = [g.gain for g in groups.values() if g.gain.source in ("header", "ptc", "lights")]
    for name, g in groups.items():
        if g.gain.source == "assumed":
            same = [e.gain for e, o in zip(measured, [x for x in groups.values()
                                                       if x.gain.source in ("header", "ptc", "lights")])
                    if o.frames and g.frames and o.frames[0].shape == g.frames[0].shape]
            if same:
                gv = float(np.median(same))
                g.gain = GainEstimate(gv, "lights", None, {"method": "borrowed from other filters of the same "
                                                                     "camera", "n_groups": len(same)})
                log.append(f"[{name}] gain {gv:.3f} e-/ADU borrowed from the other filters")

    # Global geometric reference: the best frame of the largest group (luminance preferred).
    def score(p: FrameProfile) -> float:
        return p.n_stars / max(p.fwhm, 0.5) ** 2 if p.ok else -1

    order = sorted(groups, key=lambda g: (g not in ("L", "OSC"), -len(groups[g].frames)))
    ref_group = order[0]
    ref = max(groups[ref_group].frames, key=score)
    if not ref.ok:
        raise RuntimeError("no usable reference frame: every frame failed profiling")
    ref_xy = ref.stars_xy
    log.append(f"reference frame: {os.path.basename(ref.path)} (group {ref_group}, FWHM {ref.fwhm:.2f} px, "
               f"{ref.n_stars} stars)")

    for name, gm in groups.items():
        for p in gm.frames:
            if not p.ok:
                continue
            try:
                p.reg = register(p.stars_xy, ref_xy)
                if p.reg.rms > GATES["registration_rms_px"]:
                    p.ok, p.reason = False, f"registration rms {p.reg.rms:.2f} px > {GATES['registration_rms_px']}"
            except RegistrationError as e:
                p.ok, p.reason = False, f"registration failed: {e}"
        acc = gm.accepted
        if not acc:
            log.append(f"[{name}] no frame registered; group dropped")
            continue
        # best frame, but not an outlier: an implausibly small FWHM means hot pixels or a glitch
        fw_med = float(np.median([p.fwhm for p in acc]))
        plausible = [p for p in acc if p.fwhm >= 0.8 * fw_med] or acc
        flux_ref = ref if ref in acc else max(plausible, key=score)
        gm.flux_ref_index = flux_ref.index
        for p in acc:
            p.flux_scale = np.ones(len(gm.channels)) if p is flux_ref else _flux_scales(p, flux_ref)
            if p.flux_scale is None or not np.all(np.isfinite(p.flux_scale)) or np.any(p.flux_scale <= 0):
                p.ok, p.reason = False, "flux scale undetermined (too few matched stars)"
        acc = gm.accepted
        med_F = np.median([p.flux_scale.mean() for p in acc])
        med_fw = np.median([p.fwhm for p in acc])
        med_n = np.median([p.n_stars for p in acc])
        for p in acc:
            if p.flux_scale.mean() < GATES["min_flux_scale_rel"] * med_F:
                p.ok, p.reason = False, f"transparency: flux scale {p.flux_scale.mean():.2f} < " \
                                        f"{GATES['min_flux_scale_rel']} x median"
            elif p.fwhm > GATES["max_fwhm_rel"] * med_fw:
                p.ok, p.reason = False, f"seeing/focus: FWHM {p.fwhm:.2f} px > {GATES['max_fwhm_rel']} x median"
            elif p.n_stars < GATES["min_stars_rel"] * med_n:
                p.ok, p.reason = False, f"clouds: {p.n_stars} stars < {GATES['min_stars_rel']} x median"
        if not flux_ref.ok and gm.accepted:
            # the flux reference itself failed a gate: re-express all scales against the accepted
            # frame nearest the median (ratios are transitive, so no refit is needed)
            acc = gm.accepted
            new_ref = min(acc, key=lambda p: abs(p.flux_scale.mean() - med_F))
            base = new_ref.flux_scale.copy()
            for p in acc:
                p.flux_scale = p.flux_scale / base
            gm.flux_ref_index = new_ref.index
            log.append(f"[{name}] flux reference {os.path.basename(flux_ref.path)} was rejected "
                       f"({flux_ref.reason}); scales re-based on {os.path.basename(new_ref.path)}")
        for p in gm.accepted:
            # proper-coadd weight F^2 / sigma^2 for a point source, for reporting only
            p.weight = float(np.mean(p.flux_scale ** 2 / p.noise ** 2))
        n_rej = sum(not p.ok for p in gm.frames)
        log.append(f"[{name}] {len(gm.accepted)} frames accepted, {n_rej} rejected")

    ref_shape = ref.shape
    for name, gm in groups.items():
        if not gm.accepted:
            continue
        acc = gm.accepted
        pa = np.array([np.nan if p.par_angle is None else p.par_angle for p in acc])
        gm.bg_index = {p.index: m for m, p in enumerate(acc)}
        fits = []
        for c in range(len(gm.channels)):
            Y, S, xn, yn, grid = _background_inputs(gm, ref_shape, c)
            gm.block_grid = grid
            if Y.shape[1] < 30:
                fit = fit_background(Y[:, :0] if Y.shape[1] == 0 else Y, S, xn, yn, None)
                fit.notes.append(f"only {Y.shape[1]} superpixels common to all frames")
            else:
                fit = fit_background(Y, S, xn, yn, pa if np.all(np.isfinite(pa)) else None,
                                     cond_limit=GATES["background_cond_limit"],
                                     chi2_sigma=GATES["background_chi2_sigma"])
            fits.append(fit)
            log.append(f"[{name}/{gm.channels[c]}] background: " + "; ".join(fit.notes))
        gm.background = fits

    groups = {k: v for k, v in groups.items() if v.accepted}
    ref_info = session.groups[ref_group].lights[ref.index]
    return GlobalModel(ref_group, ref.index, ref_shape, ref_info, groups, log)
