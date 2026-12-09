"""Synthetic raw sessions with known truth (DESIGN §9.3; book Table 9.2 phase 2).

Writes FITS files that look like a capture program's output: lights (mono with a
FILTER keyword, or RGGB one-shot colour), raw bias/dark/flat frames, and headers
with exposure, time, pointing and site, so that every stage of the pipeline,
including the parallactic background model, runs exactly as on real data.

The truth is defined on the grid of frame 0, which is given the best seeing so
that the pipeline picks it as reference. truth.fits holds the noiseless,
background-free sky per channel (e- per frame-0 exposure, convolved with frame
0's PSF) and the star catalogue.

Model ingredients and what each tests:
  dithers + slow field rotation + optional meridian flip   registration
  per-frame Moffat seeing, transparency                     PSF, flux scales, proper weights
  sky + gradient turning with the parallactic angle         background model and its gate
  vignetting x PRNU (in the flat)                           flat fielding
  bias, dark current, hot pixels                            calibration, masks
  cosmic rays, a satellite trail                            rejection and substitution
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ..io.frames import parallactic_angle_deg
from ..psf.moffat import moffat_stamp


@dataclass
class SimConfig:
    width: int = 480                 # raw pixels
    height: int = 360
    n_frames: int = 16
    osc: bool = False
    filters: tuple[str, ...] = ("L",)
    seed: int = 1
    exptime: float = 120.0
    gain: float = 1.4                # e-/ADU
    read_noise: float = 3.5          # e-
    bias_adu: float = 500.0
    dark_current: float = 0.01       # e-/s/px
    sky_e: float = 600.0             # e- per pixel per exposure
    gradient: float = 0.25           # fractional sky change across the half-field along the vertical
    curvature: float = 0.05
    n_stars: int = 450
    seeing_ref: float = 2.4          # FWHM px of frame 0 (raw pixels)
    seeing_range: tuple[float, float] = (2.8, 4.2)
    beta: float = 3.2
    dither_px: float = 10.0
    rotation_deg_total: float = 1.5  # slow field rotation over the session
    meridian_flip: bool = False
    transparency_min: float = 0.8
    n_hot: int = 40
    cosmic_per_frame: int = 15
    satellite_frame: int = 3
    n_bias: int = 6
    n_dark: int = 6
    n_flat: int = 6
    write_egain: bool = False
    site_lat: float = 47.2
    site_lon: float = 8.7
    ra_deg: float = 26.0
    dec_deg: float = 51.7
    start: datetime = field(default_factory=lambda: datetime(2026, 11, 1, 21, 0, tzinfo=timezone.utc))
    nebula: bool = True
    n_bright: int = 0                # extra stars of 5e5-5e6 e- per exposure, which saturate (bench scenario)


BAYER = "RGGB"


def _scene(cfg: SimConfig, rng: np.random.Generator, ch_names: list[str]):
    """Star catalogue and nebula blobs in truth (frame-0, raw-pixel) coordinates."""
    W, H = cfg.width, cfg.height
    n = cfg.n_stars
    x = rng.uniform(-20, W + 20, n)
    y = rng.uniform(-20, H + 20, n)
    flux = 4000 * rng.pareto(1.3, n) + 800                  # e- per exposure, broad brightness range
    flux = np.minimum(flux, 4e5)
    temp_color = rng.uniform(-0.3, 0.3, n)                   # crude colour index
    colors = {"R": np.exp(temp_color), "G": np.ones(n), "B": np.exp(-temp_color),
              "L": np.ones(n) * 1.0, "Ha": np.exp(temp_color) * 0.15, "OIII": np.exp(-temp_color) * 0.12,
              "SII": np.exp(temp_color) * 0.1}
    blobs = []
    if cfg.nebula:
        for _ in range(4):
            blobs.append((rng.uniform(0.3, 0.7) * W, rng.uniform(0.3, 0.7) * H, rng.uniform(10, 30),
                          rng.uniform(40, 120)))
    neb_color = {"R": 1.0, "G": 0.35, "B": 0.45, "L": 0.6, "Ha": 1.6, "OIII": 0.7, "SII": 0.4}
    if cfg.n_bright:                      # drawn after everything else: the default scene is unchanged
        nb = cfg.n_bright
        x = np.concatenate([x, rng.uniform(0.1 * W, 0.9 * W, nb)])
        y = np.concatenate([y, rng.uniform(0.1 * H, 0.9 * H, nb)])
        flux = np.concatenate([flux, np.exp(rng.uniform(np.log(5e5), np.log(5e6), nb))])
        tc = rng.uniform(-0.3, 0.3, nb)
        for k, v in list(colors.items()):
            extra = {"R": np.exp(tc), "G": np.ones(nb), "B": np.exp(-tc), "L": np.ones(nb),
                     "Ha": np.exp(tc) * 0.15, "OIII": np.exp(-tc) * 0.12, "SII": np.exp(tc) * 0.1}[k]
            colors[k] = np.concatenate([v, extra])
    return {"x": x, "y": y, "flux": flux, "colors": colors, "blobs": blobs, "neb_color": neb_color}


def _render(cfg: SimConfig, scene, ch: str, A: np.ndarray, t: np.ndarray, fwhm: float, F: float,
            shape: tuple[int, int], scale: float) -> np.ndarray:
    """Noiseless sky in e- on a grid of `shape`; truth coords -> frame coords: p' = A p + t (raw px),
    then divided by `scale` (2 for the superpixel grid of a colour channel)."""
    H, W = shape
    img = np.zeros(shape, np.float64)
    alpha = fwhm / (2 * math.sqrt(2 ** (1 / cfg.beta) - 1)) / scale
    Q = np.eye(2) / alpha ** 2
    half = int(min(20, max(6, 4 * fwhm / scale)))
    px = (A[0, 0] * scene["x"] + A[0, 1] * scene["y"] + t[0]) / scale
    py = (A[1, 0] * scene["x"] + A[1, 1] * scene["y"] + t[1]) / scale
    fl = scene["flux"] * scene["colors"][ch] * F
    for xi, yi, f in zip(px, py, fl):
        cx, cy = int(round(xi)), int(round(yi))
        if cx < -half or cy < -half or cx >= W + half or cy >= H + half:
            continue
        st = moffat_stamp(Q, cfg.beta, half, xi - cx, yi - cy, oversample=3) * f / scale ** 2
        y0, x0 = cy - half, cx - half
        ys, xs = max(0, y0), max(0, x0)
        ye, xe = min(H, y0 + 2 * half + 1), min(W, x0 + 2 * half + 1)
        if ys < ye and xs < xe:
            img[ys:ye, xs:xe] += st[ys - y0: ye - y0, xs - x0: xe - x0]
    if scene["blobs"]:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        # back to truth coordinates for an analytic nebula (PSF folded in as a Gaussian width)
        Ai = np.linalg.inv(A)
        X = xx * scale - t[0]
        Y = yy * scale - t[1]
        tx = Ai[0, 0] * X + Ai[0, 1] * Y
        ty = Ai[1, 0] * X + Ai[1, 1] * Y
        s_psf = fwhm / 2.3548
        for bx, by, s, amp in scene["blobs"]:
            se = math.sqrt(s * s + s_psf * s_psf)
            img += amp * F * scene["neb_color"][ch] * (s / se) ** 2 * np.exp(-((tx - bx) ** 2 + (ty - by) ** 2) / (2 * se * se))
    return img


def _hdr(cfg: SimConfig, kind: str, t: datetime | None, filt: str | None, exptime: float) -> fits.Header:
    h = fits.Header()
    h["IMAGETYP"] = kind
    h["EXPTIME"] = exptime
    h["CREATOR"] = "meridian.sim"
    if t is not None:
        h["DATE-OBS"] = t.strftime("%Y-%m-%dT%H:%M:%S.%f")
    if filt:
        h["FILTER"] = filt
    if cfg.osc:
        h["BAYERPAT"] = BAYER
    h["RA"] = cfg.ra_deg
    h["DEC"] = cfg.dec_deg
    h["SITELAT"] = cfg.site_lat
    h["SITELONG"] = cfg.site_lon
    h["XBINNING"] = 1
    if cfg.write_egain:
        h["EGAIN"] = cfg.gain
    return h


def _write_raw(path: str, adu: np.ndarray, hdr: fits.Header) -> None:
    data = np.clip(np.round(adu), 0, 65535).astype(np.uint16)
    hdu = fits.PrimaryHDU(data, header=hdr)
    hdu.writeto(path, overwrite=True)


def simulate(cfg: SimConfig, out: str) -> dict:
    rng = np.random.default_rng(cfg.seed)
    os.makedirs(out, exist_ok=True)
    for d in ("lights", "bias", "darks", "flats"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    H, W = cfg.height, cfg.width
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    vignette = 1 - 0.25 * r2
    prnu = 1 + 0.01 * rng.standard_normal((H, W))
    flatfield = vignette * prnu
    flatfield /= np.median(flatfield)          # flux convention: the median pixel of the flat has unit response
    dark_map = np.full((H, W), cfg.dark_current)
    hot = rng.integers(0, H * W, cfg.n_hot)
    dark_map.flat[hot] = rng.uniform(5, 50, cfg.n_hot)

    channels = ["R", "G", "B"] if cfg.osc else list(cfg.filters)
    scene = _scene(cfg, rng, channels)

    def bayer_select(planes: dict[str, np.ndarray]) -> np.ndarray:
        out_img = np.zeros((H, W))
        for i, c in enumerate(BAYER):
            dy, dx = i // 2, i % 2
            out_img[dy::2, dx::2] = planes[c][dy::2, dx::2]
        return out_img

    def expose(signal_e: np.ndarray, exptime: float) -> np.ndarray:
        e = rng.poisson(np.maximum(signal_e + dark_map * exptime, 0)).astype(np.float64)
        e += rng.normal(0, cfg.read_noise, e.shape)
        return e / cfg.gain + cfg.bias_adu

    frames_meta = []
    t = cfg.start
    filters = ["OSC"] if cfg.osc else list(cfg.filters)
    for fi, filt in enumerate(filters):
        for m in range(cfg.n_frames):
            idx = fi * cfg.n_frames + m
            first = m == 0 and fi == 0
            fwhm = cfg.seeing_ref if first else rng.uniform(*cfg.seeing_range)
            F = 1.0 if first else rng.uniform(cfg.transparency_min, 1.0)
            rot = math.radians(cfg.rotation_deg_total * idx / max(cfg.n_frames * len(filters) - 1, 1))
            if cfg.meridian_flip and idx >= (cfg.n_frames * len(filters)) // 2:
                rot += math.pi
            A = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
            c = np.array([W / 2, H / 2])
            shift = np.zeros(2) if first else rng.uniform(-cfg.dither_px, cfg.dither_px, 2)
            tvec = c - A @ c + shift
            tmid = t + timedelta(seconds=cfg.exptime / 2)
            q = parallactic_angle_deg(tmid, cfg.site_lon, cfg.site_lat, cfg.ra_deg, cfg.dec_deg)
            psi = math.radians(30.0 + q)
            u = ((xx - W / 2) * math.cos(psi) + (yy - H / 2) * math.sin(psi)) / (W / 2)
            sky = cfg.sky_e * F * (1 + cfg.gradient * u + cfg.curvature * u * u)
            planes = {}
            for ch in channels:
                if cfg.osc:
                    planes[ch] = _render(cfg, scene, ch, A, tvec, fwhm, F, (H, W), 1.0) + sky * {"R": 1.1, "G": 1.0, "B": 0.8}[ch]
                else:
                    planes[ch] = _render(cfg, scene, filt, A, tvec, fwhm, F, (H, W), 1.0) + sky
            signal = bayer_select(planes) if cfg.osc else planes[filt]
            signal = signal * flatfield
            adu = expose(signal, cfg.exptime)
            # cosmic rays
            for _ in range(cfg.cosmic_per_frame):
                y0, x0 = rng.integers(2, H - 2), rng.integers(2, W - 2)
                adu[y0, x0] += rng.uniform(2000, 20000)
                if rng.random() < 0.5:
                    adu[y0 + 1, x0] += rng.uniform(1000, 8000)
            if m == cfg.satellite_frame:
                x_line = np.arange(W)
                y_line = (0.3 * H + 0.4 * x_line).astype(int)
                okl = (y_line >= 0) & (y_line < H - 1)
                adu[y_line[okl], x_line[okl]] += 3000
                adu[y_line[okl] + 1, x_line[okl]] += 1500
            name = f"Light_{filt}_{cfg.exptime:.0f}s_{idx:04d}.fit"
            _write_raw(os.path.join(out, "lights", name), adu, _hdr(cfg, "Light", t, None if cfg.osc else filt,
                                                                    cfg.exptime))
            frames_meta.append({"file": name, "fwhm": fwhm, "F": F, "rot_deg": math.degrees(rot),
                                "shift": shift.tolist(), "parallactic_deg": q})
            t += timedelta(seconds=cfg.exptime + 10)

    for i in range(cfg.n_bias):
        _write_raw(os.path.join(out, "bias", f"Bias_{i:03d}.fit"),
                   rng.normal(0, cfg.read_noise, (H, W)) / cfg.gain + cfg.bias_adu, _hdr(cfg, "Bias", None, None, 0.0))
    for i in range(cfg.n_dark):
        _write_raw(os.path.join(out, "darks", f"Dark_{cfg.exptime:.0f}s_{i:03d}.fit"),
                   expose(np.zeros((H, W)), cfg.exptime), _hdr(cfg, "Dark", None, None, cfg.exptime))
    for filt in filters:
        for i in range(cfg.n_flat):
            level = 20000.0
            _write_raw(os.path.join(out, "flats", f"Flat_{filt}_{i:03d}.fit"),
                       (rng.poisson(level * flatfield) + rng.normal(0, cfg.read_noise, (H, W))) / cfg.gain + cfg.bias_adu,
                       _hdr(cfg, "Flat", None, None if cfg.osc else filt, 1.0))

    # truth on frame 0's grid: channel grid for OSC (superpixels), raw grid for mono
    scale = 2.0 if cfg.osc else 1.0
    shape = (H // 2, W // 2) if cfg.osc else (H, W)
    hdus = [fits.PrimaryHDU()]
    t_shift = np.array([0.5, 0.5]) if cfg.osc else np.zeros(2)
    for ch in channels:
        img = _render(cfg, scene, ch, np.eye(2), -t_shift, cfg.seeing_ref, 1.0, shape, scale)
        hdus.append(fits.ImageHDU(img.astype(np.float32), name=f"TRUE_{ch}"))
    sx = (scene["x"] - t_shift[0]) / scale
    sy = (scene["y"] - t_shift[1]) / scale
    cols = {"X": sx, "Y": sy}
    for ch in channels:
        cols[f"FLUX_{ch}"] = scene["flux"] * scene["colors"][ch] / scale ** 2
    hdus.append(fits.table_to_hdu(Table(cols)))
    hdus[-1].name = "STARS"
    hdus[0].header["GAIN"] = cfg.gain
    hdus[0].header["RDNOISE"] = cfg.read_noise
    hdus[0].header["OSC"] = cfg.osc
    os.makedirs(os.path.join(out, "truth"), exist_ok=True)
    fits.HDUList(hdus).writeto(os.path.join(out, "truth", "truth.fits"), overwrite=True)
    meta = {"frames": frames_meta, "gain": cfg.gain, "read_noise": cfg.read_noise, "osc": cfg.osc,
            # what a truth comparison needs beyond the images (bench)
            "sky_e": cfg.sky_e, "sky_mult": {"R": 1.1, "G": 1.0, "B": 0.8} if cfg.osc else {c: 1.0 for c in channels},
            "dark_current": cfg.dark_current, "exptime": cfg.exptime, "beta": cfg.beta,
            "width": cfg.width, "height": cfg.height, "seeing_ref": cfg.seeing_ref,
            "blobs": [list(map(float, b)) for b in scene["blobs"]], "neb_color": scene["neb_color"],
            "truth_scale": scale, "truth_shift": t_shift.tolist()}
    import json
    with open(os.path.join(out, "truth", "truth.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta
