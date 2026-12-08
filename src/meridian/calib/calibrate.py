"""Sensor calibration and the first-order variance model (book §1.2, §8.2 Pass 1a).

Calibrated light, in ADU:   I = (raw - bias - dark_scaled) / flat
Variance, in ADU^2:         Var I = sigma_bg,m^2 + max(I - sky_m, 0) / (g * flat)

sigma_bg,m (the frame's background noise) is measured on each frame rather than
predicted, so read noise, sky shot noise and dark noise are all inside it. The
source term needs the gain g; where neither the header nor a photon transfer
curve gives it, g is estimated from the lights themselves (L0, recorded).
Correlations from the shared masters are reported as common-mode variances
(DESIGN §4.3) and are not in the diagonal VAR plane.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..contract.mask import MaskBit
from ..io.frames import FrameInfo, bayer_offsets, read_data
from ..ingest.session import LightGroup, Session, normalize_filter

MAD = 1.4826


def robust_std(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(MAD * np.median(np.abs(x - np.median(x))))


def combine_frames(frames: list[FrameInfo], subtract: np.ndarray | None = None,
                   normalize: bool = False, kappa: float = 3.0, chunk_rows: int = 256) -> np.ndarray:
    """Sigma-clipped mean, streamed in row chunks so memory stays at N x chunk x W."""
    h, w = frames[0].shape
    out = np.empty((h, w), dtype=np.float32)
    scales = np.ones(len(frames), dtype=np.float32)
    if normalize:
        cy, cx = h // 2, w // 2
        sl = (slice(cy - h // 8, cy + h // 8), slice(cx - w // 8, cx + w // 8))
        for i, f in enumerate(frames):
            d = read_data(f, sl)
            if subtract is not None:
                d = d - subtract[sl]
            scales[i] = np.median(d)
        scales = scales / np.median(scales)
    for r0 in range(0, h, chunk_rows):
        r1 = min(h, r0 + chunk_rows)
        sl = (slice(r0, r1), slice(0, w))
        stack = np.stack([read_data(f, sl) for f in frames])
        if subtract is not None:
            stack -= subtract[r0:r1]
        stack /= scales[:, None, None]
        if len(frames) >= 3:
            med = np.median(stack, axis=0)
            sig = MAD * np.median(np.abs(stack - med), axis=0)
            sig = np.maximum(sig, 1e-6)
            keep = np.abs(stack - med) <= kappa * sig
            out[r0:r1] = np.where(keep.any(0), (stack * keep).sum(0) / np.maximum(keep.sum(0), 1), med)
        else:
            out[r0:r1] = stack.mean(0)
    return out


@dataclass
class GainEstimate:
    gain: float              # e-/ADU
    source: str              # header | ptc | lights | assumed
    read_noise_e: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)


def ptc_gain(flat1: np.ndarray, flat2: np.ndarray, bias1: np.ndarray, bias2: np.ndarray) -> GainEstimate:
    """Book Eq. (8.2): differencing cancels vignetting and PRNU."""
    def crop(a):
        h, w = a.shape
        return a[h // 4: 3 * h // 4, w // 4: 3 * w // 4].astype(np.float64)
    f1, f2, b1, b2 = map(crop, (flat1, flat2, bias1, bias2))
    bhat = 0.5 * (np.median(b1) + np.median(b2))
    var_f = robust_std(f1 - f2) ** 2
    var_b = robust_std(b1 - b2) ** 2
    g = (np.mean(f1 + f2) - 2 * bhat) / (var_f - var_b)
    rd = g * np.sqrt(var_b / 2)
    return GainEstimate(float(g), "ptc", float(rd), {"var_flat_diff": var_f, "var_bias_diff": var_b})


@dataclass
class Masters:
    """Master calibration frames for one light group, in raw ADU on the raw (CFA) grid."""
    bias: np.ndarray | None
    dark: np.ndarray | None           # dark current only (bias removed), scaled to the light exposure
    flat: np.ndarray | None           # normalized to median 1 (per CFA colour for OSC)
    bad: np.ndarray                   # uint16 MaskBit plane (hot/dead pixels)
    pedestal: float                   # offset used when no bias exists
    notes: list[str]
    common_mode_adu2: dict[str, float]

    def calibrate(self, raw: np.ndarray, section: tuple[slice, slice] | None = None
                  ) -> tuple[np.ndarray, np.ndarray]:
        """(I, flat) for a raw rectangle; flat is returned for the variance model."""
        sl = section if section is not None else (slice(None), slice(None))
        x = raw.astype(np.float32, copy=True)
        if self.bias is not None:
            x -= self.bias[sl]
        else:
            x -= self.pedestal
        if self.dark is not None:
            x -= self.dark[sl]
        flat = self.flat[sl] if self.flat is not None else np.ones_like(x)
        return x / flat, flat


def _nearest_exposure(frames: list[FrameInfo], exptime: float | None) -> list[FrameInfo]:
    exps = sorted({f.exptime for f in frames if f.exptime is not None})
    if not exps:
        return frames
    target = exptime if exptime is not None else exps[-1]
    best = min(exps, key=lambda e: abs(e - target))
    return [f for f in frames if f.exptime == best]


def build_masters(session: Session, group: LightGroup, log: list[str]) -> Masters:
    shape = group.shape
    notes: list[str] = []
    common: dict[str, float] = {}

    def usable(frames: list[FrameInfo]) -> list[FrameInfo]:
        return [f for f in frames if f.shape == shape]

    # Integer lights and float masters normalized to [0, 1] (PixInsight and others write masters that
    # way) live on different scales; bring such masters back to ADU.
    li = group.lights[0]
    h0, w0 = shape
    light_med = float(np.median(read_data(li, (slice(h0 // 3, 2 * h0 // 3), slice(w0 // 3, 2 * w0 // 3)))))
    full_scale = float(2 ** int(abs(li.header.get("BITPIX", 16)))) - 1 if li.header.get("BITPIX", 16) > 0 else 65535.0

    def master_or_combine(frames: list[FrameInfo], label: str, **kw) -> tuple[np.ndarray | None, int]:
        frames = usable(frames)
        if not frames:
            return None, 0
        masters = [f for f in frames if f.is_master]
        if masters:
            data = read_data(masters[0]).astype(np.float32)
            note = f"{label}: using master {masters[0].name}"
            if label != "flat" and light_med > 50 and float(np.nanpercentile(data, 99.9)) <= 1.5:
                data = data * full_scale
                note += f" (normalized [0,1] master rescaled x{full_scale:.0f} to ADU)"
            notes.append(note)
            return data, max(1, int(masters[0].header.get("NCOMBINE", 16) or 16))
        notes.append(f"{label}: combined {len(frames)} raw frames (sigma-clipped mean)")
        return combine_frames(frames, **kw), len(frames)

    bias, n_bias = master_or_combine(session.bias, "bias")
    if bias is not None:
        common["master_bias"] = robust_std(np.diff(bias[::4, ::4], axis=1)) ** 2 / 2

    darks = _nearest_exposure(usable(session.darks), group.exptime)
    dark = None
    if darks:
        dark_raw, _ = master_or_combine(darks, "dark")
        dexp = darks[0].exptime
        if bias is None:
            # No bias: the dark already contains the offset, so it serves as bias+dark together.
            bias = dark_raw
            if dexp and group.exptime and abs(dexp - group.exptime) > 1e-3:
                notes.append(f"dark exposure {dexp}s != lights {group.exptime}s and no bias to scale it; "
                             "used unscaled as bias+dark")
            else:
                notes.append("dark: no bias frames; dark used as bias+dark")
        else:
            scale = 1.0
            if dexp and group.exptime and abs(dexp - group.exptime) > 1e-3:
                scale = group.exptime / dexp
                notes.append(f"dark: scaled {dexp}s -> {group.exptime}s (x{scale:.3f})")
            if any(f.is_master for f in darks) and np.median(dark_raw) < 0.5 * np.median(bias):
                # a master dark below the bias level has had the bias removed already
                notes.append("dark: master is already bias-subtracted (median below bias level)")
                dark = (dark_raw * scale).astype(np.float32)
            else:
                dark = ((dark_raw - bias) * scale).astype(np.float32)
            common["master_dark"] = robust_std(np.diff(dark[::4, ::4], axis=1)) ** 2 / 2

    flats = usable(session.flats)
    if group.filter is not None:
        want = normalize_filter(group.filter)
        matching = [f for f in flats if normalize_filter(f.filter) == want]
        if not matching and flats:
            notes.append(f"flat: no flat for filter {group.filter}; none applied")
        flats = matching
    flat = None
    if flats:
        sub = None
        dfl = usable(session.darkflats)
        if dfl:
            sub, _ = master_or_combine(dfl, "darkflat")
        elif bias is not None:
            sub = bias
        if any(f.is_master for f in flats):
            flat_raw, _ = master_or_combine(flats, "flat")
            # A master flat may or may not already be bias-subtracted; if its median is well
            # above the bias level we assume it still contains the bias.
            if sub is not None and np.median(flat_raw) > 2 * np.median(sub) > 0:
                flat_raw = flat_raw - sub
        else:
            flat_raw, _ = master_or_combine(flats, "flat", subtract=sub, normalize=True)
        flat = _normalize_flat(flat_raw, group.bayer)
        common["master_flat_rel"] = robust_std(np.diff(flat[::4, ::4], axis=1)) ** 2 / 2

    bad = np.zeros(shape, dtype=np.uint16)
    if dark is not None:
        s = robust_std(dark[::2, ::2])
        hot = dark > np.median(dark) + max(10 * s, 1e-3)
        bad[hot] |= np.uint16(MaskBit.HOT_PIXEL)
        notes.append(f"hot pixels from dark: {int(hot.sum())}")
    if flat is not None:
        dead = (flat < 0.2) | ~np.isfinite(flat)
        bad[dead] |= np.uint16(MaskBit.DEAD_PIXEL)
        flat = np.where(dead, 1.0, flat).astype(np.float32)

    pedestal = 0.0
    if bias is None:
        notes.append("no bias frames: bias level estimated from the darkest pixels of the lights")
        pedestal = _estimate_pedestal(group)
    if flat is None:
        notes.append("no flat: vignetting and dust are uncorrected (multiplicative errors remain)")
    log.extend(f"[{group.name}] {n}" for n in notes)
    return Masters(bias, dark, flat, bad, pedestal, notes, common)


def _normalize_flat(flat: np.ndarray, bayer: str | None) -> np.ndarray:
    flat = flat.astype(np.float32)
    if bayer:
        for _, offs in bayer_offsets(bayer).items():
            for dy, dx in offs:
                v = flat[dy::2, dx::2]
                v /= np.median(v)
    else:
        flat /= np.median(flat)
    return flat


def _estimate_pedestal(group: LightGroup) -> float:
    """Without a bias frame: a low percentile of a light, minus a little, approximates the offset.
    The residual is absorbed by background removal; it affects only the source-noise term."""
    d = read_data(group.lights[len(group.lights) // 2])
    return float(np.percentile(d[::4, ::4], 0.1))


def debayer_superpixel(x: np.ndarray, pattern: str, var_like: bool = False) -> np.ndarray:
    """2x2 superpixel: (R, mean(G1, G2), B) at half resolution; no interpolation, so no
    pixel-to-pixel covariance is created (the fallback of book §8.2 for OSC)."""
    h, w = x.shape
    h2, w2 = h // 2, w // 2
    out = np.empty((3, h2, w2), dtype=np.float32)
    offs = bayer_offsets(pattern)
    for ci, c in enumerate("RGB"):
        planes = [x[dy: dy + 2 * h2: 2, dx: dx + 2 * w2: 2] for dy, dx in offs[c]]
        if var_like:
            out[ci] = sum(planes) / len(planes) ** 2
        else:
            out[ci] = sum(planes) / len(planes)
    return out


def debayer_mask(m: np.ndarray, pattern: str) -> np.ndarray:
    h2, w2 = m.shape[0] // 2, m.shape[1] // 2
    out = np.zeros((h2, w2), dtype=np.uint16)
    for dy in (0, 1):
        for dx in (0, 1):
            out |= m[dy: dy + 2 * h2: 2, dx: dx + 2 * w2: 2]
    return out


def estimate_gain_from_lights(samples: list[tuple[float, float]]) -> GainEstimate | None:
    """Mean-variance regression across lights: Var = a + mu/g, valid in the sky-limited regime.

    samples: (sky level above bias in ADU, background variance in ADU^2) per frame.
    """
    if len(samples) < 3:
        return None
    mu = np.array([s[0] for s in samples])
    var = np.array([s[1] for s in samples])
    ok = np.isfinite(mu) & np.isfinite(var) & (mu > 0)
    mu, var = mu[ok], var[ok]
    if mu.size < 3:
        return None
    if mu.max() / max(mu.min(), 1e-9) > 1.5:
        slope, icpt = np.polyfit(mu, var, 1)
        if slope > 0:
            rd_adu2 = max(icpt, 0.0)
            g = 1.0 / slope
            return GainEstimate(float(g), "lights", float(g * np.sqrt(rd_adu2)),
                                {"method": "mean-variance regression", "n": int(mu.size),
                                 "sky_range_adu": [float(mu.min()), float(mu.max())]})
    g = float(np.median(mu / var))
    return GainEstimate(g, "lights", None, {"method": "sky-limited ratio mu/var (read noise neglected)",
                                            "n": int(mu.size)})


def calibrated_cfa(raw: np.ndarray, masters: "Masters", section: tuple[slice, slice] | None,
                   saturation_adu: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw rectangle -> (I (h,w) in ADU, flat (h,w), mask (h,w) uint16) on the raw photosite grid, for
    Bayer-lattice drizzle (book §8.2): no demosaicking, each photosite keeps its own colour."""
    I, flat = masters.calibrate(raw, section)
    sl = section if section is not None else (slice(None), slice(None))
    mask = masters.bad[sl].copy()
    if saturation_adu is not None:
        mask[raw >= 0.97 * saturation_adu] |= np.uint16(MaskBit.SATURATED)
    return I, flat, mask


def calibrated_channels(raw: np.ndarray, masters: "Masters", bayer: str | None,
                        section: tuple[slice, slice] | None, saturation_adu: float | None
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw rectangle -> (I (C,h,w) in ADU, flat (C,h,w), mask (h,w) uint16) on the channel grid.

    For OSC data the rectangle must start on an even row and column so the Bayer phase holds.
    """
    I, flat = masters.calibrate(raw, section)
    sl = section if section is not None else (slice(None), slice(None))
    mask = masters.bad[sl].copy()
    if saturation_adu is not None:
        mask[raw >= 0.97 * saturation_adu] |= np.uint16(MaskBit.SATURATED)
    if bayer:
        return (debayer_superpixel(I, bayer), debayer_superpixel(flat, bayer),
                debayer_mask(mask, bayer))
    return I[None], flat[None], mask


def save_masters(m: "Masters", directory: str) -> None:
    import json
    import os
    os.makedirs(directory, exist_ok=True)
    for name in ("bias", "dark", "flat", "bad"):
        arr = getattr(m, name)
        path = os.path.join(directory, f"{name}.npy")
        if arr is not None:
            np.save(path, arr)
        elif os.path.exists(path):
            os.remove(path)
    with open(os.path.join(directory, "masters.json"), "w") as f:
        json.dump({"pedestal": m.pedestal, "notes": m.notes, "common_mode_adu2": m.common_mode_adu2}, f)


_MASTERS_CACHE: dict[str, "Masters"] = {}


def load_masters(directory: str) -> "Masters":
    """Memory-mapped, cached per process: workers share the page cache instead of copies."""
    import json
    import os
    if directory in _MASTERS_CACHE:
        return _MASTERS_CACHE[directory]
    arrs = {}
    for name in ("bias", "dark", "flat", "bad"):
        path = os.path.join(directory, f"{name}.npy")
        arrs[name] = np.load(path, mmap_mode="r") if os.path.exists(path) else None
    with open(os.path.join(directory, "masters.json")) as f:
        meta = json.load(f)
    m = Masters(arrs["bias"], arrs["dark"], arrs["flat"], arrs["bad"], meta["pedestal"], meta["notes"],
                meta["common_mode_adu2"])
    _MASTERS_CACHE[directory] = m
    return m
