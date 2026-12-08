"""Display rendering (book §7.2-7.3, §8.2 Stage 4b).

SNR-gated tone curve T(x) = F(x)/F(1), Eq. (7.7), with sigma_bg taken from the
VAR plane (not guessed from the picture); odd-symmetric negative tail and display
pedestal T0 = 0.06, Eq. (7.8); ratio-preserving cap, Eq. (7.9); forward PSF star-nebula
separation, Eq. (7.10), taken from the restoration's star layer, with screen blending. The parameters that
are fixed by judgment (c0, T0, white point, luminance weights) are recorded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


C0 = 2.5
T0 = 0.06
WHITE_BLEND = 0.95
# With the star/nebula split, the nebula layer is normalized to its own white point (book §7.3: the split
# exists so faint nebulae can be stretched without bloating stars). Its white is the NEB_WHITE_PCT
# percentile of the nebula layer, but at least NEB_WHITE_MIN_SIGMA background sigmas, so a field with
# no nebulosity is not stretched into its noise.
NEB_WHITE_PCT = 99.95
NEB_WHITE_MIN_SIGMA = 150.0


def F_closed(x: np.ndarray, s: float, c0: float = C0) -> np.ndarray:
    x = np.maximum(x, 0)
    return (c0 * c0 * np.log1p(x / (c0 * s)) + 0.5 * np.log1p((x / s) ** 2) - c0 * np.arctan(x / s)) / (1 + c0 * c0)


def t_mer(x: np.ndarray, s: float) -> np.ndarray:
    return np.clip(F_closed(np.clip(x, 0, 1), s) / F_closed(np.array(1.0), s), 0, 1)


def t_disp(x: np.ndarray, s: float) -> np.ndarray:
    return np.maximum(0, T0 + (1 - T0) * np.sign(x) * t_mer(np.abs(x), s))


@dataclass
class RenderParams:
    white: float
    sigma_bg: float              # in normalized units (x = I / white)
    white_neb: float | None = None   # the nebula layer's own white point, when the star split is used
    c0: float = C0
    T0: float = T0
    luminance: str = "L"
    star_split: bool = False
    notes: list[str] = field(default_factory=list)


def ratio_capped(rgb: np.ndarray, I: np.ndarray, s: float) -> np.ndarray:
    """Eq. (7.9) + pedestal. rgb, I normalized to the white point."""
    I_pos = np.maximum(I, 1e-12)
    T = t_mer(I_pos, s)
    mx = np.maximum(np.max(np.maximum(rgb, 0), axis=0), 1e-12)
    scap = np.minimum(T / I_pos, 1.0 / mx)
    out = np.maximum(rgb, 0) * scap
    # book §7.3: blending toward white above 95% display luminance restores white star cores (at the
    # price of the ratio property there); without it the cap leaves the brightest cores coloured and
    # no brighter than their surroundings
    wb = np.clip((T - WHITE_BLEND) / (1 - WHITE_BLEND), 0, 1)[None]
    out = out * (1 - wb) + wb
    disp = T0 + (1 - T0) * out
    achro = t_disp(I, s)
    return np.where(I > 0, disp, achro[None])


def render(rgb: np.ndarray | None, L: np.ndarray, var_L: np.ndarray, valid: np.ndarray,
           stars: np.ndarray | None = None, rgb_stars: np.ndarray | None = None) -> tuple[np.ndarray, RenderParams]:
    """rgb: (3, H, W) linear, colour-calibrated and luminance-coupled, or None for mono.
    stars: the restoration's point-source layer (a_s T_eta(x - x_s), included in L), used as the
    star/nebula split of Eq. (7.10); None renders without a split. rgb_stars: the star part of rgb,
    if known (one colour per star); otherwise rgb is split in proportion to stars / L.
    Returns a float display image in [0, 1], (3, H, W) or (H, W)."""
    Lv = L[valid]
    white = float(np.percentile(Lv, 99.98)) if Lv.size else 1.0
    white = max(white, 1e-12)
    sigma_bg = float(np.median(np.sqrt(var_L[valid]))) / white
    params = RenderParams(white, sigma_bg, luminance="L")
    split = stars is not None and bool(np.any(stars > 0))
    params.star_split = split
    if split:
        params.notes.append("star layer: point sources fitted with the empirical PSF before restoration, "
                            "rendered at the restored resolution (Eq. 7.10 with P_rest = T_eta)")
    st = np.maximum(stars, 0) if split else np.zeros_like(L)
    neb = L - st
    if rgb is None:
        T_neb = t_disp(neb / white, sigma_bg)
        if split:
            T_st = t_mer(st / white, sigma_bg)
            out = 1 - (1 - T_neb) * (1 - T_st)
        else:
            out = T_neb
        return np.where(valid, out, 0).astype(np.float32), params
    I = L / white
    x = rgb / white
    if split:
        frac = np.clip(st / np.maximum(np.abs(L), 1e-12), 0, 1)
        if rgb_stars is not None:
            x_st = np.maximum(rgb_stars, 0) / white
            x_neb = x - x_st
        else:
            x_st, x_neb = x * frac[None], x * (1 - frac[None])
        neb_v = neb[valid]
        sig_abs = sigma_bg * white
        wn = float(np.percentile(neb_v, NEB_WHITE_PCT)) if neb_v.size else white
        wn = float(np.clip(wn, NEB_WHITE_MIN_SIGMA * sig_abs, white))
        params.white_neb = wn
        params.notes.append(f"nebula layer white point {wn / sig_abs:.0f} sigma_bg "
                            f"({NEB_WHITE_PCT} percentile, floor {NEB_WHITE_MIN_SIGMA:g}); stars {white / sig_abs:.0f}")
        r = white / wn
        T_neb = ratio_capped(x_neb * r, I * (1 - frac) * r, sigma_bg * r)
        T_st = ratio_capped(x_st, I * frac, sigma_bg) - T0
        out = 1 - (1 - T_neb) * (1 - np.clip(T_st, 0, 1))
    else:
        out = ratio_capped(x, I, sigma_bg)
    return np.where(valid[None], np.clip(out, 0, 1), 0).astype(np.float32), params
