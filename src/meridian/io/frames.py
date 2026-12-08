"""Reading raw frames and the header facts the pipeline needs (DESIGN §7 `ingest`).

Header conventions differ between capture programs (ASIAIR, N.I.N.A., Voyager,
MaxIm DL, SharpCap, Seestar); every lookup here tries the common spellings and
records None when a fact is missing rather than guessing.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from astropy.io import fits

FITS_EXTENSIONS = (".fit", ".fits", ".fts", ".fit.fz", ".fits.fz")

KIND_SYNONYMS = {
    "light": ("light", "science", "object"),
    "bias": ("bias", "offset", "zero"),
    "darkflat": ("dark flat", "darkflat", "flat dark", "flatdark", "dark_flat"),
    "dark": ("dark",),
    "flat": ("flat",),
}


@dataclass
class FrameInfo:
    path: str
    hdu: int
    kind: str                      # light | dark | flat | bias | darkflat
    is_master: bool
    shape: tuple[int, int]         # (H, W) of the stored (raw) array
    exptime: float | None
    filter: str | None
    bayer: str | None              # e.g. "RGGB" for one-shot-colour sensors
    date_obs: datetime | None      # exposure start, UTC
    ra_deg: float | None
    dec_deg: float | None
    site_lat: float | None
    site_lon: float | None
    egain: float | None            # e-/ADU from header, if any
    temp: float | None
    binning: int
    saturation_adu: float | None
    has_wcs: bool
    header: fits.Header = field(repr=False, default_factory=fits.Header)

    @property
    def mid_time(self) -> datetime | None:
        if self.date_obs is None:
            return None
        return self.date_obs + timedelta(seconds=0.5 * (self.exptime or 0.0))

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


def is_fits(path: str) -> bool:
    return path.lower().endswith(FITS_EXTENSIONS)


def _first(h: fits.Header, *keys: str) -> Any:
    for k in keys:
        if k in h and h[k] not in (None, ""):
            return h[k]
    return None


def _float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(str(v).strip())
    except ValueError:
        return None


def parse_sexagesimal(v: Any, hours: bool = False) -> float | None:
    """'13 30 02.709' -> degrees (x15 if hours); numbers pass through."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    parts = re.split(r"[\s:dhms°'\"]+", str(v).strip())
    parts = [p for p in parts if p]
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if not nums:
        return None
    sign = -1.0 if str(v).strip().startswith("-") else 1.0
    deg = abs(nums[0]) + (nums[1] / 60 if len(nums) > 1 else 0) + (nums[2] / 3600 if len(nums) > 2 else 0)
    deg *= sign
    return deg * 15.0 if hours else deg


def _parse_date(v: Any) -> datetime | None:
    if not v:
        return None
    s = str(v).strip().rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def classify_kind(h: fits.Header, path: str) -> str | None:
    texts = [str(_first(h, "IMAGETYP", "FRAME", "FRAMETYP", "IMGTYPE") or "").lower()]
    texts.append(os.path.basename(path).lower())
    texts.append(os.path.basename(os.path.dirname(path)).lower())
    for text in texts:
        if not text:
            continue
        for kind in ("darkflat", "bias", "dark", "flat", "light"):
            if any(s in text for s in KIND_SYNONYMS[kind]):
                return kind
    return None


def _image_hdu(hdul: fits.HDUList) -> int | None:
    for i, h in enumerate(hdul):
        if h.is_image and h.header.get("NAXIS", 0) == 2:
            return i
    return None


def read_info(path: str) -> FrameInfo | None:
    """Header facts for one file, or None if it holds no 2-D image."""
    with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
        idx = _image_hdu(hdul)
        if idx is None:
            return None
        h = hdul[idx].header.copy()
        if idx > 0:
            for k, v in hdul[0].header.items():
                if k not in h and k not in ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "COMMENT", "HISTORY", ""):
                    h[k] = v
    kind = classify_kind(h, path) or "light"
    base = os.path.basename(path).lower()
    parent = os.path.basename(os.path.dirname(path)).lower()
    ncombine = int(_float(_first(h, "NCOMBINE", "STACKCNT", "NFRAMES")) or 1)
    is_master = "master" in base or "master" in parent or ncombine > 1
    bayer = _first(h, "BAYERPAT", "COLORTYP", "CFA-PAT", "MOSAIC")
    bayer = str(bayer).strip().upper() if bayer else None
    if bayer and not re.fullmatch(r"[RGB]{4}", bayer):
        bayer = None
    bitpix = h.get("BITPIX", 16)
    sat = _float(_first(h, "SATURATE", "DATAMAX"))
    if sat is None and bitpix in (8, 16):
        sat = 255.0 if bitpix == 8 else 65535.0
    ra = _float(_first(h, "RA")) if isinstance(_first(h, "RA"), (int, float)) else None
    if ra is None:
        ra = parse_sexagesimal(_first(h, "OBJCTRA", "RA"), hours=True)
    dec = _float(_first(h, "DEC")) if isinstance(_first(h, "DEC"), (int, float)) else None
    if dec is None:
        dec = parse_sexagesimal(_first(h, "OBJCTDEC", "DEC"))
    if ra is None and "CRVAL1" in h:
        ra, dec = float(h["CRVAL1"]), float(h["CRVAL2"])
    exptime = _float(_first(h, "EXPTIME", "EXPOSURE", "EXP"))
    if exptime is None:
        m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:s|sec)(?![a-z])", base)
        exptime = float(m.group(1)) if m else None
    return FrameInfo(
        path=path,
        hdu=idx,
        kind=kind,
        is_master=is_master,
        shape=(int(h["NAXIS2"]), int(h["NAXIS1"])),
        exptime=exptime,
        filter=(str(_first(h, "FILTER", "FILTNAM", "FILT")).strip() or None) if _first(h, "FILTER", "FILTNAM", "FILT") else None,
        bayer=bayer,
        date_obs=_parse_date(_first(h, "DATE-OBS", "DATE_OBS", "DATE-BEG")),
        ra_deg=ra,
        dec_deg=dec,
        site_lat=parse_sexagesimal(_first(h, "SITELAT", "OBSLAT", "LAT-OBS")),
        site_lon=parse_sexagesimal(_first(h, "SITELONG", "OBSLONG", "LONG-OBS", "SITELON")),
        egain=_float(_first(h, "EGAIN", "GAINE", "E-GAIN")),
        temp=_float(_first(h, "CCD-TEMP", "CCDTEMP", "SET-TEMP")),
        binning=int(_float(_first(h, "XBINNING", "BINNING", "CCDXBIN")) or 1),
        saturation_adu=sat,
        has_wcs=str(h.get("CTYPE1", "")).startswith("RA") and ("CD1_1" in h or "CDELT1" in h or "PC1_1" in h),
        header=h,
    )


def read_data(info: FrameInfo, section: tuple[slice, slice] | None = None) -> np.ndarray:
    """float32 pixels in ADU (BZERO/BSCALE applied); optionally a rectangle only.

    Scaling is applied here so the file can stay memory-mapped and a rectangle
    read touches only the rows it needs.
    """
    with fits.open(info.path, memmap=True, do_not_scale_image_data=True) as hdul:
        hdu = hdul[info.hdu]
        bzero = float(hdu.header.get("BZERO", 0.0))
        bscale = float(hdu.header.get("BSCALE", 1.0))
        raw = hdu.data if section is None else hdu.section[section]
        out = np.array(raw, dtype=np.float32)
    if bscale != 1.0:
        out *= np.float32(bscale)
    if bzero != 0.0:
        out += np.float32(bzero)
    return out


def bayer_offsets(pattern: str) -> dict[str, list[tuple[int, int]]]:
    """Positions (dy, dx) inside the 2x2 cell for each colour."""
    out: dict[str, list[tuple[int, int]]] = {"R": [], "G": [], "B": []}
    for i, c in enumerate(pattern):
        out[c].append((i // 2, i % 2))
    return out


def lst_deg(t: datetime, lon_deg: float) -> float:
    """Local mean sidereal time in degrees (IAU 1982 GMST; ~0.1 s accuracy, no IERS download)."""
    jd = t.timestamp() / 86400.0 + 2440587.5
    d = jd - 2451545.0
    tt = d / 36525.0
    gmst = 280.46061837 + 360.98564736629 * d + 0.000387933 * tt * tt - tt ** 3 / 38710000.0
    return (gmst + lon_deg) % 360.0


def parallactic_angle_deg(t: datetime, lon: float, lat: float, ra: float, dec: float) -> float:
    """Angle from celestial north to the zenith direction, measured through east."""
    h = math.radians(lst_deg(t, lon) - ra)
    phi, d = math.radians(lat), math.radians(dec)
    return math.degrees(math.atan2(math.sin(h), math.tan(phi) * math.cos(d) - math.sin(d) * math.cos(h)))


def altitude_deg(t: datetime, lon: float, lat: float, ra: float, dec: float) -> float:
    h = math.radians(lst_deg(t, lon) - ra)
    phi, d = math.radians(lat), math.radians(dec)
    return math.degrees(math.asin(math.sin(phi) * math.sin(d) + math.cos(phi) * math.cos(d) * math.cos(h)))
