"""Minimal uncompressed 16-bit baseline TIFF writer (grey or RGB), no dependencies."""

from __future__ import annotations

import struct

import numpy as np


def write_tiff16(path: str, img: np.ndarray, description: str = "") -> None:
    """img: float in [0, 1], (H, W) or (3, H, W). Row 0 is written first (top of the picture)."""
    a = np.clip(np.nan_to_num(img), 0, 1)
    if a.ndim == 3:
        a = np.moveaxis(a, 0, -1)
    data = np.round(a * 65535).astype("<u2")
    h, w = data.shape[:2]
    spp = 1 if data.ndim == 2 else data.shape[2]
    pixels = data.tobytes()
    desc = (description or "MERIDIAN display master").encode("ascii", "replace") + b"\0"

    entries = []
    extra = b""
    header_len = 8
    n_tags = 11
    ifd_len = 2 + 12 * n_tags + 4
    offset = header_len + ifd_len

    def put_extra(b: bytes) -> int:
        nonlocal extra
        pos = offset + len(extra)
        extra += b
        if len(extra) % 2:
            extra += b"\0"
        return pos

    bps_off = put_extra(struct.pack("<" + "H" * spp, *([16] * spp))) if spp > 1 else None
    desc_off = put_extra(desc)
    data_off = offset + len(extra)

    def tag(code, typ, count, value):
        entries.append(struct.pack("<HHI", code, typ, count) + value)

    def short(v):
        return struct.pack("<HH", v, 0)

    def long(v):
        return struct.pack("<I", v)

    tag(256, 4, 1, long(w))
    tag(257, 4, 1, long(h))
    tag(258, 3, spp, short(16) if spp == 1 else long(bps_off))
    tag(259, 3, 1, short(1))
    tag(262, 3, 1, short(2 if spp == 3 else 1))
    tag(270, 2, len(desc), long(desc_off))
    tag(273, 4, 1, long(data_off))
    tag(277, 3, 1, short(spp))
    tag(278, 4, 1, long(h))
    tag(279, 4, 1, long(len(pixels)))
    tag(284, 3, 1, short(1))
    assert len(entries) == n_tags
    ifd = struct.pack("<H", n_tags) + b"".join(entries) + struct.pack("<I", 0)
    with open(path, "wb") as f:
        f.write(b"II*\0" + struct.pack("<I", header_len))
        f.write(ifd)
        f.write(extra)
        f.write(pixels)
