"""The 16-bit MASK plane (book §8.1). Bit assignments are part of the file format."""

from __future__ import annotations

from enum import IntFlag

from astropy.io import fits


class MaskBit(IntFlag):
    SATURATED = 1 << 0
    COSMIC_RAY = 1 << 1
    STREAK = 1 << 2          # Radon-detected satellite/aircraft trail
    SUBSTITUTED = 1 << 3     # outlier replaced by a robust estimate (§3.5)
    EDGE = 1 << 4            # partial coverage near the mosaic edge
    NO_COVERAGE = 1 << 5
    HOT_PIXEL = 1 << 6
    DEAD_PIXEL = 1 << 7
    NONLINEAR = 1 << 8       # above the sensor's linear range
    LOW_CONFIDENCE = 1 << 9  # a gate flagged this region (e.g. >12% rejection)


def write_bit_definitions(header: fits.Header) -> None:
    """Make files self-describing: one MB_<NAME> keyword per bit."""
    for bit in MaskBit:
        header[f"MB_{bit.name}"[:8]] = (int(bit), bit.name)


def read_bit_definitions(header: fits.Header) -> dict[str, int]:
    return {header.comments[k]: int(header[k]) for k in header if k.startswith("MB_")}
