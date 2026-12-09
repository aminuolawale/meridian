"""Pass 2 memory model (book §8.3), used as the tile scheduler's admission control (DESIGN §6.2).

A model, not a measurement: it omits decompression buffers for M open files, the
page cache, Pass 1 products and the output mosaic.
"""

from __future__ import annotations

from dataclasses import dataclass

MIB = 1 << 20
GIB = 1 << 30

BYTES_PER_PIXEL_PER_FRAME = 4 + 4 + 2   # float32 flux, float32 variance, uint16 mask
# FFT work arrays, accumulators, PSF coefficient maps, background and coverage planes
# for a 320x320 buffered tile, as counted in run_memory_model() (reference script).
WORK_BYTES_320 = 8.419208526611328 * MIB


@dataclass(frozen=True)
class TileGeometry:
    core: int = 256
    halo: int = 32

    @property
    def buffered(self) -> int:
        return self.core + 2 * self.halo

    @classmethod
    def for_psf_radius(cls, r_psf: int, core: int = 256) -> "TileGeometry":
        """h_halo >= 2 R_psf keeps circular FFT wrap-around inside the discarded halo (Ex. 8.3)."""
        return cls(core=core, halo=max(32, 2 * r_psf))

    @property
    def fft_area_overhead(self) -> float:
        return (self.buffered / self.core) ** 2 - 1


def tile_host_bytes(n_frames: int, geom: TileGeometry = TileGeometry()) -> float:
    pixels = geom.buffered ** 2
    work = WORK_BYTES_320 * pixels / 320 ** 2
    return n_frames * pixels * BYTES_PER_PIXEL_PER_FRAME + work


def tile_gpu_fft_bytes(n_frames: int, geom: TileGeometry = TileGeometry()) -> int:
    """complex64 video memory to transform all frames of one tile in one batch."""
    return n_frames * geom.buffered ** 2 * 8


def max_concurrent_tiles(n_frames: int, budget_bytes: int, headroom: float = 0.25,
                         geom: TileGeometry = TileGeometry()) -> int:
    """Tiles that fit at once. 0 means even one tile does not fit: the scheduler must
    switch to frame-chunked rejection (DESIGN §6.2)."""
    return int(budget_bytes * (1 - headroom) // tile_host_bytes(n_frames, geom))


# ---------------------------------------------------------------------------------------------------
# What this implementation's Pass 2 actually holds per tile (the scheduler uses this, not the book's
# frame-stack count above). Measured with tracemalloc on one 320 px tile (bench tools/tile_peak.py):
# mono, 24 frames: 85 MiB; OSC Bayer drizzle, 64 frames x 3 colours: 308 MiB. Per frame and pixel: the
# samples (4 B per channel) plus flat, coverage, rejection and drizzle bookkeeping; per tile: FFT
# accumulators, transfer functions and the float64 coadd sums. The coefficients round the measurement
# up, so the model is a bound, not an estimate.
IMPL_BYTES_PER_FRAME_PIXEL = 20.0
IMPL_BYTES_PER_FRAME_CHANNEL_PIXEL = 10.0
IMPL_WORK_BYTES_320 = 24 * MIB


def pass2_tile_bytes(n_frames: int, n_channels: int, geom: TileGeometry = TileGeometry()) -> float:
    pixels = geom.buffered ** 2
    per = IMPL_BYTES_PER_FRAME_PIXEL + IMPL_BYTES_PER_FRAME_CHANNEL_PIXEL * n_channels
    return n_frames * pixels * per + IMPL_WORK_BYTES_320 * pixels / 320 ** 2


def pass2_concurrent_tiles(n_frames: int, n_channels: int, budget_bytes: int, headroom: float = 0.25,
                           geom: TileGeometry = TileGeometry()) -> int:
    """Tiles of this Pass 2 that fit in the budget at once (0: not even one)."""
    return int(budget_bytes * (1 - headroom) // pass2_tile_bytes(n_frames, n_channels, geom))
