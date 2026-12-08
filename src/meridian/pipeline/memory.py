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
