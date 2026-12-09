"""Bayer-lattice drizzle (book §8.2): coverage check before Pass 2."""

from types import SimpleNamespace

import numpy as np

from meridian.pipeline.pass2 import bayer_drizzle_coverage


def _session(shifts, H=200, W=300):
    """Frames related to the reference by pure shifts (superpixel units)."""
    frames = []
    for dx, dy in shifts:
        inv = SimpleNamespace(inverse=lambda x, y, dx=dx, dy=dy: (np.asarray(x) + dx, np.asarray(y) + dy))
        frames.append(SimpleNamespace(reg=inv, shape=(H, W)))
    group = SimpleNamespace(bayer="RGGB", channels=["R", "G", "B"], accepted=frames)
    return SimpleNamespace(ref_shape=(H, W)), group


def test_dithered_session_drizzles():
    rng = np.random.default_rng(0)
    gm, g = _session(rng.uniform(-5, 5, (80, 2)))
    cov = bayer_drizzle_coverage(gm, g)
    assert cov["ok"], cov
    assert all(0.7 < v < 1.3 for v in cov["median_share"].values())


def test_undithered_session_falls_back():
    gm, g = _session(np.zeros((80, 2)) + 0.01)
    cov = bayer_drizzle_coverage(gm, g)
    assert not cov["ok"] and "does not spread" in cov["reason"]


def test_whole_superpixel_dithers_fall_back():
    """Integer superpixel shifts move every photosite onto one of the same colour: no new colour."""
    rng = np.random.default_rng(1)
    gm, g = _session(rng.integers(-5, 6, (80, 2)).astype(float))
    assert not bayer_drizzle_coverage(gm, g)["ok"]


def test_too_few_frames_fall_back():
    rng = np.random.default_rng(2)
    gm, g = _session(rng.uniform(-5, 5, (12, 2)))
    cov = bayer_drizzle_coverage(gm, g)
    assert not cov["ok"] and "too few" in cov["reason"]

