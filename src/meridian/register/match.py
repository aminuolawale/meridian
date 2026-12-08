"""Blind star-pattern registration: triangle invariants, consensus, polynomial refinement.

This registers frames to a reference frame. It is not absolute astrometry: the
Gaia DR3 plate solve of the design needs an offline catalogue this build does not
ship (DESIGN §13). When the reference frame carries a WCS from the capture
software, the output inherits it through this registration.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .transform import PolyTransform


@dataclass
class Registration:
    forward: PolyTransform      # frame pixel -> reference pixel
    inverse: PolyTransform      # reference pixel -> frame pixel
    n_matches: int
    rms: float                  # px, in the reference grid
    rotation_deg: float
    scale: float


class RegistrationError(RuntimeError):
    pass


def _triangles(xy: np.ndarray, k: int = 6) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(xy)
    tris = set()
    for i in range(len(xy)):
        _, nn = tree.query(xy[i], k=min(k + 1, len(xy)))
        for a, b in combinations(nn[1:], 2):
            tris.add(tuple(sorted((i, int(a), int(b)))))
    tris = np.array(sorted(tris), dtype=int)
    if len(tris) == 0:
        return tris, np.zeros((0, 2))
    p = xy[tris]
    d = np.stack([np.linalg.norm(p[:, 1] - p[:, 2], axis=1),
                  np.linalg.norm(p[:, 0] - p[:, 2], axis=1),
                  np.linalg.norm(p[:, 0] - p[:, 1], axis=1)], axis=1)
    # order vertices by the opposite side length so correspondences are consistent
    order = np.argsort(d, axis=1)
    tris = np.take_along_axis(tris, order, axis=1)
    ds = np.take_along_axis(d, order, axis=1)
    inv = np.column_stack([ds[:, 2] / np.maximum(ds[:, 1], 1e-9), ds[:, 1] / np.maximum(ds[:, 0], 1e-9)])
    good = (ds[:, 0] > 5) & (inv[:, 0] < 10)
    return tris[good], inv[good]


def _similarity(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares rotation+scale+translation (Umeyama, no reflection)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    cov = b.T @ a / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, d]) @ vt
    var = (a ** 2).sum() / len(src)
    sc = (s * [1, d]).sum() / max(var, 1e-12)
    A = sc * r
    return A, md - A @ ms


def register(src: np.ndarray, ref: np.ndarray, n_bright: int = 40, tol_px: float = 2.0,
             max_order: int = 3, min_matches: int = 6) -> Registration:
    """src, ref: (N, 2) star positions sorted brightest first."""
    if len(src) < 4 or len(ref) < 4:
        raise RegistrationError(f"too few stars (frame {len(src)}, reference {len(ref)})")
    s_xy, r_xy = src[:n_bright], ref[:n_bright]
    s_tri, s_inv = _triangles(s_xy)
    r_tri, r_inv = _triangles(r_xy)
    if len(s_tri) == 0 or len(r_tri) == 0:
        raise RegistrationError("no usable star triangles")
    tree = cKDTree(r_inv)
    dist, idx = tree.query(s_inv, k=3, distance_upper_bound=0.02)
    ref_tree = cKDTree(ref)

    best = (0, None)
    tried = 0
    for si in np.argsort(dist[:, 0]):
        for j in range(3):
            if not np.isfinite(dist[si, j]):
                break
            A, t = _similarity(s_xy[s_tri[si]], r_xy[r_tri[idx[si, j]]])
            sc = np.sqrt(abs(np.linalg.det(A)))
            if not 0.8 < sc < 1.25:
                continue
            moved = src @ A.T + t
            dd, _ = ref_tree.query(moved, distance_upper_bound=tol_px * 2)
            n_in = int(np.isfinite(dd).sum())
            if n_in > best[0]:
                best = (n_in, (A, t))
            tried += 1
        if tried > 400 or best[0] > max(30, 0.6 * min(len(src), len(ref))):
            break
    if best[1] is None or best[0] < min_matches:
        raise RegistrationError(f"no consistent star pattern (best consensus {best[0]})")

    A, t = best[1]
    pts = src @ A.T + t
    fwd = None
    tol = tol_px * 2
    for it in range(6):
        dd, ii = ref_tree.query(pts, distance_upper_bound=tol)
        ok = np.isfinite(dd)
        # one-to-one: keep the closest source for each reference star
        pairs = {}
        for k in np.nonzero(ok)[0]:
            r = ii[k]
            if r not in pairs or dd[k] < dd[pairs[r]]:
                pairs[r] = k
        si = np.array(list(pairs.values()), dtype=int)
        ri = np.array(list(pairs.keys()), dtype=int)
        if si.size < min_matches:
            raise RegistrationError(f"only {si.size} matched stars after refinement")
        order = 1 if si.size < 30 else (2 if si.size < 120 or max_order < 3 else 3)
        order = min(order, max_order)
        fwd = PolyTransform.fit(src[si], ref[ri], order)
        px, py = fwd(src[si, 0], src[si, 1])
        res = np.hypot(px - ref[ri, 0], py - ref[ri, 1])
        rms_clip = 1.4826 * np.median(res) + 1e-3
        keep = res < max(3 * rms_clip, 0.3)
        fwd = PolyTransform.fit(src[si][keep], ref[ri][keep], order)
        allx, ally = fwd(src[:, 0], src[:, 1])
        pts = np.column_stack([allx, ally])
        tol = max(tol_px * 0.75, 3 * rms_clip)
    px, py = fwd(src[si][keep, 0], src[si][keep, 1])
    res = np.hypot(px - ref[ri][keep, 0], py - ref[ri][keep, 1])
    inv = PolyTransform.fit(ref[ri][keep], src[si][keep], fwd.order)
    J = fwd.jacobian(*fwd.center)
    rot = float(np.degrees(np.arctan2(J[1, 0], J[0, 0])))
    return Registration(fwd, inv, int(keep.sum()), float(np.sqrt(np.mean(res ** 2))), rot,
                        float(np.sqrt(abs(np.linalg.det(J)))))
