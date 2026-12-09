"""Multi-frame background separation (book §4.2-4.3, Eq. 4.5) and its fallbacks.

Every frame sees the same sky S plus its own smooth background B_m. Differencing
each frame against the mean over frames removes S exactly, whatever the nebula
looks like, so B_m can be fitted to the temporal differences without any
star/nebula mask:

    parallactic model:  B_m = c_m + g_m u_m + q_m u_m^2,   u_m = x cos psi_m + y sin psi_m
                        psi_m = phi0 + s * (parallactic angle of frame m)

(the light-pollution gradient points to the horizon, which turns against the sky
as the night goes on). phi0 and the handedness s are found by a profile search.
What it cannot see (book §4.3): any background that is static on the sky, and
the overall pedestal. Gates: the condition number of the scaled normal matrix
and the temporal-difference chi-square. On failure the fallback is a free
quadratic per frame on the same differences (it removes only the
frame-to-frame variation), followed by a surface fit on the stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _features(x: np.ndarray, y: np.ndarray, psi: float) -> np.ndarray:
    u = x * np.cos(psi) + y * np.sin(psi)
    return np.stack([u, u * u, np.ones_like(u)], axis=1)


def _free_features(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.stack([x, y, x * x, x * y, y * y, np.ones_like(x)], axis=1)


@dataclass
class BackgroundFit:
    model: str                        # "parallactic" | "free_quadratic" | "none"
    params: np.ndarray                # (M, n_feat) per frame, in normalized-flux units
    phi0_deg: float | None
    handedness: int | None
    condition: float
    chi2_td: float
    chi2_threshold: float
    dof: int
    angle_span_deg: float | None
    notes: list[str] = field(default_factory=list)

    def evaluate(self, m: int, x: np.ndarray, y: np.ndarray, psi_m: float | None) -> np.ndarray:
        """B_m at normalized reference coordinates x, y in [-1, 1] (normalized-flux units)."""
        if self.model == "none":
            return np.zeros_like(x)
        if self.model == "parallactic":
            psi = np.radians(self.phi0_deg + self.handedness * psi_m)
            u = x * np.cos(psi) + y * np.sin(psi)
            g, q, c = self.params[m]
            return c + g * u + q * u * u
        a = self.params[m]
        return a[0] * x + a[1] * y + a[2] * x * x + a[3] * x * y + a[4] * y * y + a[5]

    def diagnostics(self) -> dict[str, Any]:
        return {"model": self.model, "condition": self.condition, "chi2_td": self.chi2_td,
                "chi2_threshold": self.chi2_threshold, "dof": self.dof, "phi0_deg": self.phi0_deg,
                "handedness": self.handedness, "angle_span_deg": self.angle_span_deg, "notes": self.notes}


def _solve(Y: np.ndarray, W: np.ndarray, feats: list[np.ndarray], fix_first_const: bool):
    """Temporal-difference least squares for per-frame features.

    Y: (M, P) normalized superpixel values; W: (M, P) inverse variances;
    feats[m]: (P, K). Returns params (M, K), residual array (M, P), normal-matrix condition.
    """
    M, P = Y.shape
    K = feats[0].shape[1]
    D = Y - Y.mean(0, keepdims=True)
    # Design: row (m, p) = sum_k fac_mk f_k(p), fac = delta - 1/M. Build dense columns (M*K);
    # P*M rows can be large, so accumulate the normal equations frame by frame.
    w = W.mean(0)  # one weight per superpixel keeps the difference structure exact
    F = np.concatenate(feats, axis=1)            # (P, M*K)
    G = (F * w[:, None]).T @ F                   # (MK, MK): sum_p w f_k,i f_l,j
    AtA = np.zeros_like(G)
    for k in range(M):
        sk = slice(k * K, (k + 1) * K)
        AtA[sk, sk] += G[sk, sk]
    AtA -= G / M
    Atb = np.concatenate([(feats[k] * (w * D[k])[:, None]).sum(0) for k in range(M)])
    keep = np.ones(M * K, bool)
    if fix_first_const:
        keep[K - 1] = False                       # c_1 = 0: the pedestal is not identifiable
    A = AtA[np.ix_(keep, keep)]
    b = Atb[keep]
    d = np.sqrt(np.maximum(np.diag(A), 1e-300))
    As = A / d[:, None] / d[None, :]
    ev = np.linalg.eigvalsh(As)
    # Exact null directions (e.g. the frame-mean of a shared feature, which the sky absorbs) are a
    # gauge, not ill-conditioning: report the condition of the identifiable part and their count.
    nz = ev > ev[-1] * 1e-10
    n_null = int((~nz).sum())
    cond = float(ev[-1] / ev[nz][0])
    sol = np.zeros(M * K)
    sol[keep] = np.linalg.lstsq(As, b / d, rcond=1e-10)[0] / d
    params = sol.reshape(M, K)
    model = np.stack([feats[m] @ params[m] for m in range(M)])
    resid = D - (model - model.mean(0, keepdims=True))
    return params, resid, cond, n_null


def fit_background(Y: np.ndarray, sigma: np.ndarray, x: np.ndarray, y: np.ndarray,
                   par_angle_deg: np.ndarray | None, cond_limit: float = 1e3,
                   chi2_sigma: float = 3.0, phi0_step: float = 3.0) -> BackgroundFit:
    """Y: (M, P) superpixel values divided by each frame's flux scale; sigma: (M, P) their noise.
    x, y: (P,) normalized reference coordinates. par_angle_deg: (M,) or None."""
    M, P = Y.shape
    W = 1.0 / np.maximum(sigma, 1e-12) ** 2
    notes: list[str] = []

    def chi2_of(resid, n_par):
        dof = max(M * P - n_par - P, 1)
        # Var of a temporal difference ~ sigma^2 (1 - 1/M)
        c2 = float(np.sum(resid ** 2 * W) / (1 - 1 / M) / dof)
        return c2, dof, 1 + chi2_sigma * np.sqrt(2 / dof)

    if M < 3:
        return BackgroundFit("none", np.zeros((M, 3)), None, None, float("inf"), float("nan"), float("nan"),
                             0, None, ["fewer than 3 frames: no multi-frame background model"])

    best = None
    if par_angle_deg is not None and np.all(np.isfinite(par_angle_deg)):
        span = float(np.ptp(np.unwrap(np.radians(par_angle_deg))) * 180 / np.pi)
        for s in (1, -1):
            for phi0 in np.arange(0.0, 180.0, phi0_step):
                psis = np.radians(phi0 + s * par_angle_deg)
                feats = [_features(x, y, p) for p in psis]
                params, resid, cond, _ = _solve(Y, W, feats, True)
                ss = float(np.sum(resid ** 2 * W))
                if best is None or ss < best[0]:
                    best = (ss, phi0, s, params, resid, cond)
        ss, phi0, s, params, resid, cond = best

    # The free quadratic per frame is the nested, more flexible alternative. Its chi2 tells how well
    # *any* smooth per-frame model does under our superpixel noise model, which on real data is
    # usually optimistic (seeing changes star halos inside superpixels). The parallactic model is
    # accepted when it is well conditioned and fits nearly as well as the free model (a relative
    # test), and when the free model itself is consistent with the noise within a factor of 2.
    feats_free = [_free_features(x, y)] * M
    p_free, r_free, cond_free, null_free = _solve(Y, W, feats_free, False)
    c2_free, dof_free, thr_free = chi2_of(r_free, 6 * M - null_free)
    free = BackgroundFit("free_quadratic", p_free, None, None, cond_free, c2_free, thr_free, dof_free,
                         None, notes)

    if best is not None:
        c2, dof, thr = chi2_of(resid, 3 * M - 1 + 2)
        rel = c2 / max(c2_free, 1e-12)
        rel_thr = 1 + chi2_sigma * np.sqrt(2 / dof)
        fit = BackgroundFit("parallactic", params, float(phi0), int(s), cond, c2, thr, dof, span, notes)
        ok_cond = cond < cond_limit
        ok_rel = rel < rel_thr
        ok_abs = c2_free < 2.0
        if ok_cond and ok_rel and ok_abs:
            notes.append(f"parallactic model accepted: span {span:.1f} deg, cond {cond:.3g}, chi2_td {c2:.3f} "
                         f"(free quadratic {c2_free:.3f})")
            return fit
        why = []
        if not ok_cond:
            why.append(f"condition {cond:.3g} >= {cond_limit:.0e} (parallactic span {span:.1f} deg)")
        if not ok_rel:
            why.append(f"chi2_td {c2:.3f} vs {c2_free:.3f} for a free quadratic (ratio {rel:.3f} > {rel_thr:.3f}): "
                       "the gradient does not follow the parallactic angle")
        if not ok_abs:
            why.append(f"even a free quadratic leaves chi2_td {c2_free:.2f} (clouds, or structure the "
                       "superpixel noise model does not capture)")
        notes.append("parallactic model rejected: " + "; ".join(why))
    else:
        notes.append("parallactic model unavailable: no time/site/pointing in headers")
    notes.append(f"fallback free quadratic per frame: chi2_td {c2_free:.3f}, cond {cond_free:.3g} "
                 f"({null_free} gauge directions: the frame-mean background is left to the stack surface)")
    free.angle_span_deg = None if best is None else span
    return free


# ---------------------------------------------------------------------------
# Surface on the stack (GCV-chosen polynomial with asymmetric clipping)
# ---------------------------------------------------------------------------

def _poly2d(x: np.ndarray, y: np.ndarray, deg: int) -> np.ndarray:
    return np.stack([x ** (d - q) * y ** q for d in range(deg + 1) for q in range(d + 1)], axis=-1)


@dataclass
class SurfaceFit:
    degree: int
    coeffs: np.ndarray
    gcv: dict[int, float]
    n_used: int
    n_total: int
    emission_fraction: float = 0.0     # share of the image masked as emission before the fit
    pedestal_shift_sigma: float = 0.0  # re-anchoring of the constant term, in per-pixel sigma
    noise_ratio: float = float("nan")  # blank-sky noise / VAR's prediction

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _poly2d(x, y, self.degree) @ self.coeffs


def fit_surface(values: np.ndarray, sigma: np.ndarray, x: np.ndarray, y: np.ndarray,
                max_degree: int = 4, lo: float = 3.0, hi: float = 1.5) -> SurfaceFit:
    """Degree by generalized cross-validation; asymmetric clipping excludes emission (hi) more than
    noise (lo). This is the step the book warns can carve moats around faint extended emission."""
    ok0 = np.isfinite(values) & np.isfinite(sigma)
    gcv: dict[int, float] = {}
    fits: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for deg in range(0, max_degree + 1):
        T = _poly2d(x, y, deg)
        keep = ok0.copy()
        c = None
        for _ in range(8):
            c = np.linalg.lstsq(T[keep] / sigma[keep, None], values[keep] / sigma[keep], rcond=None)[0]
            r = (values - T @ c) / sigma
            s = 1.4826 * np.median(np.abs(r[keep])) + 1e-12
            new = ok0 & (r > -lo * s) & (r < hi * s)
            if np.array_equal(new, keep):
                break
            keep = new
        n, p = int(keep.sum()), T.shape[1]
        if n <= p + 1:
            break
        rss = float(np.sum(((values - T @ c) / sigma)[keep] ** 2))
        gcv[deg] = n * rss / (n - p) ** 2
        fits[deg] = (c, keep)
    best = min(gcv, key=gcv.get)
    c, keep = fits[best]
    return SurfaceFit(best, c, gcv, int(keep.sum()), int(ok0.sum()))
