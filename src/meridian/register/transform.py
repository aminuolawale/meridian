"""2-D polynomial coordinate transforms (affine at order 1, SIP-like distortion at 2-3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _terms(u: np.ndarray, v: np.ndarray, order: int) -> np.ndarray:
    return np.stack([u ** (d - q) * v ** q for d in range(order + 1) for q in range(d + 1)], axis=-1)


@dataclass
class PolyTransform:
    order: int
    cx: np.ndarray            # coefficients for x_out
    cy: np.ndarray            # coefficients for y_out
    center: tuple[float, float]
    scale: float

    def __call__(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        t = _terms((x - self.center[0]) / self.scale, (y - self.center[1]) / self.scale, self.order)
        return t @ self.cx, t @ self.cy

    @classmethod
    def fit(cls, src: np.ndarray, dst: np.ndarray, order: int, center=None, scale=None,
            weights: np.ndarray | None = None) -> "PolyTransform":
        center = center if center is not None else (float(src[:, 0].mean()), float(src[:, 1].mean()))
        scale = scale if scale is not None else float(max(np.ptp(src[:, 0]), np.ptp(src[:, 1]), 1.0) / 2)
        t = _terms((src[:, 0] - center[0]) / scale, (src[:, 1] - center[1]) / scale, order)
        w = np.ones(len(src)) if weights is None else weights
        tw = t * w[:, None]
        cx = np.linalg.lstsq(tw, dst[:, 0] * w, rcond=None)[0]
        cy = np.linalg.lstsq(tw, dst[:, 1] * w, rcond=None)[0]
        return cls(order, cx, cy, center, scale)

    def jacobian(self, x: float, y: float, eps: float = 0.5) -> np.ndarray:
        x0, y0 = self(np.array([x - eps, x + eps, x, x]), np.array([y, y, y - eps, y + eps]))
        return np.array([[x0[1] - x0[0], x0[3] - x0[2]], [y0[1] - y0[0], y0[3] - y0[2]]]) / (2 * eps)

    def to_dict(self) -> dict:
        return {"order": self.order, "cx": self.cx.tolist(), "cy": self.cy.tolist(),
                "center": list(self.center), "scale": self.scale}

    @classmethod
    def from_dict(cls, d: dict) -> "PolyTransform":
        return cls(d["order"], np.array(d["cx"]), np.array(d["cy"]), tuple(d["center"]), d["scale"])

    @classmethod
    def identity(cls) -> "PolyTransform":
        return cls(1, np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), (0.0, 0.0), 1.0)
