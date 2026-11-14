"""Auto exposure: choose a gain so the median luma of the output hits a target.

Used by the adapted Retinex (proposal Sec. 5.3): instead of a fixed gamma or a
fixed gain, the final gain/offset is set from the luminance histogram.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from src.common.io import rgb_to_luma


def median_luma(img: np.ndarray) -> float:
    return float(np.median(rgb_to_luma(img) if img.ndim == 3 else img))


def solve_gain(apply: Callable[[float], np.ndarray], target: float, lo: float = 1e-3,
               hi: float = 100.0, tol: float = 1e-3, max_iter: int = 60) -> float:
    """Bisection (in log gain) for g with median_luma(apply(g)) == target.

    `apply(g)` must be monotone non-decreasing in g. If the target is out of reach
    the nearest bound is returned."""
    if median_luma(apply(hi)) < target:
        return hi
    if median_luma(apply(lo)) > target:
        return lo
    a, b = np.log(lo), np.log(hi)
    for _ in range(max_iter):
        m = 0.5 * (a + b)
        val = median_luma(apply(float(np.exp(m))))
        if abs(val - target) < tol:
            return float(np.exp(m))
        if val < target:
            a = m
        else:
            b = m
    return float(np.exp(0.5 * (a + b)))


def gain_offset_map(x: np.ndarray, target: float, black_pct: float = 1.0,
                    white_pct: float = 99.0) -> tuple[np.ndarray, dict]:
    """Map an arbitrary-range image to [0, 1]: offset puts the black_pct percentile
    at 0, the base scale puts white_pct at 1, then a gain (bisection) makes the
    median luma equal `target`. Returns (out, params)."""
    lo = float(np.percentile(x, black_pct))
    hi = float(np.percentile(x, white_pct))
    base = (x - lo) / max(hi - lo, 1e-8)

    def apply(g: float) -> np.ndarray:
        return np.clip(g * base, 0, 1)

    g = solve_gain(apply, target)
    return apply(g).astype(np.float32), {"offset": lo, "scale": hi - lo, "gain": g}


def auto_gain(img: np.ndarray, target: float) -> tuple[np.ndarray, float]:
    """Plain auto exposure on an image in [0, 1]: out = clip(g * img)."""
    g = solve_gain(lambda gg: np.clip(gg * img, 0, 1), target)
    return np.clip(g * img, 0, 1).astype(np.float32), g
