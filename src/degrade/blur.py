"""Eq. 5 of the proposal: y = h_{L,theta} * x + n with a linear motion PSF.

Angle convention (used everywhere in this repo): theta in degrees, measured
counter-clockwise from the +x axis (image columns, to the right) with +y pointing
UP (towards row 0). theta and theta + 180 describe the same PSF, so angles are
reported modulo 180.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def psf_size(length: float) -> int:
    """Odd kernel size that holds a line of the given length at any angle."""
    n = int(math.ceil(length)) + 3
    return n if n % 2 == 1 else n + 1


def linear_motion_psf(length: float, theta_deg: float, size: int | None = None) -> np.ndarray:
    """Linear motion PSF of length L (pixels) at angle theta, normalized to sum 1.

    The line is integrated with sub-pixel sampling and bilinear splatting, so
    non-integer lengths and arbitrary angles are handled smoothly. L <= 1 gives a
    delta (no blur)."""
    size = size or psf_size(length)
    if size % 2 == 0:
        raise ValueError("PSF size must be odd")
    psf = np.zeros((size, size), np.float64)
    c = size // 2
    if length <= 1.0:
        psf[c, c] = 1.0
        return psf.astype(np.float32)
    n = max(int(math.ceil(length * 16)), 2)
    t = -length / 2 + (np.arange(n) + 0.5) * length / n
    th = math.radians(theta_deg)
    cols = c + t * math.cos(th)
    rows = c - t * math.sin(th)          # +y is up
    r0, c0 = np.floor(rows).astype(int), np.floor(cols).astype(int)
    fr, fc = rows - r0, cols - c0
    for dr, dc, w in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc),
                      (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
        np.add.at(psf, (r0 + dr, c0 + dc), w)
    psf /= psf.sum()
    return psf.astype(np.float32)


def apply_psf(img: np.ndarray, psf: np.ndarray, border: int = cv2.BORDER_REFLECT) -> np.ndarray:
    """Convolve (not correlate) an image (HxW or HxWxC, float) with a PSF."""
    k = cv2.flip(psf.astype(np.float32), -1)
    out = cv2.filter2D(img.astype(np.float32), -1, k, borderType=border)
    return out


def motion_blur(img: np.ndarray, length: float, theta_deg: float, noise_sigma: float = 0.0,
                rng: np.random.Generator | None = None, clip: bool = True) -> np.ndarray:
    """Eq. 5: blur with h_{L,theta} and add white Gaussian noise of std noise_sigma."""
    y = apply_psf(img, linear_motion_psf(length, theta_deg))
    if noise_sigma > 0:
        rng = rng or np.random.default_rng()
        y = y + rng.normal(0.0, noise_sigma, size=y.shape).astype(np.float32)
    return np.clip(y, 0, 1).astype(np.float32) if clip else y.astype(np.float32)
