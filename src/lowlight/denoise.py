"""Denoisers for the low-light branch. Strength is set from the noise sigma
estimated by wavelet MAD (src.analyze.noise), times a configurable factor.

BM3D is the default (proposal). Non-local means is provided as a faster
alternative for large sweeps; which one is used is always logged.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.analyze.noise import estimate_noise_sigma


def denoise(img: np.ndarray, sigma: float, method: str = "bm3d") -> np.ndarray:
    """Denoise an RGB image in [0, 1] assuming white noise of std `sigma`."""
    if sigma <= 0:
        return img.astype(np.float32)
    x = np.clip(img, 0, 1).astype(np.float32)
    if method == "bm3d":
        import bm3d

        out = bm3d.bm3d_rgb(x, sigma_psd=float(sigma))
    elif method == "nlmeans":
        h = float(np.clip(sigma * 255.0 * 1.0, 1, 100))
        u8 = (x * 255 + 0.5).astype(np.uint8)
        out = cv2.fastNlMeansDenoisingColored(u8, None, h, h, 7, 21).astype(np.float32) / 255.0
    elif method == "gaussian":
        out = cv2.GaussianBlur(x, (0, 0), max(sigma * 30, 0.5))
    elif method == "none":
        out = x
    else:
        raise ValueError(f"unknown denoiser {method}")
    return np.clip(out, 0, 1).astype(np.float32)


def denoise_adaptive(img: np.ndarray, method: str = "bm3d", factor: float = 1.0,
                     min_sigma: float = 0.0) -> tuple[np.ndarray, float]:
    """Sigma-adaptive denoising: sigma = factor * MAD estimate. Returns (out, sigma used)."""
    sigma = factor * estimate_noise_sigma(img)
    if sigma <= min_sigma:
        return img.astype(np.float32), 0.0
    return denoise(img, sigma, method), float(sigma)
