"""Denoisers for the low-light branch. Strength is set from the noise sigma
estimated by wavelet MAD (src.analyze.noise), times a configurable factor.

BM3D is the default (proposal). Non-local means is provided as a faster
alternative for large sweeps; which one is used is always logged.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import cv2
import numpy as np

from src.analyze.noise import estimate_noise_sigma


# BM3D is deterministic and slow (~8 s per 500 px image). Tuning variants that differ
# only in later stages (e.g. the exposure target) call it on identical inputs, so the
# last few outputs are memoized on (input bytes, sigma, method). Results are unchanged.
_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_CACHE_SIZE = 8


def _key(x: np.ndarray, sigma: float, method: str) -> tuple:
    return (hashlib.blake2b(x.tobytes(), digest_size=16).digest(), x.shape, float(sigma), method)


def denoise(img: np.ndarray, sigma: float, method: str = "bm3d") -> np.ndarray:
    """Denoise an RGB image in [0, 1] assuming white noise of std `sigma`."""
    if sigma <= 0:
        return img.astype(np.float32)
    x = np.clip(img, 0, 1).astype(np.float32)
    if method == "bm3d":
        k = _key(x, sigma, method)
        if k in _CACHE:
            _CACHE.move_to_end(k)
            return _CACHE[k].copy()
        out = _denoise_uncached(x, sigma, method)
        _CACHE[k] = out
        if len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
        return out.copy()
    return _denoise_uncached(x, sigma, method)


def _denoise_uncached(x: np.ndarray, sigma: float, method: str) -> np.ndarray:
    if method == "bm3d":
        import bm3d

        # bm3d_rgb divides each colour-transformed channel by its range, so a grayscale
        # image (R == G == B, constant chroma; 28 of the 1500 ImageNet val30 images)
        # comes back as NaN. Denoise such images as one channel instead.
        if _is_gray(x):
            out = np.repeat(np.asarray(bm3d.bm3d(x[..., 0], sigma_psd=float(sigma)))[..., None], 3, axis=2)
        else:
            out = bm3d.bm3d_rgb(x, sigma_psd=float(sigma))
            if not np.all(np.isfinite(out)):   # other degenerate colour ranges: per channel
                out = np.stack([bm3d.bm3d(x[..., k], sigma_psd=float(sigma)) for k in range(3)], axis=2)
        if not np.all(np.isfinite(out)):
            raise FloatingPointError("BM3D returned non-finite values")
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


def _is_gray(x: np.ndarray, tol: float = 1e-6) -> bool:
    return x.ndim == 3 and bool(np.abs(x[..., 0] - x[..., 1]).max() < tol
                                and np.abs(x[..., 0] - x[..., 2]).max() < tol)


def denoise_adaptive(img: np.ndarray, method: str = "bm3d", factor: float = 1.0,
                     min_sigma: float = 0.0) -> tuple[np.ndarray, float]:
    """Sigma-adaptive denoising: sigma = factor * MAD estimate. Returns (out, sigma used)."""
    sigma = factor * estimate_noise_sigma(img)
    if sigma <= min_sigma:
        return img.astype(np.float32), 0.0
    return denoise(img, sigma, method), float(sigma)
