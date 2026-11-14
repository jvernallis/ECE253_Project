"""Multi-scale Retinex with color restoration (MSRCR, Jobson et al. 1997), Eq. 3.

SSR:  R_i = log I_i - log(F_sigma * I_i)           (Gaussian surround F)
MSR:  R_i = sum_n w_n R_{n,i}                       (scales ~15, 80, 250 px; equal weights)
CR:   C_i = beta * (log(alpha I_i) - log(sum_c I_c))
MSRCR = C_i * R_i, followed by a final gain/offset to the display range.

Final mapping ("gain/offset"), see docs/decisions.md:
 - "fixed"  (unmodified method): percentile stretch, black at 1%, white at 99%.
 - "auto"   (our modification): same offset, plus a gain chosen by bisection so
            the median luma reaches a configured target (tuned on validation).

Scales are given for a 1024-px long side and rescaled to the actual image size.
An optional histogram rule widens the scales for darker images (off by default;
see docs/decisions.md for why this is a placeholder awaiting Jesse's choice).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .auto_exposure import gain_offset_map


@dataclass
class RetinexParams:
    scales: tuple[float, ...] = (15.0, 80.0, 250.0)
    weights: tuple[float, ...] | None = None          # None = equal
    reference_long_side: int = 1024
    alpha: float = 125.0
    beta: float = 46.0
    color_restoration: bool = True
    mapping: str = "fixed"                            # "fixed" | "auto"
    target_median: float = 0.45                       # used when mapping == "auto"
    black_pct: float = 1.0
    white_pct: float = 99.0
    scale_rule: str = "resolution"                    # "resolution" | "histogram"
    histogram_k: float = 0.0                          # widening factor for the histogram rule
    extra: dict = field(default_factory=dict)


def gaussian_surround(channel: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; large sigmas are computed on a downsampled image for speed."""
    if sigma <= 12:
        return cv2.GaussianBlur(channel, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    f = sigma / 6.0
    h, w = channel.shape[:2]
    small = cv2.resize(channel, (max(1, int(round(w / f))), max(1, int(round(h / f)))),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f, borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def effective_scales(img: np.ndarray, p: RetinexParams) -> list[float]:
    s = max(img.shape[:2]) / p.reference_long_side
    scales = [sc * s for sc in p.scales]
    if p.scale_rule == "histogram" and p.histogram_k > 0:
        y = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        dark = float((y < 0.1).mean())
        scales = [sc * (1.0 + p.histogram_k * dark) for sc in scales]
    return scales


def msrcr_raw(img: np.ndarray, p: RetinexParams) -> np.ndarray:
    """Unmapped MSRCR output (arbitrary range)."""
    I = np.clip(img, 0, 1).astype(np.float32) * 255.0 + 1.0
    logI = np.log(I)
    scales = effective_scales(img, p)
    w = p.weights or tuple(1.0 / len(scales) for _ in scales)
    R = np.zeros_like(I)
    for sc, wn in zip(scales, w):
        surround = np.stack([gaussian_surround(I[..., c], sc) for c in range(3)], axis=-1)
        R += wn * (logI - np.log(np.maximum(surround, 1e-6)))
    if p.color_restoration:
        C = p.beta * (np.log(p.alpha * I) - np.log(I.sum(axis=2, keepdims=True)))
        R = C * R
    return R


def msrcr(img: np.ndarray, p: RetinexParams | None = None) -> tuple[np.ndarray, dict]:
    """MSRCR with the configured final mapping. Returns (image in [0, 1], info)."""
    p = p or RetinexParams()
    R = msrcr_raw(img, p)
    if p.mapping == "fixed":
        lo, hi = np.percentile(R, [p.black_pct, p.white_pct])
        out = np.clip((R - lo) / max(hi - lo, 1e-8), 0, 1).astype(np.float32)
        info = {"offset": float(lo), "scale": float(hi - lo), "gain": 1.0}
    elif p.mapping == "auto":
        out, info = gain_offset_map(R, p.target_median, p.black_pct, p.white_pct)
    else:
        raise ValueError(f"unknown mapping {p.mapping}")
    info["scales"] = effective_scales(img, p)
    return out, info
