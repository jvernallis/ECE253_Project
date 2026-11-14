"""Luminance statistics (Rec. 709 luma of the sRGB values)."""
from __future__ import annotations

import numpy as np

from src.common.io import rgb_to_luma


def luma_stats(img: np.ndarray) -> dict[str, float]:
    y = rgb_to_luma(img) if img.ndim == 3 else img.astype(np.float32)
    return {
        "luma_mean": float(y.mean()),
        "luma_median": float(np.median(y)),
        "luma_p05": float(np.percentile(y, 5)),
        "luma_p95": float(np.percentile(y, 95)),
        "dark_fraction": float((y < 0.1).mean()),
    }
