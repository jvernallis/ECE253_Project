"""Simple baseline: unsharp masking, out = img + amount * (img - G_radius * img).

Implemented directly with OpenCV: skimage 0.26's `unsharp_mask` returned values
far from this formula in our environment (output mean ~0.003 for an input mean
~0.39), so we do not depend on it.
"""
from __future__ import annotations

import cv2
import numpy as np


def unsharp_mask(img: np.ndarray, radius: float = 2.0, amount: float = 1.0) -> np.ndarray:
    x = img.astype(np.float32)
    blurred = cv2.GaussianBlur(x, (0, 0), radius, borderType=cv2.BORDER_REFLECT)
    return np.clip(x + amount * (x - blurred), 0, 1).astype(np.float32)
