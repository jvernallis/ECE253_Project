"""Simple low-light baselines: global histogram equalization and fixed gamma."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.exposure import equalize_hist


def hist_eq_luma(img: np.ndarray, nbins: int = 256) -> np.ndarray:
    """Global histogram equalization of the luma (Y of YCrCb); chroma kept."""
    ycc = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = equalize_hist(ycc[..., 0], nbins=nbins).astype(np.float32)
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1).astype(np.float32)


def gamma_correct(img: np.ndarray, gamma: float = 1 / 2.2) -> np.ndarray:
    """out = img ** gamma (gamma < 1 brightens)."""
    return np.power(np.clip(img, 0, 1), gamma).astype(np.float32)
