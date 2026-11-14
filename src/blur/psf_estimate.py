"""PSF estimation for the blur branch (thin layer over src.analyze.blur_psf)."""
from __future__ import annotations

import numpy as np

from src.analyze.blur_psf import PSFEstimate, estimate_psf
from src.degrade.blur import linear_motion_psf


def psf_from_estimate(est: PSFEstimate) -> np.ndarray:
    return linear_motion_psf(est.length, est.theta)


def estimate_psf_array(img: np.ndarray, **kwargs) -> tuple[np.ndarray, PSFEstimate]:
    """Estimate (L, theta) and return the PSF array plus the estimate record.
    kwargs go to estimate_psf (crop_size, crop_mode, welch_window, whiten, L_range)."""
    est = estimate_psf(img, **kwargs)
    return psf_from_estimate(est), est
