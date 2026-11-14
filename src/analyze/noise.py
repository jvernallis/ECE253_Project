"""Noise level estimation: wavelet MAD on the finest diagonal band
(Donoho's estimator, via skimage.restoration.estimate_sigma)."""
from __future__ import annotations

import numpy as np
from skimage.restoration import estimate_sigma


def estimate_noise_sigma(img: np.ndarray) -> float:
    """Gaussian noise std in [0, 1] units, averaged over channels.

    Note: real low-light noise is signal dependent (Poisson); this returns an
    effective average std, which is what the sigma-adaptive denoiser needs."""
    if img.ndim == 3:
        return float(estimate_sigma(img.astype(np.float64), channel_axis=-1, average_sigmas=True))
    return float(estimate_sigma(img.astype(np.float64)))
