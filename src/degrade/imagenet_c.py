"""ImageNet-C motion blur via the `imagecorruptions` package.

Its kernel is not exactly Eq. 5 (it uses its own motion kernel with a random
angle), so Eq. 5 blur with known (L, theta) is generated separately in blur.py.
"""
from __future__ import annotations

from importlib.metadata import version

import numpy as np

from src.common.io import to_float, to_uint8


def imagecorruptions_version() -> str:
    return version("imagecorruptions")


def imagenet_c_motion_blur(img: np.ndarray, severity: int, seed: int) -> np.ndarray:
    """Apply ImageNet-C motion blur (severity 1-5). The package draws its angle from
    numpy's global RNG, so we seed it per call for reproducibility."""
    if not 1 <= severity <= 5:
        raise ValueError("severity must be 1..5")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from imagecorruptions import corrupt
    state = np.random.get_state()
    try:
        np.random.seed(seed % (2**32))
        out = corrupt(to_uint8(img), corruption_name="motion_blur", severity=severity)
    finally:
        np.random.set_state(state)
    return to_float(np.asarray(out))
