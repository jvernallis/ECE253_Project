"""Eq. 6 of the proposal: y = Poisson(kappa * x^gamma) + N(0, sigma^2).

Poisson sampling needs a photon count, so we use a photon scale Q:
    y = Poisson(Q * kappa * x^gamma) / Q + N(0, sigma^2),   clipped to [0, 1].
Q (photons at full scale) must be logged with every result.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class LowLightParams:
    kappa: float
    gamma: float
    sigma: float
    Q: float

    def as_dict(self) -> dict:
        return asdict(self)


def low_light(img: np.ndarray, kappa: float, gamma: float, sigma: float, Q: float,
              rng: np.random.Generator | None = None) -> np.ndarray:
    if not 0 < kappa <= 1:
        raise ValueError("kappa must be in (0, 1]")
    if Q <= 0:
        raise ValueError("photon scale Q must be positive")
    rng = rng or np.random.default_rng()
    x = np.clip(img.astype(np.float64), 0, 1)
    lam = Q * kappa * np.power(x, gamma)
    y = rng.poisson(lam) / Q
    if sigma > 0:
        y = y + rng.normal(0.0, sigma, size=y.shape)
    return np.clip(y, 0, 1).astype(np.float32)


def low_light_mean(img: np.ndarray, kappa: float, gamma: float) -> np.ndarray:
    """Noise-free expected value kappa * x^gamma (useful for tests and analysis)."""
    return (kappa * np.power(np.clip(img, 0, 1), gamma)).astype(np.float32)
