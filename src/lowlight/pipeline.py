"""Conventional low-light pipeline: denoise -> MSRCR (default order).

Variants (for the comparison table and ablations):
  sigma_mode = "adaptive" (MAD estimate x factor) | "fixed" (cfg value) | "none"
  order      = "denoise_first" (proposal) | "enhance_first" (ablation)
  mapping    = "fixed" (unmodified Retinex) | "auto" (median-luma target, ours)
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.analyze.noise import estimate_noise_sigma

from .denoise import denoise
from .retinex import RetinexParams, msrcr


def lowlight_conventional(img: np.ndarray, retinex: RetinexParams | None = None,
                          denoiser: str = "bm3d", sigma_mode: str = "adaptive",
                          sigma_factor: float = 1.0, fixed_sigma: float = 0.02,
                          order: str = "denoise_first") -> tuple[np.ndarray, dict]:
    retinex = retinex or RetinexParams()
    info: dict = {"denoiser": denoiser, "sigma_mode": sigma_mode, "order": order,
                  "mapping": retinex.mapping}

    def _sigma(x: np.ndarray) -> float:
        if sigma_mode == "none" or denoiser == "none":
            return 0.0
        if sigma_mode == "fixed":
            return float(fixed_sigma)
        if sigma_mode == "adaptive":
            return float(sigma_factor * estimate_noise_sigma(x))
        raise ValueError(f"unknown sigma_mode {sigma_mode}")

    if order == "denoise_first":
        s = _sigma(img)
        x = denoise(img, s, denoiser) if s > 0 else img
        out, rinfo = msrcr(x, retinex)
    elif order == "enhance_first":
        x, rinfo = msrcr(img, retinex)
        s = _sigma(x)
        out = denoise(x, s, denoiser) if s > 0 else x
    else:
        raise ValueError(f"unknown order {order}")
    info.update(sigma_used=s, **{f"retinex_{k}": v for k, v in rinfo.items()})
    return out, info


def retinex_params_from_cfg(cfg: dict | None) -> RetinexParams:
    cfg = dict(cfg or {})
    p = RetinexParams()
    if "scales" in cfg:
        cfg["scales"] = tuple(cfg["scales"])
    if cfg.get("weights") is not None:
        cfg["weights"] = tuple(cfg["weights"])
    known = {k: v for k, v in cfg.items() if hasattr(p, k)}
    return replace(p, **known)
