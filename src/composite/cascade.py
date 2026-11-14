"""Composite restoration: run the low-light and blur branches in a chosen order.

order "enhance_then_deblur" (order A, the proposal's hypothesis: denoise/enhance
first, because deconvolution amplifies noise) or "deblur_then_enhance" (order B).

Stage gating (optional): the artifact-analysis scores of each stage's INPUT
decide whether the stage runs, so a clean image is not processed:
  enhance runs if mean luma < luma_max  or  noise sigma > sigma_min
  deblur  runs if estimated blur length >= blur_min_L  and  estimator score >= blur_min_score
Thresholds come from the config (tuned on validation).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.analyze.blur_psf import estimate_psf
from src.analyze.luma import luma_stats
from src.analyze.noise import estimate_noise_sigma
from src.degrade.blur import linear_motion_psf

ORDERS = ("enhance_then_deblur", "deblur_then_enhance")

EnhanceFn = Callable[[np.ndarray], tuple[np.ndarray, dict]]
DeblurFn = Callable[[np.ndarray, "np.ndarray | None"], tuple[np.ndarray, dict]]


@dataclass
class Gates:
    enabled: bool = False
    luma_max: float = 0.25
    sigma_min: float = 0.03
    blur_min_L: float = 4.0
    # The estimator always returns a best-matching L, even on sharp images, so the
    # deblur gate also requires a minimum matched-filter score. On skimage test
    # images, sharp inputs scored ~0.60-0.65 and blurred ones ~0.68-0.93.
    blur_min_score: float = 0.70


def _enhance_stage(x: np.ndarray, fn: EnhanceFn, gates: Gates, info: dict) -> np.ndarray:
    if gates.enabled:
        lum = luma_stats(x)["luma_mean"]
        sig = estimate_noise_sigma(x)
        run = lum < gates.luma_max or sig > gates.sigma_min
        info.update(gate_enh_luma=lum, gate_enh_sigma=sig, ran_enhance=int(run))
        if not run:
            return x
    else:
        info["ran_enhance"] = 1
    out, sub = fn(x)
    info.update({f"enh_{k}": v for k, v in sub.items() if np.isscalar(v) or isinstance(v, str)})
    return out


def _deblur_stage(x: np.ndarray, fn: DeblurFn, gates: Gates, info: dict,
                  psf_kwargs: dict | None, needs_psf: bool) -> np.ndarray:
    psf = None
    if gates.enabled or needs_psf:
        est = estimate_psf(x, **(psf_kwargs or {}))
        info.update(cascade_est_L=est.length, cascade_est_theta=est.theta,
                    cascade_est_score=est.length_score)
        psf = linear_motion_psf(est.length, est.theta)
        if gates.enabled:
            run = est.length >= gates.blur_min_L and est.length_score >= gates.blur_min_score
            info["ran_deblur"] = int(run)
            if not run:
                return x
    if not gates.enabled:
        info["ran_deblur"] = 1
    out, sub = fn(x, psf)
    info.update({f"deb_{k}": v for k, v in sub.items() if np.isscalar(v) or isinstance(v, str)})
    return out


def cascade(img: np.ndarray, order: str, enhance_fn: EnhanceFn, deblur_fn: DeblurFn,
            gates: Gates | None = None, psf_kwargs: dict | None = None,
            deblur_needs_psf: bool = True) -> tuple[np.ndarray, dict]:
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    gates = gates or Gates()
    info: dict = {"order": order, "gating": int(gates.enabled)}
    x = img
    if order == "enhance_then_deblur":
        x = _enhance_stage(x, enhance_fn, gates, info)
        x = _deblur_stage(x, deblur_fn, gates, info, psf_kwargs, deblur_needs_psf)
    else:
        x = _deblur_stage(x, deblur_fn, gates, info, psf_kwargs, deblur_needs_psf)
        x = _enhance_stage(x, enhance_fn, gates, info)
    return x, info
