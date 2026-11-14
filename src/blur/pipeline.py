"""Conventional blur pipeline: estimate PSF -> deconvolve (Wiener or RL),
with K / iterations either fixed (tuned on validation) or chosen per image.

selection = "fixed"   : use `param` (the "unmodified" row uses a fixed value)
            "entropy" : per-image min-entropy choice over `grid` (our modification)
            "psnr"    : per-image max-PSNR choice (needs `ref`; comparison only)
psf_source = "estimate" (default) | "given" (pass `psf`, e.g. the true synthetic PSF
             for an oracle ablation)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .entropy_select import select_by_entropy, select_by_psnr
from .psf_estimate import estimate_psf_array
from .wiener_rl import deconvolve


def blur_conventional(img: np.ndarray, method: str = "wiener", selection: str = "fixed",
                      param: float | None = None, grid: Sequence[float] | None = None,
                      classifier=None, ref: np.ndarray | None = None,
                      psf: np.ndarray | None = None, psf_kwargs: dict | None = None,
                      include_identity: bool = False, max_clip_frac: float | None = 0.05
                      ) -> tuple[np.ndarray, dict]:
    info: dict = {"deconv": method, "selection": selection}
    if psf is None:
        psf, est = estimate_psf_array(img, **(psf_kwargs or {}))
        info.update(psf_source="estimate", est_L=est.length, est_theta=est.theta,
                    est_score=est.length_score)
    else:
        info["psf_source"] = "given"
    if selection == "fixed":
        if param is None:
            raise ValueError("fixed selection needs `param`")
        out = deconvolve(img, psf, method, param)
        info.update(sel_param=param, sel_at_edge=0)
        return out, info
    if not grid:
        raise ValueError("entropy/psnr selection needs a `grid`")
    if selection == "entropy":
        if classifier is None:
            raise ValueError("entropy selection needs a classifier")
        res = select_by_entropy(img, psf, method, grid, classifier, include_identity, max_clip_frac)
    elif selection == "psnr":
        if ref is None:
            raise ValueError("psnr selection needs a reference image")
        res = select_by_psnr(img, psf, method, grid, ref, include_identity)
    else:
        raise ValueError(f"unknown selection {selection}")
    info.update(res.summary())
    return res.restored, info
