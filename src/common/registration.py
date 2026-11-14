"""Register a hand-held (blurred) capture to its tripod reference.

Method: ORB features + RANSAC homography as initialization (falls back to
identity), refined with OpenCV ECC (homography) on Gaussian-smoothed grayscale
at reduced resolution. Both images are smoothed so the sharp reference is
comparable to the blurred capture.

Residual = 1 - zero-mean normalized cross-correlation between the warped
capture and the reference (both smoothed), over the overlapping region.
Pairs with residual above the configured threshold are excluded from PSNR/SSIM
and from NAFNet fine-tuning. The warp H maps reference pixel coordinates to
capture coordinates (OpenCV ECC convention); use `warp_to_ref` to apply it.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RegResult:
    H: np.ndarray              # 3x3, reference coords -> capture coords (full resolution)
    residual: float            # 1 - NCC after warping (lower is better)
    ecc: float                 # ECC correlation reported by OpenCV (nan if ECC failed)
    init: str                  # "orb" | "identity"
    success: bool

    def H_str(self) -> str:
        return ";".join(f"{v:.8g}" for v in self.H.ravel())


def _gray_small(img: np.ndarray, scale: float, sigma: float) -> np.ndarray:
    g = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img.astype(np.float32)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (0, 0), sigma) if sigma > 0 else g


def _orb_init(fixed: np.ndarray, moving: np.ndarray) -> np.ndarray | None:
    orb = cv2.ORB_create(3000)
    f8 = (np.clip(fixed, 0, 1) * 255).astype(np.uint8)
    m8 = (np.clip(moving, 0, 1) * 255).astype(np.uint8)
    kf, df = orb.detectAndCompute(f8, None)
    km, dm = orb.detectAndCompute(m8, None)
    if df is None or dm is None or len(kf) < 8 or len(km) < 8:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(df, dm)
    if len(matches) < 8:
        return None
    pf = np.float32([kf[m.queryIdx].pt for m in matches])
    pm = np.float32([km[m.trainIdx].pt for m in matches])
    H, inliers = cv2.findHomography(pf, pm, cv2.RANSAC, 3.0)  # fixed -> moving
    if H is None or inliers is None or inliers.sum() < 8:
        return None
    return H.astype(np.float32)


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        a, b = a[mask], b[mask]
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def warp_to_ref(moving: np.ndarray, H: np.ndarray, ref_shape: tuple[int, int]) -> np.ndarray:
    """Resample the capture into the reference frame (H: ref coords -> capture coords)."""
    h, w = ref_shape
    return cv2.warpPerspective(moving.astype(np.float32), H.astype(np.float64), (w, h),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT)


def register_pair(moving: np.ndarray, fixed: np.ndarray, max_side: int = 512,
                  smooth_sigma: float = 2.0, iterations: int = 200, eps: float = 1e-6,
                  use_orb: bool = True) -> RegResult:
    """Register `moving` (blurred capture) to `fixed` (reference). Images must have
    the same size (resize both to the working resolution first)."""
    if moving.shape[:2] != fixed.shape[:2]:
        moving = cv2.resize(moving, (fixed.shape[1], fixed.shape[0]), interpolation=cv2.INTER_AREA)
    scale = min(1.0, max_side / max(fixed.shape[:2]))
    fs = _gray_small(fixed, scale, smooth_sigma)
    ms = _gray_small(moving, scale, smooth_sigma)
    init = "identity"
    W = np.eye(3, dtype=np.float32)
    if use_orb:
        Ho = _orb_init(_gray_small(fixed, scale, 0), _gray_small(moving, scale, 0))
        if Ho is not None:
            W, init = Ho, "orb"
    ecc = float("nan")
    ok = True
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps)
        ecc, W = cv2.findTransformECC(fs, ms, W, cv2.MOTION_HOMOGRAPHY, crit, None, 1)
    except cv2.error:
        ok = init == "orb"
    S = np.diag([scale, scale, 1.0])
    H = np.linalg.inv(S) @ W.astype(np.float64) @ S
    warped = warp_to_ref(_gray_small(moving, 1.0, 0), H, fixed.shape[:2])
    hgt, wid = fixed.shape[:2]
    mask_valid = cv2.warpPerspective(np.ones((hgt, wid), np.float32), H, (wid, hgt),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5
    sig = smooth_sigma / max(scale, 1e-6)
    r = 1.0 - ncc(cv2.GaussianBlur(warped, (0, 0), sig),
                  cv2.GaussianBlur(_gray_small(fixed, 1.0, 0), (0, 0), sig), mask_valid)
    return RegResult(H=H, residual=float(r), ecc=float(ecc), init=init, success=ok)
