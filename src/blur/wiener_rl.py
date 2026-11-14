"""Wiener (Eq. 1) and Richardson-Lucy (Eq. 2) deconvolution with edge tapering.

Wiener, Eq. 1:   F_hat = conj(H) / (|H|^2 + K) * G     (constant noise-to-signal K)
RL, Eq. 2:       f_{k+1} = f_k * ( h_flip (corr) g / (h * f_k) )

Both run on each RGB channel. To limit ringing from the periodic boundary of
the FFT, the image is padded by reflection and edge-tapered (as in MATLAB's
edgetaper: blend the image with its blurred version near the borders, weighted by
the PSF autocorrelation), then cropped back after deconvolution.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.signal import fftconvolve


# ------------------------------------------------------------------ helpers
def psf2otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """OTF of a centered PSF for an image of `shape` (real FFT layout)."""
    pad = np.zeros(shape, np.float64)
    kh, kw = psf.shape
    pad[:kh, :kw] = psf
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.rfft2(pad)


def _taper_weights(n: int, proj: np.ndarray) -> np.ndarray:
    """1-D edgetaper weight: 1 - normalized autocorrelation of the PSF projection,
    wrapped around the array ends."""
    ac = np.correlate(proj, proj, mode="full")
    ac = ac / ac.max()
    k = len(proj)
    beta = np.zeros(n)
    beta[:k] = ac[k - 1:]
    beta[n - (k - 1):] += ac[:k - 1]
    return 1.0 - np.clip(beta, 0, 1)


def edgetaper(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Blend img with its circularly blurred version near the borders."""
    h, w = img.shape[:2]
    alpha = np.outer(_taper_weights(h, psf.sum(axis=1)), _taper_weights(w, psf.sum(axis=0)))
    H = psf2otf(psf, (h, w))
    chans = img[..., None] if img.ndim == 2 else img
    blurred = np.stack([np.fft.irfft2(np.fft.rfft2(chans[..., c]) * H, s=(h, w))
                        for c in range(chans.shape[2])], axis=-1)
    if img.ndim == 2:
        blurred = blurred[..., 0]
        a = alpha
    else:
        a = alpha[..., None]
    return a * img + (1 - a) * blurred


def _pad(img: np.ndarray, p: int) -> np.ndarray:
    pw = ((p, p), (p, p)) + (((0, 0),) if img.ndim == 3 else ())
    return np.pad(img, pw, mode="symmetric")


def _crop(img: np.ndarray, p: int) -> np.ndarray:
    return img[p:-p, p:-p] if p > 0 else img


# ------------------------------------------------------------------- Wiener
def wiener_eq1(img: np.ndarray, psf: np.ndarray, K: float, pad: int | None = None,
               taper: bool = True, clip: bool = True) -> np.ndarray:
    """Eq. 1 with constant K. `pad` defaults to the PSF size."""
    pad = psf.shape[0] if pad is None else pad
    x = _pad(img.astype(np.float64), pad) if pad else img.astype(np.float64)
    if taper:
        x = edgetaper(x, psf)
    h, w = x.shape[:2]
    H = psf2otf(psf.astype(np.float64), (h, w))
    filt = np.conj(H) / (np.abs(H) ** 2 + K)
    chans = x[..., None] if x.ndim == 2 else x
    out = np.stack([np.fft.irfft2(np.fft.rfft2(chans[..., c]) * filt, s=(h, w))
                    for c in range(chans.shape[2])], axis=-1)
    out = out[..., 0] if x.ndim == 2 else out
    out = _crop(out, pad)
    return (np.clip(out, 0, 1) if clip else out).astype(np.float32)


def wiener_path(img: np.ndarray, psf: np.ndarray, Ks: Iterable[float], pad: int | None = None,
                taper: bool = True) -> dict[float, np.ndarray]:
    """Wiener results for several K values, sharing the padding/taper/FFT work."""
    pad = psf.shape[0] if pad is None else pad
    x = _pad(img.astype(np.float64), pad) if pad else img.astype(np.float64)
    if taper:
        x = edgetaper(x, psf)
    h, w = x.shape[:2]
    H = psf2otf(psf.astype(np.float64), (h, w))
    chans = x[..., None] if x.ndim == 2 else x
    G = [np.fft.rfft2(chans[..., c]) for c in range(chans.shape[2])]
    out = {}
    for K in Ks:
        filt = np.conj(H) / (np.abs(H) ** 2 + K)
        r = np.stack([np.fft.irfft2(g * filt, s=(h, w)) for g in G], axis=-1)
        r = r[..., 0] if x.ndim == 2 else r
        out[float(K)] = np.clip(_crop(r, pad), 0, 1).astype(np.float32)
    return out


# --------------------------------------------------------- Richardson-Lucy
def richardson_lucy_path(img: np.ndarray, psf: np.ndarray, iterations: Iterable[int],
                         pad: int | None = None, taper: bool = True,
                         eps: float = 1e-6) -> dict[int, np.ndarray]:
    """Eq. 2, returning snapshots after each requested iteration count
    (one run up to max(iterations), so a grid costs the same as its largest value)."""
    its = sorted(set(int(i) for i in iterations))
    pad = psf.shape[0] if pad is None else pad
    g = _pad(img.astype(np.float64), pad) if pad else img.astype(np.float64)
    if taper:
        g = edgetaper(g, psf)
    g = np.clip(g, eps, None)
    k = psf.astype(np.float64)[..., None] if g.ndim == 3 else psf.astype(np.float64)
    k_flip = k[::-1, ::-1]
    f = g.copy()
    out: dict[int, np.ndarray] = {}
    if 0 in its:
        out[0] = np.clip(_crop(f, pad), 0, 1).astype(np.float32)
    for it in range(1, its[-1] + 1):
        est = fftconvolve(f, k, mode="same", axes=(0, 1))
        ratio = g / np.maximum(est, eps)
        f = f * fftconvolve(ratio, k_flip, mode="same", axes=(0, 1))
        if it in its:
            out[it] = np.clip(_crop(f, pad), 0, 1).astype(np.float32)
    return out


def richardson_lucy(img: np.ndarray, psf: np.ndarray, num_iter: int, **kw) -> np.ndarray:
    return richardson_lucy_path(img, psf, [num_iter], **kw)[num_iter]


def deconvolve(img: np.ndarray, psf: np.ndarray, method: str, param: float) -> np.ndarray:
    """method 'wiener' (param = K) or 'rl' (param = iterations)."""
    if method == "wiener":
        return wiener_eq1(img, psf, float(param))
    if method == "rl":
        return richardson_lucy(img, psf, int(param))
    raise ValueError(f"unknown deconvolution method {method}")
