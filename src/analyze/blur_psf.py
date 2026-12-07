"""Linear motion PSF estimation (length L, angle theta) from the log spectrum.

Method (proposal Sec. 5.2):
1. Pick an edge-rich square crop (highest mean gradient magnitude on a grid,
   or a given ROI) of the grayscale image at working resolution.
2. Remove the mean, apply a 2-D Hann window, take log |FFT| (shifted).
3. Subtract the radial mean of the log spectrum. This removes the roughly
   isotropic 1/f fall-off of natural images and keeps the anisotropic blur
   pattern: dark parallel stripes perpendicular to the motion direction.
4. Radon transform of the (disk-masked) normalized log spectrum. Projections
   taken along the stripes keep the full oscillation, so the projection angle
   with the largest variance is the motion direction theta. (Calibrated: in
   skimage's convention the Radon angle equals our theta, CCW from +x, y up.)
5. On the profile at theta, the stripes are spaced N/L frequency bins apart
   (sinc zeros of a box of length L). We estimate the spacing by matching the
   profile against the expected log|sinc(L t / N)| pattern over a grid of L
   (matched filter = normalized correlation), refined by a parabolic fit.
   A cepstrum-style estimate (dominant frequency of the profile) is returned
   for comparison/debugging.
Two additions beyond the plain method, both needed on real image content
(found while testing on skimage images; see the module tests):
 - Laplacian pre-whitening and Welch averaging of Hann-windowed sub-windows,
   so that spectral leakage and periodogram speckle do not fill the stripes;
 - joint (theta, L) refinement around the Radon-variance peaks (see estimate_psf).

Limits (proposal Sec. 6): needs visible texture; non-uniform or rotational
motion does not fit a linear PSF; very short blurs (L < ~4 px) are unreliable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.transform import radon

from src.common.io import rgb_to_luma


@dataclass
class PSFEstimate:
    length: float
    theta: float                     # degrees, [0, 180)
    angle_score: float               # peak/median ratio of the Radon variance curve
    length_score: float              # best normalized correlation for L
    length_cepstrum: float           # alternative estimate (debug)
    crop_box: tuple[int, int, int]   # (row, col, size)
    details: dict = field(default_factory=dict, repr=False)


def to_gray(img: np.ndarray) -> np.ndarray:
    """Grayscale float32 image (Rec. 709 luma for RGB input)."""
    if img.ndim == 2:
        return img.astype(np.float32)
    return rgb_to_luma(img)


def select_crop(gray: np.ndarray, size: int, stride: int | None = None,
                mode: str = "roi") -> tuple[int, int, int]:
    """Return (row, col, size) of the crop used for estimation.

    mode='roi': the window with the highest mean gradient magnitude on a grid;
    mode='center': the central window; mode='full': the largest central square."""
    h, w = gray.shape
    if mode == "full":
        size = min(h, w)
        return (h - size) // 2, (w - size) // 2, size
    size = min(size, h, w)
    if mode == "center":
        return (h - size) // 2, (w - size) // 2, size
    if mode != "roi":
        raise ValueError(f"unknown crop mode {mode}")
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ii = cv2.integral(mag)
    stride = stride or max(size // 4, 1)
    best, best_rc = -1.0, (0, 0)
    for r in range(0, h - size + 1, stride):
        for c in range(0, w - size + 1, stride):
            s = ii[r + size, c + size] - ii[r, c + size] - ii[r + size, c] + ii[r, c]
            if s > best:
                best, best_rc = s, (r, c)
    return best_rc[0], best_rc[1], size


def prewhiten(gray: np.ndarray) -> np.ndarray:
    """Laplacian filter: multiplies the spectrum by ~(u^2+v^2), flattening the 1/f
    fall-off of natural images. It is linear and isotropic, so the blur's zero
    pattern is unchanged, but leakage from strong low frequencies no longer fills
    in the dark stripes."""
    return cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)


def normalized_log_spectrum(crop: np.ndarray, window: int | None = None,
                            eps: float = 1e-6) -> np.ndarray:
    """Log power spectrum of the crop with its radial mean removed.

    With `window` < crop size, Hann-windowed sub-windows (50% overlap) inside the
    crop are averaged (Welch's method), which reduces the speckle of a single
    periodogram. Returns an array of size `window` x `window`."""
    size = crop.shape[0]
    n = window or size
    win = np.outer(np.hanning(n), np.hanning(n))
    step = max(n // 2, 1)
    acc = np.zeros((n, n))
    count = 0
    for r in range(0, size - n + 1, step):
        for c in range(0, size - n + 1, step):
            x = crop[r:r + n, c:c + n]
            x = (x - x.mean()) * win
            acc += np.abs(np.fft.fft2(x)) ** 2
            count += 1
    P = np.fft.fftshift(acc / max(count, 1))
    S = 0.5 * np.log(P + eps * P.max() + 1e-20)
    return S - _radial_mean(S)


def _radial_mean(S: np.ndarray) -> np.ndarray:
    n = S.shape[0]
    c = n // 2
    rr, cc = np.mgrid[:n, :n]
    r = np.sqrt((rr - c) ** 2 + (cc - c) ** 2)
    ri = np.round(r).astype(int)
    sums = np.bincount(ri.ravel(), weights=S.ravel())
    counts = np.maximum(np.bincount(ri.ravel()), 1)
    return (sums / counts)[ri]


def _disk(n: int, r_min: float, r_max: float) -> np.ndarray:
    c = n // 2
    rr, cc = np.mgrid[:n, :n]
    r = np.sqrt((rr - c) ** 2 + (cc - c) ** 2)
    return (r >= r_min) & (r <= r_max)


def radon_profiles(S: np.ndarray, angles: np.ndarray, r_min: float, r_max: float
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Mean of S along lines (Radon / line length). Returns (profiles[t, angle], t)."""
    n = S.shape[0]
    m = _disk(n, r_min, r_max).astype(np.float64)
    num = radon(S * m, theta=angles, circle=True)
    den = radon(m, theta=angles, circle=True)
    prof = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    t = np.arange(num.shape[0]) - num.shape[0] // 2
    valid = (den > 0.5 * den.max(axis=0, keepdims=True))
    prof = np.where(valid, prof, np.nan)
    return prof, t


def _sinc_template(L: float, t: np.ndarray, n: int, floor: float = 1e-2) -> np.ndarray:
    return np.log(np.abs(np.sinc(L * t / n)) + floor)


def _highpass(v: np.ndarray, sigma: float) -> np.ndarray:
    """Remove the smooth trend from a 1-D profile (Gaussian smoothing, reflect)."""
    k = int(3 * sigma) * 2 + 1
    smooth = cv2.GaussianBlur(v.reshape(1, -1).astype(np.float64), (k, 1), sigma,
                              borderType=cv2.BORDER_REFLECT).ravel()
    return v - smooth


def _fold(profiles: np.ndarray, t: np.ndarray, t_min: float) -> tuple[np.ndarray, np.ndarray]:
    """Average the symmetric halves of profiles[t, k] onto |t| bins >= t_min.
    NaN entries (outside the disk) are ignored. Returns (folded[|t|, k], |t| values)."""
    at = np.abs(t).astype(int)
    keep_t = at >= t_min
    vals = np.where(np.isfinite(profiles), profiles, 0.0)[keep_t]
    w = np.isfinite(profiles)[keep_t].astype(float)
    idx = at[keep_t]
    n_bins = idx.max() + 1
    sums = np.zeros((n_bins, profiles.shape[1]))
    cnts = np.zeros((n_bins, profiles.shape[1]))
    np.add.at(sums, idx, vals)
    np.add.at(cnts, idx, w)
    ok = cnts.min(axis=1) > 0
    return sums[ok] / cnts[ok], np.nonzero(ok)[0].astype(float)


def _hp_z_columns(m: np.ndarray, sigma: float) -> np.ndarray:
    """High-pass (Gaussian trend removal) and z-score each column of m."""
    k = int(3 * sigma) * 2 + 1
    smooth = cv2.GaussianBlur(m.astype(np.float64), (1, k), sigma, borderType=cv2.BORDER_REFLECT)
    h = m - smooth
    h = h - h.mean(axis=0, keepdims=True)
    sd = h.std(axis=0, keepdims=True)
    return h / np.where(sd > 0, sd, 1.0)


def length_scores(profiles: np.ndarray, t: np.ndarray, n: int, L_grid: np.ndarray,
                  t_min: float) -> np.ndarray:
    """Matched-filter scores[L, k]: normalized correlation between each (folded,
    high-passed) profile and the expected log|sinc(L t / N)| stripe pattern."""
    pf, tf = _fold(profiles, t, t_min)
    sigma = max(len(tf) / 6, 3)
    P = _hp_z_columns(pf, sigma)
    T = _hp_z_columns(_sinc_template(L_grid[None, :], tf[:, None], n), sigma)  # [|t|, L]
    return (T.T @ P) / len(tf)


def _parabolic(scores: np.ndarray, i: int, step: float, circular: bool = False) -> float:
    n = len(scores)
    if not circular and not 0 < i < n - 1:
        return 0.0
    a, b, c = scores[(i - 1) % n], scores[i], scores[(i + 1) % n]
    den = a - 2 * b + c
    return float(0.5 * (a - c) / den * step) if den < 0 else 0.0


def estimate_length(profile: np.ndarray, t: np.ndarray, n: int, L_range: tuple[float, float],
                    L_step: float = 0.25, t_min: float = 2.0
                    ) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Matched filter over L for one profile. Returns (L, score, L_grid, scores)."""
    grid = np.arange(L_range[0], L_range[1] + 1e-9, L_step)
    scores = length_scores(profile[:, None], t, n, grid, t_min)[:, 0]
    i = int(np.argmax(scores))
    return float(grid[i] + _parabolic(scores, i, L_step)), float(scores[i]), grid, scores


def cepstrum_length(profile: np.ndarray, t: np.ndarray, n: int, L_range: tuple[float, float]) -> float:
    """Dominant oscillation frequency of the profile, expressed as L = f * N (debug)."""
    sel = np.isfinite(profile)
    p = _highpass(profile[sel], sigma=max(sel.sum() / 12, 3))
    p = (p - p.mean()) * np.hanning(len(p))
    nfft = 16 * len(p)
    spec = np.abs(np.fft.rfft(p, nfft))
    L = np.fft.rfftfreq(nfft) * n
    ok = (L >= L_range[0]) & (L <= L_range[1])
    return float(L[ok][np.argmax(spec[ok])]) if ok.any() else float("nan")


def estimate_psf(img: np.ndarray, crop_size: int = 512, crop_mode: str = "roi",
                 welch_window: int | None = 256, whiten: bool = True,
                 L_range: tuple[float, float] = (3.0, 60.0), angle_step: float = 1.0,
                 n_candidates: int = 3, search_deg: float = 10.0,
                 refine_deg: float = 1.5, refine_step: float = 0.25, L_step: float = 0.25,
                 r_min_frac: float = 0.02, r_max_frac: float = 0.9) -> PSFEstimate:
    """Estimate a linear motion PSF from a (blurred) image at working resolution.

    crop_size: side of the analysed region; welch_window: FFT window inside it
    (None = one window over the whole crop); whiten: Laplacian pre-whitening.

    Angle: the top `n_candidates` peaks of the Radon variance curve give candidate
    directions. The plain variance also responds to the smooth sinc envelope (a
    broad peak that can sit several degrees off for long blurs) and to strong image
    structure, so each candidate is refined within +-search_deg by maximizing the
    joint (theta, L) matched-filter score; the best-scoring candidate is refined
    again at `refine_step`. A full 180-degree joint search was tried and rejected:
    short-L templates are smooth and correlate with image structure."""
    gray = to_gray(img)
    r, c, size = select_crop(gray, crop_size, mode=crop_mode)
    crop = gray[r:r + size, c:c + size]
    if whiten:
        crop = prewhiten(crop)
    n = min(welch_window or size, size)
    n -= n % 2
    S = normalized_log_spectrum(crop, window=n)
    r_min, r_max = max(r_min_frac * n / 2, 2.0), r_max_frac * n / 2
    grid = np.arange(L_range[0], L_range[1] + 1e-9, L_step)

    angles = np.arange(0.0, 180.0, angle_step)
    na = len(angles)
    prof, t = radon_profiles(S, angles, r_min, r_max)
    var = np.nanvar(np.where((np.abs(t) >= r_min)[:, None], prof, np.nan), axis=0)
    var_s = (np.roll(var, 1) + 2 * var + np.roll(var, -1)) / 4   # circular smoothing
    sc = length_scores(prof, t, n, grid, r_min)                  # [L, angle]
    best_per_angle = sc.max(axis=0)
    # candidates: the strongest local maxima of the Radon variance, each refined by
    # the joint (theta, L) matched-filter score within +-search_deg; best score wins.
    peaks = [i for i in range(na) if var_s[i] >= var_s[i - 1] and var_s[i] >= var_s[(i + 1) % na]]
    peaks = sorted(peaks, key=lambda i: -var_s[i])[:n_candidates]
    half = int(round(search_deg / angle_step))
    j, cand = -1, []
    for p0 in peaks:
        win = [(p0 + d) % na for d in range(-half, half + 1)]
        jj = win[int(np.argmax(best_per_angle[win]))]
        cand.append(float(angles[jj]))
        if j < 0 or best_per_angle[jj] > best_per_angle[j]:
            j = jj
    theta_c = float(angles[j])

    fine = (theta_c + np.arange(-refine_deg, refine_deg + 1e-9, refine_step)) % 180.0
    prof_f, _ = radon_profiles(S, fine, r_min, r_max)
    sc_f = length_scores(prof_f, t, n, grid, r_min)
    bf = sc_f.max(axis=0)
    k = int(np.argmax(bf))
    theta = float((fine[k] + _parabolic(bf, k, refine_step)) % 180.0)
    scores = sc_f[:, k]
    i = int(np.argmax(scores))
    L = float(grid[i] + _parabolic(scores, i, L_step))
    p = prof_f[:, k]
    angle_score = float(best_per_angle[j] / max(np.median(best_per_angle), 1e-6))
    return PSFEstimate(length=L, theta=theta, angle_score=angle_score,
                       length_score=float(scores[i]),
                       length_cepstrum=cepstrum_length(p, t, n, L_range), crop_box=(r, c, size),
                       details={"angles": angles, "angle_best_score": best_per_angle,
                                "angle_var": var_s, "theta_candidates": cand,
                                "theta_variance": float(angles[int(np.argmax(var_s))]),
                                "L_grid": grid, "L_scores": scores, "profile": p, "t": t,
                                "fft_size": n})


def angle_error(a: float, b: float) -> float:
    """Smallest difference between two angles modulo 180 degrees."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)
