import numpy as np
import pytest
from skimage.restoration import richardson_lucy as sk_rl
from skimage.restoration import wiener as sk_wiener

from src.blur.psf_estimate import estimate_psf_array
from src.blur.unsharp import unsharp_mask
from src.blur.wiener_rl import (edgetaper, richardson_lucy, richardson_lucy_path, wiener_eq1,
                                wiener_path)
from src.common.metrics import psnr
from src.degrade.blur import apply_psf, linear_motion_psf, motion_blur


@pytest.fixture(scope="module")
def blurred(sharp_rgb):
    psf = linear_motion_psf(15, 30)
    y = motion_blur(sharp_rgb, 15, 30, noise_sigma=0.003, rng=np.random.default_rng(0))
    return y, psf


def test_unsharp_increases_sharpness(sharp_rgb):
    y = motion_blur(sharp_rgb, 7, 0)
    out = unsharp_mask(y, radius=2, amount=1.5)
    assert np.abs(np.diff(out, axis=1)).mean() > 1.3 * np.abs(np.diff(y, axis=1)).mean()
    assert out.min() >= 0 and out.max() <= 1
    assert abs(out.mean() - y.mean()) < 0.01  # mean brightness preserved
    assert np.allclose(unsharp_mask(y, amount=0.0), y, atol=1e-6)


def test_wiener_matches_skimage_on_circular_data(sharp_rgb):
    """Without padding/taper, our Eq. 1 equals skimage's wiener with an identity
    regularizer (reg = delta), which is exactly the constant-K Wiener filter."""
    x = sharp_rgb[..., 1].astype(np.float64)
    psf = linear_motion_psf(9, 20).astype(np.float64)
    from src.blur.wiener_rl import psf2otf
    y = np.fft.irfft2(np.fft.rfft2(x) * psf2otf(psf, x.shape), s=x.shape)  # circular blur
    ours = wiener_eq1(y, psf, K=0.01, pad=0, taper=False, clip=False)
    ref = sk_wiener(y, psf, balance=0.01, reg=np.array([[1.0]]), clip=False)
    assert np.abs(ours - ref).max() < 1e-4


@pytest.mark.parametrize("K", [3e-3, 1e-2])
def test_wiener_improves_psnr(sharp_rgb, blurred, K):
    y, psf = blurred
    assert psnr(sharp_rgb, wiener_eq1(y, psf, K)) > psnr(sharp_rgb, y) + 2


def test_wiener_path_matches_single(blurred):
    y, psf = blurred
    path = wiener_path(y, psf, [1e-3, 1e-2])
    assert np.allclose(path[1e-2], wiener_eq1(y, psf, 1e-2), atol=1e-5)


def test_rl_improves_psnr_and_matches_skimage(sharp_rgb, blurred):
    y, psf = blurred
    out = richardson_lucy(y, psf, 20)
    assert psnr(sharp_rgb, out) > psnr(sharp_rgb, y) + 2
    # one step of Eq. 2 from f0 = g, written out explicitly
    from scipy.signal import convolve, correlate
    g = np.clip(y[:80, :80, 0].astype(np.float64), 1e-6, None)
    h = psf.astype(np.float64)
    f1 = g * correlate(g / np.maximum(convolve(g, h, mode="same"), 1e-6), h, mode="same")
    ours = richardson_lucy_path(g, psf, [1], pad=0, taper=False)[1]
    assert np.abs(ours - np.clip(f1, 0, 1)).max() < 1e-5
    # skimage starts from a constant 0.5 image instead of g, so it is only
    # expected to agree loosely after many iterations
    ref = sk_rl(g, h, num_iter=30, clip=True)
    ours30 = richardson_lucy_path(g, psf, [30], pad=0, taper=False)[30]
    inner = (slice(15, -15), slice(15, -15))
    assert np.abs(ours30[inner] - ref[inner]).mean() < 0.01


def test_rl_path_snapshots(blurred):
    y, psf = blurred
    path = richardson_lucy_path(y[:100, :100], psf, [2, 5])
    assert set(path) == {2, 5}
    assert np.allclose(path[5], richardson_lucy(y[:100, :100], psf, 5), atol=1e-6)


def test_edgetaper_keeps_center(sharp_rgb):
    psf = linear_motion_psf(11, 0)
    t = edgetaper(sharp_rgb.astype(np.float64), psf)
    c = (slice(100, -100), slice(100, -100))
    assert np.allclose(t[c], sharp_rgb[c], atol=1e-6)
    assert not np.allclose(t[:3], sharp_rgb[:3])


def test_estimated_psf_deconvolution_improves_psnr(sharp_rgb):
    y = motion_blur(sharp_rgb, 20, 60, noise_sigma=0.003, rng=np.random.default_rng(2))
    psf, est = estimate_psf_array(y)
    assert abs(est.length - 20) < 2.5
    assert psnr(sharp_rgb, wiener_eq1(y, psf, 3e-3)) > psnr(sharp_rgb, y) + 1.5


def test_apply_psf_consistent_with_fft(sharp_rgb):
    psf = linear_motion_psf(9, 45)
    a = apply_psf(sharp_rgb, psf)
    from scipy.signal import fftconvolve
    b = fftconvolve(sharp_rgb, psf[..., None], mode="same", axes=(0, 1))
    c = (slice(10, -10), slice(10, -10))
    assert np.abs(a[c] - b[c]).max() < 1e-4
