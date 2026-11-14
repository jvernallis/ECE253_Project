import numpy as np
import pytest

from src.degrade.blur import apply_psf, linear_motion_psf, motion_blur
from src.degrade.imagenet_c import imagecorruptions_version, imagenet_c_motion_blur
from src.degrade.lowlight import low_light, low_light_mean


@pytest.mark.parametrize("L,theta", [(1, 0), (7, 0), (10.5, 33), (25, 90), (40, 135)])
def test_psf_normalized_and_extent(L, theta):
    psf = linear_motion_psf(L, theta)
    assert psf.shape[0] % 2 == 1 and psf.shape[0] == psf.shape[1]
    assert abs(psf.sum() - 1) < 1e-5 and psf.min() >= 0
    # centroid at the center (symmetric line)
    c = psf.shape[0] // 2
    rr, cc = np.mgrid[:psf.shape[0], :psf.shape[1]]
    assert abs((psf * rr).sum() - c) < 1e-3 and abs((psf * cc).sum() - c) < 1e-3
    if L > 1:
        # second moment along the motion direction matches a box of length L: L^2/12
        th = np.deg2rad(theta)
        t = (cc - c) * np.cos(th) - (rr - c) * np.sin(th)
        var = (psf * t ** 2).sum()
        assert abs(var - L ** 2 / 12) / (L ** 2 / 12) < 0.15


def test_psf_angle_convention():
    # theta = 90 is vertical motion, theta = 0 horizontal
    h = linear_motion_psf(9, 0)
    v = linear_motion_psf(9, 90)
    c = h.shape[0] // 2
    assert h[c].sum() > 0.95 and v[:, c].sum() > 0.95
    # theta = 45: mass along the anti-diagonal in array coords (up-right)
    d = linear_motion_psf(9, 45)
    assert d[c - 2, c + 2] > d[c - 2, c - 2]


def test_apply_psf_delta_is_identity(sharp_rgb):
    assert np.allclose(apply_psf(sharp_rgb, linear_motion_psf(0.5, 0)), sharp_rgb, atol=1e-6)


def test_motion_blur_reduces_gradients(sharp_rgb):
    y = motion_blur(sharp_rgb, 15, 0, noise_sigma=0.0)
    gx_s = np.abs(np.diff(sharp_rgb, axis=1)).mean()
    gx_b = np.abs(np.diff(y, axis=1)).mean()
    gy_b = np.abs(np.diff(y, axis=0)).mean()
    assert gx_b < 0.5 * gx_s and gy_b > gx_b  # horizontal blur kills horizontal gradients
    assert abs(y.mean() - sharp_rgb.mean()) < 0.01  # brightness preserved


def test_low_light_statistics():
    rng = np.random.default_rng(0)
    x = np.full((200, 200, 3), 0.5, np.float32)
    kappa, gamma, sigma, Q = 0.2, 1.5, 0.01, 1000.0
    y = low_light(x, kappa, gamma, sigma, Q, rng)
    mean = low_light_mean(x, kappa, gamma).mean()
    assert abs(y.mean() - mean) < 0.002
    expected_var = mean / Q + sigma ** 2      # Poisson var lam/Q^2 = mean/Q, plus read noise
    assert abs(y.var() - expected_var) / expected_var < 0.1
    assert y.min() >= 0 and y.max() <= 1


def test_low_light_reproducible_and_validated(sharp_rgb):
    a = low_light(sharp_rgb, 0.1, 2.0, 0.02, 500, np.random.default_rng(1))
    b = low_light(sharp_rgb, 0.1, 2.0, 0.02, 500, np.random.default_rng(1))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        low_light(sharp_rgb, 1.5, 1, 0, 100)
    with pytest.raises(ValueError):
        low_light(sharp_rgb, 0.5, 1, 0, 0)


def test_imagenet_c_motion_blur(cat_rgb):
    assert imagecorruptions_version()
    a = imagenet_c_motion_blur(cat_rgb, 3, seed=5)
    b = imagenet_c_motion_blur(cat_rgb, 3, seed=5)
    assert a.shape == cat_rgb.shape and a.dtype == np.float32 and np.array_equal(a, b)
    d1 = np.abs(imagenet_c_motion_blur(cat_rgb, 1, 5) - cat_rgb).mean()
    d5 = np.abs(imagenet_c_motion_blur(cat_rgb, 5, 5) - cat_rgb).mean()
    assert d5 > d1 > 0
