import numpy as np
import pytest
from skimage import data

from src.analyze import analyze_image, angle_error, estimate_noise_sigma, estimate_psf, luma_stats
from src.common.io import to_float
from src.degrade.blur import motion_blur
from src.degrade.lowlight import low_light


def _rgb(name):
    x = to_float(getattr(data, name)())
    return np.stack([x] * 3, -1) if x.ndim == 2 else x


def _tol_ok(L_true, th_true, L_est, th_est):
    """|dL| <= max(2 px, 10%); angle within 5 deg OR endpoint displacement <= 1 px
    (for short blurs a few degrees moves the PSF endpoints by a fraction of a pixel)."""
    da = angle_error(th_est, th_true)
    ok_L = abs(L_est - L_true) <= max(2.0, 0.1 * L_true)
    ok_a = da <= 5.0 or (L_true / 2) * np.sin(np.deg2rad(da)) <= 1.0
    return ok_L and ok_a


@pytest.mark.slow
@pytest.mark.parametrize("name", ["coffee", "astronaut", "camera"])
def test_psf_estimator_recovers_known_blur(name):
    x = _rgb(name)
    rng = np.random.default_rng(0)
    fails = []
    for L in [7, 15, 30, 45]:
        for th in [10, 75, 140]:
            y = motion_blur(x, L, th, noise_sigma=0.005, rng=rng)
            e = estimate_psf(y)
            if not _tol_ok(L, th, e.length, e.theta):
                fails.append((L, th, round(e.length, 1), round(e.theta, 1)))
    assert not fails, f"{name}: {fails}"


def test_psf_crop_modes(sharp_rgb):
    y = motion_blur(sharp_rgb, 20, 60, noise_sigma=0.005, rng=np.random.default_rng(1))
    for mode in ("roi", "center", "full"):
        e = estimate_psf(y, crop_mode=mode, crop_size=256, welch_window=128)
        assert e.crop_box[2] <= min(y.shape[:2])
    e = estimate_psf(y, crop_mode="roi", crop_size=384)
    assert _tol_ok(20, 60, e.length, e.theta)


def test_angle_error():
    assert angle_error(179, 1) == 2 and angle_error(10, 190) == 0 and angle_error(0, 90) == 90


def test_luma_stats():
    s = luma_stats(np.full((10, 10, 3), 0.25, np.float32))
    assert abs(s["luma_mean"] - 0.25) < 1e-6 and abs(s["luma_median"] - 0.25) < 1e-6
    assert s["dark_fraction"] == 0


@pytest.mark.parametrize("sigma", [0.01, 0.03, 0.06])
def test_noise_sigma_close_to_truth_on_flat_image(sigma):
    rng = np.random.default_rng(0)
    flat = 0.5 + rng.normal(0, sigma, (256, 256, 3))
    assert abs(estimate_noise_sigma(flat) - sigma) / sigma < 0.1


def test_noise_sigma_on_photo(sharp_rgb):
    """On a textured photo the MAD estimate includes a small texture floor
    (about +0.005 on 'coffee'), so we check an absolute bound and monotonicity."""
    rng = np.random.default_rng(0)
    sigma0 = estimate_noise_sigma(sharp_rgb)
    ests = []
    for sigma in (0.01, 0.03, 0.06):
        noisy = sharp_rgb + rng.normal(0, sigma, sharp_rgb.shape)
        est = estimate_noise_sigma(noisy)
        assert abs(est - np.hypot(sigma, sigma0)) < 0.01
        ests.append(est)
    assert ests == sorted(ests)


def test_scores_track_degradation_strength(sharp_rgb):
    rng = np.random.default_rng(0)
    mild = low_light(sharp_rgb, 0.5, 1.2, 0.01, 2000, rng)
    severe = low_light(sharp_rgb, 0.05, 2.0, 0.03, 2000, rng)
    a, b = analyze_image(mild, estimate_blur=False), analyze_image(severe, estimate_blur=False)
    assert b["luma_mean"] < a["luma_mean"]
    assert b["noise_sigma"] / max(b["luma_mean"], 1e-6) > a["noise_sigma"] / a["luma_mean"]
    full = analyze_image(motion_blur(sharp_rgb, 25, 0, 0.005, rng))
    assert abs(full["blur_length"] - 25) < 3
