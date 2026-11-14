import numpy as np
import pytest

from src.analyze.noise import estimate_noise_sigma
from src.common.io import rgb_to_luma
from src.common.metrics import psnr
from src.degrade.lowlight import low_light
from src.lowlight.auto_exposure import auto_gain, gain_offset_map, median_luma, solve_gain
from src.lowlight.baselines import gamma_correct, hist_eq_luma
from src.lowlight.denoise import denoise, denoise_adaptive
from src.lowlight.pipeline import lowlight_conventional, retinex_params_from_cfg
from src.lowlight.retinex import RetinexParams, msrcr


@pytest.fixture(scope="module")
def dark(sharp_rgb):
    small = sharp_rgb[::2, ::2].copy()  # 200x300 keeps BM3D fast
    return small, low_light(small, 0.15, 1.6, 0.02, 1000, np.random.default_rng(0))


def test_baselines_brighten(dark):
    _, y = dark
    for out in (hist_eq_luma(y), gamma_correct(y, 1 / 2.2)):
        assert out.shape == y.shape and out.min() >= 0 and out.max() <= 1
        assert rgb_to_luma(out).mean() > 2 * rgb_to_luma(y).mean()
    he = rgb_to_luma(hist_eq_luma(y))
    assert abs(np.median(he) - 0.5) < 0.1  # equalized luma is roughly uniform


@pytest.mark.parametrize("target", [0.3, 0.45, 0.6])
def test_auto_exposure_reaches_target_median(dark, target):
    _, y = dark
    out, g = auto_gain(y, target)
    assert abs(median_luma(out) - target) < 0.01
    R = np.random.default_rng(0).normal(size=(64, 64, 3))  # arbitrary-range input
    mapped, info = gain_offset_map(R, target)
    assert abs(median_luma(mapped) - target) < 0.01 and mapped.min() >= 0 and mapped.max() <= 1


def test_solve_gain_out_of_reach():
    black = np.zeros((8, 8, 3))
    assert solve_gain(lambda g: np.clip(g * black, 0, 1), 0.5, hi=10) == 10


def test_msrcr_auto_hits_target_and_brightens(dark):
    _, y = dark
    out, info = msrcr(y, RetinexParams(mapping="auto", target_median=0.5))
    assert abs(median_luma(out) - 0.5) < 0.01
    fixed, _ = msrcr(y, RetinexParams(mapping="fixed"))
    assert rgb_to_luma(fixed).mean() > 2 * rgb_to_luma(y).mean()
    assert info["scales"][0] == pytest.approx(15 * 300 / 1024)


def test_msrcr_histogram_rule_widens_scales(dark):
    _, y = dark
    _, a = msrcr(y, RetinexParams())
    _, b = msrcr(y, RetinexParams(scale_rule="histogram", histogram_k=1.0))
    assert b["scales"][2] > a["scales"][2]


@pytest.mark.parametrize("method,gain_db", [("bm3d", 3.0), ("nlmeans", 0.5)])
def test_denoise_improves_psnr(sharp_rgb, method, gain_db):
    """BM3D (default) must clearly help; OpenCV NL-means is a weaker fast option."""
    x = sharp_rgb[::2, ::2]
    noisy = np.clip(x + np.random.default_rng(1).normal(0, 0.05, x.shape), 0, 1).astype(np.float32)
    out = denoise(noisy, 0.05, method)
    assert psnr(x, out) > psnr(x, noisy) + gain_db


def test_denoise_adaptive_uses_estimated_sigma(sharp_rgb):
    x = sharp_rgb[::2, ::2]
    noisy = np.clip(x + np.random.default_rng(1).normal(0, 0.04, x.shape), 0, 1).astype(np.float32)
    _, s = denoise_adaptive(noisy, method="nlmeans")
    assert abs(s - estimate_noise_sigma(noisy)) < 1e-9 and 0.03 < s < 0.06


def test_conventional_pipeline_variants(dark):
    ref, y = dark
    rp = retinex_params_from_cfg({"mapping": "auto", "target_median": 0.45, "scales": [15, 80, 250]})
    a, ia = lowlight_conventional(y, rp, denoiser="nlmeans", order="denoise_first")
    b, ib = lowlight_conventional(y, rp, denoiser="nlmeans", order="enhance_first")
    c, ic = lowlight_conventional(y, rp, denoiser="none", sigma_mode="none")
    for out in (a, b, c):
        assert out.shape == y.shape and 0 <= out.min() and out.max() <= 1
    assert ia["sigma_used"] > 0 and ib["sigma_used"] > ia["sigma_used"]  # noise amplified first
    assert ic["sigma_used"] == 0
    # denoising before enhancement leaves less noise than no denoising
    assert estimate_noise_sigma(a) < estimate_noise_sigma(c)
