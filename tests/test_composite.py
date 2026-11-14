import numpy as np
import pytest

from src.blur.wiener_rl import wiener_eq1
from src.common.methods import build_method, expand_tuning
from src.composite.cascade import Gates, cascade
from src.degrade.blur import motion_blur
from src.degrade.lowlight import low_light
from src.lowlight.auto_exposure import auto_gain


@pytest.fixture(scope="module")
def imgs(sharp_rgb):
    x = sharp_rgb[::2, ::2].copy()
    rng = np.random.default_rng(0)
    both = low_light(motion_blur(x, 12, 30, 0, rng), 0.12, 1.6, 0.015, 2000, rng)
    return x, both


def _fns(calls):
    def enh(img):
        calls.append("enhance")
        out, g = auto_gain(img, 0.45)
        return out, {"gain": g}

    def deb(img, psf):
        calls.append("deblur")
        assert psf is not None
        return wiener_eq1(img, psf, 0.01), {"K": 0.01}
    return enh, deb


@pytest.mark.parametrize("order,expected", [("enhance_then_deblur", ["enhance", "deblur"]),
                                            ("deblur_then_enhance", ["deblur", "enhance"])])
def test_cascade_orders(imgs, order, expected):
    _, both = imgs
    calls = []
    enh, deb = _fns(calls)
    out, info = cascade(both, order, enh, deb, psf_kwargs={"crop_size": 256, "welch_window": 128})
    assert calls == expected and info["order"] == order
    assert out.shape == both.shape and out.mean() > both.mean()
    assert "cascade_est_L" in info and info["enh_gain"] > 1


def test_gating_skips_clean_image(imgs):
    clean, _ = imgs
    calls = []
    enh, deb = _fns(calls)
    out, info = cascade(clean, "enhance_then_deblur", enh, deb,
                        Gates(enabled=True, luma_max=0.1, sigma_min=0.2, blur_min_L=4, blur_min_score=0.7),
                        psf_kwargs={"crop_size": 256, "welch_window": 128})
    assert info["ran_enhance"] == 0
    # the estimator reports some L even on a sharp image; its low score keeps deblur off
    assert info["cascade_est_score"] < 0.7 and info["ran_deblur"] == 0
    assert calls == [] and np.array_equal(out, clean)


def test_gating_runs_on_degraded(imgs):
    _, both = imgs
    calls = []
    enh, deb = _fns(calls)
    _, info = cascade(both, "enhance_then_deblur", enh, deb, Gates(enabled=True, luma_max=0.25),
                      psf_kwargs={"crop_size": 256, "welch_window": 128})
    assert info["ran_enhance"] == 1 and "enhance" in calls


def test_cascade_from_registry(imgs):
    _, both = imgs
    spec = {"label": "c", "type": "cascade", "order": "deblur_then_enhance",
            "enhance": {"label": "e", "type": "auto_gain", "target": 0.4},
            "deblur": {"label": "d", "type": "deconv", "method": "wiener", "selection": "fixed", "param": 0.01,
                       "psf_kwargs": {"crop_size": 256, "welch_window": 128}}}
    out, info = build_method(spec)(both, {})
    assert out.shape == both.shape and info["order"] == "deblur_then_enhance"
    with pytest.raises(ValueError):
        cascade(both, "sideways", lambda x: (x, {}), lambda x, p: (x, {}))


def test_expand_tuning_dotted():
    v = expand_tuning({"label": "m", "gates": {"enabled": True}},
                      {"gates.luma_max": [0.1, 0.2], "x": [1]})
    assert len(v) == 2 and v[1][0]["gates"] == {"enabled": True, "luma_max": 0.2} and v[1][1]["x"] == 1
