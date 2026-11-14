"""Phase 6: entropy/PSNR selection, auto exposure Retinex, sigma-adaptive denoising."""
import numpy as np
import pytest

from src.blur.entropy_select import IDENTITY, clip_fraction, select_by_entropy, select_by_psnr
from src.blur.pipeline import blur_conventional
from src.common.metrics import psnr
from src.degrade.blur import linear_motion_psf, motion_blur


class SimilarityClassifier:
    """Test stand-in: confidence grows with similarity to a hidden reference, so
    the minimum-entropy candidate should be the most reference-like one."""

    def __init__(self, ref: np.ndarray, scale: float = 400.0):
        self.ref, self.scale, self.name = ref, scale, "similarity"

    def predict_proba(self, images):
        out = []
        for im in images:
            mse = float(((im - self.ref) ** 2).mean())
            logits = np.zeros(10)
            logits[0] = self.scale * (0.02 - mse)
            p = np.exp(logits - logits.max())
            out.append(p / p.sum())
        return np.array(out)


@pytest.fixture(scope="module")
def case(sharp_rgb):
    x = sharp_rgb[::2, ::2].copy()
    psf = linear_motion_psf(9, 20)
    y = motion_blur(x, 9, 20, noise_sigma=0.005, rng=np.random.default_rng(0))
    return x, y, psf


GRID_K = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def test_entropy_selection_tracks_psnr_choice(case):
    x, y, psf = case
    ent = select_by_entropy(y, psf, "wiener", GRID_K, SimilarityClassifier(x))
    ps = select_by_psnr(y, psf, "wiener", GRID_K, x)
    assert ent.best_param == ps.best_param  # both prefer the most reference-like output
    assert not ent.at_edge
    assert len(ent.scores) == len(GRID_K)
    assert psnr(x, ent.restored) > psnr(x, y)


def test_rl_selection_and_edge_flag(case):
    x, y, psf = case
    res = select_by_psnr(y, psf, "rl", [1, 2], x)    # too few iterations: best at the edge
    assert res.best_param == 2 and res.at_edge
    res2 = select_by_entropy(y, psf, "rl", [2, 5, 10, 20, 60], SimilarityClassifier(x))
    assert res2.best_param in (5, 10, 20)


def test_clipping_guard_excludes_blown_up_candidates(case):
    x, y, psf = case

    class LovesNoise:
        name = "noise-lover"

        def predict_proba(self, images):  # more high-frequency energy -> lower entropy
            hf = np.array([np.abs(np.diff(im, axis=1)).mean() for im in images])
            logits = np.zeros((len(images), 5))
            logits[:, 0] = hf * 500
            p = np.exp(logits - logits.max(1, keepdims=True))
            return p / p.sum(1, keepdims=True)

    unguarded = select_by_entropy(y, psf, "wiener", GRID_K, LovesNoise(), max_clip_frac=None)
    guarded = select_by_entropy(y, psf, "wiener", GRID_K, LovesNoise(), max_clip_frac=0.02)
    assert unguarded.best_param == 1e-4 and unguarded.at_edge   # degenerate choice is visible
    assert 1e-4 in guarded.excluded and guarded.best_param != 1e-4


def test_identity_candidate(case):
    x, y, psf = case
    res = select_by_entropy(y, psf, "wiener", GRID_K, SimilarityClassifier(y), include_identity=True)
    assert res.best_param == IDENTITY and not res.at_edge


def test_clip_fraction():
    a = np.zeros((10, 10, 3))
    a[:5] = 0.5
    assert clip_fraction(a) == 0.5


def test_blur_pipeline_modes(case):
    x, y, psf = case
    out, info = blur_conventional(y, "wiener", "fixed", param=1e-2, psf=psf)
    assert info["psf_source"] == "given" and psnr(x, out) > psnr(x, y)
    out2, info2 = blur_conventional(y, "wiener", "entropy", grid=GRID_K,
                                    classifier=SimilarityClassifier(x), psf_kwargs={"crop_size": 256})
    assert "est_L" in info2 and info2["sel_criterion"] == "entropy"
    out3, info3 = blur_conventional(y, "rl", "psnr", grid=[5, 10], ref=x, psf=psf)
    assert info3["sel_param"] in (5, 10)
    with pytest.raises(ValueError):
        blur_conventional(y, "wiener", "entropy", grid=GRID_K, psf=psf)
