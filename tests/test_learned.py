"""Phase 7: learned-method wrappers and fine-tuning smoke tests (CPU)."""
import numpy as np
import pytest
import torch

from src.blur.finetune_nafnet import BlurPairDataset, PSNRLoss, SyntheticBlurSpec, save_checkpoint
from src.blur.finetune_nafnet import finetune as finetune_nafnet
from src.blur.nafnet_wrapper import NAFNetRestorer, build_nafnet, load_state, tiled
from src.common.metrics import psnr
from src.degrade.blur import motion_blur
from src.degrade.lowlight import low_light
from src.lowlight.finetune_zerodce import DarkImageDataset, ZeroDCELoss
from src.lowlight.finetune_zerodce import finetune as finetune_zerodce
from src.lowlight.zerodce_wrapper import ZeroDCERestorer, build_zerodce

TINY = {"width": 8, "enc_blk_nums": [1, 1], "middle_blk_num": 1, "dec_blk_nums": [1, 1]}


@pytest.fixture(scope="module")
def small(sharp_rgb):
    return sharp_rgb[:96, :128].copy()


def test_tiny_nafnet_shapes_and_odd_sizes(small):
    model = build_nafnet(TINY, local=False)
    r = NAFNetRestorer(weights_path=None, device="cpu", model=model)
    out = r(small[:95, :127])
    assert out.shape == (95, 127, 3) and out.dtype == np.float32
    assert np.isfinite(out).all() and 0 <= out.min() and out.max() <= 1


def test_tiling_matches_identity():
    x = np.random.default_rng(0).random((70, 90, 3)).astype(np.float32)
    assert np.allclose(tiled(lambda p: p, x, 32, 8), x, atol=1e-6)


def test_psnr_loss():
    a = torch.zeros(2, 3, 4, 4)
    b = torch.full((2, 3, 4, 4), 0.1)
    assert abs(PSNRLoss()(a, b).item() - (-20.0)) < 1e-3  # MSE 0.01 -> PSNR 20 -> loss -20


def test_nafnet_finetune_smoke(small, tmp_path):
    torch.manual_seed(0)
    pair = (motion_blur(small, 7, 0), small)
    ds = BlurPairDataset([pair], [small], crop=32, samples_per_epoch=4,
                         synthetic=SyntheticBlurSpec((3, 9), 0.0), seed=0)
    b, s = ds[0]
    assert b.shape == s.shape == (3, 32, 32)
    model = build_nafnet(TINY, local=False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model, hist = finetune_nafnet(model, ds, epochs=1, batch_size=2, lr=1e-3, device="cpu")
    assert len(hist) == 2 and all(np.isfinite(hist))
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    ck = save_checkpoint(model, tmp_path / "ft.pth", {"note": "smoke"})
    reloaded = load_state(build_nafnet(TINY, local=False), ck)
    assert all(torch.equal(a, b) for a, b in zip(reloaded.state_dict().values(),
                                                 model.state_dict().values()))


def test_zerodce_loss_runs_on_cpu():
    img = torch.rand(2, 3, 32, 32) * 0.2
    model = build_zerodce()
    _, enh, A = model(img)
    loss, parts = ZeroDCELoss(exposure=0.6)(img, enh, A)
    assert torch.isfinite(loss) and set(parts) == {"tv", "spa", "col", "exp"}


def test_zerodce_finetune_smoke(small):
    torch.manual_seed(0)
    darks = [low_light(small, 0.1, 1.8, 0.02, 500, np.random.default_rng(i)) for i in range(4)]
    ds = DarkImageDataset(darks, size=32)
    model = build_zerodce()
    w0 = model.e_conv1.weight.detach().clone()
    model, hist = finetune_zerodce(model, ds, exposure=0.5, epochs=1, batch_size=2, device="cpu")
    assert len(hist) == 2 and all(np.isfinite(hist))
    assert not torch.equal(w0, model.e_conv1.weight)
    out = ZeroDCERestorer(weights_path=None, device="cpu", model=model)(darks[0])
    assert out.shape == darks[0].shape and 0 <= out.min() and out.max() <= 1


@pytest.mark.weights(model="zerodce")
def test_zerodce_released_brightens(small):
    dark = low_light(small, 0.15, 1.6, 0.02, 1000, np.random.default_rng(0))
    out = ZeroDCERestorer(device="cpu")(dark)
    assert out.mean() > 2 * dark.mean()


@pytest.mark.weights(model="nafnet")
@pytest.mark.slow
def test_nafnet_released_improves_synthetic_blur(sharp_rgb):
    x = sharp_rgb[::2, ::2].copy()
    y = motion_blur(x, 9, 0, noise_sigma=0.005, rng=np.random.default_rng(0))
    out = NAFNetRestorer(device="cpu")(y)
    assert psnr(x, out) > psnr(x, y)


def test_nafnet_finetune_grad_accumulation_matches_full_batch():
    """2 micro-batches of 2 give the same update as one batch of 4 (no shuffling effect:
    every sample is the same tensor pair, so batch composition does not matter)."""
    from torch.utils.data import Dataset

    class Fixed(Dataset):
        def __init__(self):
            g = torch.Generator().manual_seed(0)
            self.b, self.s = torch.rand(3, 16, 16, generator=g), torch.rand(3, 16, 16, generator=g)

        def __len__(self):
            return 8

        def __getitem__(self, i):
            return self.b, self.s

    def run(accum):
        torch.manual_seed(1)
        m = build_nafnet(TINY, local=False)
        m, hist = finetune_nafnet(m, Fixed(), epochs=1, batch_size=4, lr=1e-3, device="cpu", accum_steps=accum)
        return m, hist
    m1, h1 = run(1)
    m2, h2 = run(2)
    assert len(h1) == len(h2) == 2
    assert np.allclose(h1, h2, atol=1e-5)
    for a, b in zip(m1.state_dict().values(), m2.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-5)
    with pytest.raises(ValueError):
        finetune_nafnet(build_nafnet(TINY, local=False), Fixed(), batch_size=3, accum_steps=2, device="cpu")
