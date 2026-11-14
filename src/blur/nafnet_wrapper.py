"""NAFNet inference wrapper (vendored model, GoPro width-64 weights).

Inference uses NAFNetLocal (test-time local statistics, as in the official GoPro
test config). Fine-tuning uses plain NAFNet on 256 crops (as in official
training); both share the same state dict.
Input/output: float32 HxWx3 RGB in [0, 1].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.common.config import REPO_ROOT
from src.common.device import get_device

GOPRO_WIDTH64 = {"width": 64, "enc_blk_nums": [1, 1, 1, 28], "middle_blk_num": 1,
                 "dec_blk_nums": [1, 1, 1, 1]}
DEFAULT_WEIGHTS = REPO_ROOT / "third_party" / "weights" / "nafnet" / "NAFNet-GoPro-width64.pth"


def build_nafnet(arch: dict | None = None, local: bool = True, train_size: int = 256) -> torch.nn.Module:
    from third_party.nafnet import NAFNet, NAFNetLocal

    arch = dict(arch or GOPRO_WIDTH64)
    if local:
        return NAFNetLocal(img_channel=3, train_size=(1, 3, train_size, train_size), fast_imp=False, **arch)
    return NAFNet(img_channel=3, **arch)


def load_state(model: torch.nn.Module, weights_path: str | Path) -> torch.nn.Module:
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt.get("params", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)
    return model


def nafnet_weights_available(path: str | Path = DEFAULT_WEIGHTS) -> bool:
    return Path(path).exists()


class NAFNetRestorer:
    """Callable deblurrer: restorer(img) -> img."""

    def __init__(self, weights_path: str | Path | None = DEFAULT_WEIGHTS, device: str = "auto",
                 arch: dict | None = None, local: bool = True, tile: int | None = None,
                 tile_overlap: int = 32, model: torch.nn.Module | None = None) -> None:
        self.device = get_device(device)
        if model is None:
            model = build_nafnet(arch, local=local)
            if weights_path is not None:
                if not Path(weights_path).exists():
                    raise FileNotFoundError(
                        f"NAFNet weights not found at {weights_path}. Download "
                        "NAFNet-GoPro-width64.pth (see third_party/README.md) and place it there.")
                load_state(model, weights_path)
        self.model = model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tile, self.overlap = tile, tile_overlap
        self.weights_path = str(weights_path) if weights_path else None

    @torch.no_grad()
    def _run(self, x: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].float().to(self.device)
        return self.model(t)[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = np.clip(img, 0, 1).astype(np.float32)
        h, w = x.shape[:2]
        if not self.tile or (h <= self.tile and w <= self.tile):
            return self._run(x).astype(np.float32)
        return tiled(self._run, x, self.tile, self.overlap)


def tiled(fn, x: np.ndarray, tile: int, overlap: int) -> np.ndarray:
    """Apply fn on overlapping tiles and blend with linear ramps."""
    h, w = x.shape[:2]
    out = np.zeros_like(x, dtype=np.float64)
    wsum = np.zeros((h, w, 1))
    step = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, step))
    xs = list(range(0, max(w - tile, 0) + 1, step))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    for y0 in ys:
        for x0 in xs:
            patch = x[y0:y0 + tile, x0:x0 + tile]
            res = fn(patch)
            ph, pw = patch.shape[:2]
            ry = np.minimum(np.arange(ph) + 1, ph - np.arange(ph)).clip(max=overlap) / overlap
            rx = np.minimum(np.arange(pw) + 1, pw - np.arange(pw)).clip(max=overlap) / overlap
            wgt = np.outer(ry, rx)[..., None]
            out[y0:y0 + ph, x0:x0 + pw] += res * wgt
            wsum[y0:y0 + ph, x0:x0 + pw] += wgt
    return (out / np.maximum(wsum, 1e-8)).astype(np.float32)
