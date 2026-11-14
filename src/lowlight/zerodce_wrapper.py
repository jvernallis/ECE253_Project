"""Zero-DCE inference wrapper (vendored model, released Epoch99 weights).

Input/output: float32 HxWx3 RGB in [0, 1] (the official test script feeds
image/255 with no further normalization). The network is fully convolutional
and runs at the working resolution.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.common.config import REPO_ROOT
from src.common.device import get_device

DEFAULT_WEIGHTS = REPO_ROOT / "third_party" / "weights" / "zerodce" / "Epoch99.pth"


def build_zerodce() -> torch.nn.Module:
    from third_party.zerodce import enhance_net_nopool

    return enhance_net_nopool()


def load_zerodce(weights_path: str | Path = DEFAULT_WEIGHTS) -> torch.nn.Module:
    model = build_zerodce()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("params", state) if "params" in state else state)
    return model


def zerodce_weights_available(path: str | Path = DEFAULT_WEIGHTS) -> bool:
    return Path(path).exists()


class ZeroDCERestorer:
    """Callable enhancer: restorer(img) -> img."""

    def __init__(self, weights_path: str | Path | None = DEFAULT_WEIGHTS, device: str = "auto",
                 model: torch.nn.Module | None = None) -> None:
        self.device = get_device(device)
        if model is None:
            if weights_path is None or not Path(weights_path).exists():
                raise FileNotFoundError(f"Zero-DCE weights not found at {weights_path}")
            model = load_zerodce(weights_path)
        self.model = model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.weights_path = str(weights_path) if weights_path else None

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = np.clip(img, 0, 1).astype(np.float32)
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(self.device)
        _, enhanced, _ = self.model(t)
        return enhanced[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0).astype(np.float32)
