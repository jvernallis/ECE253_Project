"""Frozen classifier wrappers and batch inference.

Input images are float32 HxWx3 RGB in [0, 1] (after any restoration). Each model
applies its own torchvision `weights.transforms()` (resize, center crop 224,
ImageNet normalization). Parameters have requires_grad=False and the model is in
eval mode; `FrozenClassifier` exposes no training API.

`DummyClassifier` is a deterministic, weight-free stand-in used ONLY by tests so
experiment scripts can run end to end without downloads. Its outputs are not
results and must never be reported.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights

from src.common.device import get_device

_WEIGHTS = {
    "resnet50": (torchvision.models.resnet50, ResNet50_Weights),
    "vit_b_16": (torchvision.models.vit_b_16, ViT_B_16_Weights),
}
_DEFAULT_WEIGHTS = {"resnet50": "IMAGENET1K_V2", "vit_b_16": "IMAGENET1K_V1"}


class Classifier(Protocol):
    name: str

    def predict_proba(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Return softmax probabilities, shape (N, 1000)."""
        ...


def _weights_enum(name: str, weights: str | None):
    _, enum = _WEIGHTS[name]
    return enum[weights or _DEFAULT_WEIGHTS[name]]


def weights_path(name: str, weights: str | None = None) -> Path:
    """Where torch hub caches the weights file of a torchvision classifier."""
    w = _weights_enum(name, weights)
    return Path(torch.hub.get_dir()) / "checkpoints" / Path(w.url).name


def weights_available(name: str, weights: str | None = None) -> bool:
    """True if the classifier's weights are already downloaded (always True for `dummy`)."""
    if name == "dummy":
        return True
    return weights_path(name, weights).exists()


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """HxWx3 image (uint8 or float in [0, 1]) -> 3xHxW float tensor clamped to [0, 1]."""
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().clamp(0, 1)


class FrozenClassifier:
    """A frozen torchvision ImageNet classifier."""

    def __init__(self, name: str = "resnet50", weights: str | None = None,
                 device: str = "auto", batch_size: int = 32) -> None:
        if name not in _WEIGHTS:
            raise ValueError(f"unknown classifier {name}; choose from {list(_WEIGHTS)}")
        ctor, _ = _WEIGHTS[name]
        self.weights = _weights_enum(name, weights)
        self.name = name
        self.device = get_device(device)
        self.batch_size = batch_size
        model = ctor(weights=self.weights)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._model = model.to(self.device)
        self._transform = self.weights.transforms()
        self.categories: list[str] = list(self.weights.meta["categories"])

    @torch.no_grad()
    def logits(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Raw class scores, shape (N, 1000), computed in batches."""
        out = []
        for i in range(0, len(images), self.batch_size):
            batch = torch.stack([self._transform(to_tensor(im))
                                 for im in images[i:i + self.batch_size]])
            out.append(self._model(batch.to(self.device)).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 1000), np.float32)

    def predict_proba(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Softmax probabilities, shape (N, 1000)."""
        lg = torch.from_numpy(self.logits(images))
        return F.softmax(lg, dim=1).numpy()

    def state_fingerprint(self) -> float:
        """Sum of all parameters; used by tests to check weights never change."""
        return float(sum(p.double().sum().item() for p in self._model.parameters()))


class DummyClassifier:
    """TEST-ONLY deterministic classifier (no weights). Never use for results.

    Logits are a fixed random projection of simple image statistics, so outputs
    depend on image content (sharpness, brightness) in a repeatable way."""

    def __init__(self, seed: int = 0, n_classes: int = 1000) -> None:
        self.name = "dummy"
        rng = np.random.default_rng(seed)
        self._W = rng.normal(size=(n_classes, 8)).astype(np.float32) * 3.0

    def _features(self, img: np.ndarray) -> np.ndarray:
        img = img.astype(np.float32)
        g = img.mean(axis=2)
        gx, gy = np.diff(g, axis=1), np.diff(g, axis=0)
        return np.array([g.mean(), g.std(), np.abs(gx).mean() * 10, np.abs(gy).mean() * 10,
                         img[..., 0].mean(), img[..., 1].mean(), img[..., 2].mean(), 1.0],
                        dtype=np.float32)

    def predict_proba(self, images: Sequence[np.ndarray]) -> np.ndarray:
        if len(images) == 0:
            return np.zeros((0, self._W.shape[0]), np.float32)
        lg = np.stack([self._W @ self._features(im) for im in images])
        lg -= lg.max(axis=1, keepdims=True)
        p = np.exp(lg)
        return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def build_classifiers(cfg: dict) -> dict[str, Classifier]:
    """Build classifiers from cfg['classifiers'] = {name: {weights: ...}}."""
    out: dict[str, Classifier] = {}
    for name, opts in (cfg.get("classifiers") or {}).items():
        opts = opts or {}
        if name == "dummy":
            out[name] = DummyClassifier(seed=opts.get("seed", 0))
        else:
            out[name] = FrozenClassifier(name, opts.get("weights"), cfg.get("device", "auto"),
                                         cfg.get("batch_size", 32))
    return out
