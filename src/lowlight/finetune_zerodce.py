"""Fine-tune Zero-DCE with its own non-reference losses on our unpaired dark
images (adaptation split only).

Loss (official lowlight_train.py): 200*TV(A) + spa + 5*color + 10*exp(E, 16x16).
The exposure target E (default 0.6) is a hyperparameter we tune on validation
for classification accuracy (one fine-tuned checkpoint per E value).
Optimizer as in the official code: Adam lr 1e-4, weight decay 1e-4, grad-norm 0.1.
Inputs are resized to 256x256 like the official loader.

CLI:  python -m src.lowlight.finetune_zerodce --config configs/lowlight.yaml [--exposure 0.5]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.device import get_device
from src.common.io import load_image
from src.common.logging_utils import get_logger
from src.common.seeding import seed_everything

from .zerodce_wrapper import build_zerodce, load_zerodce


class DarkImageDataset(Dataset):
    """Unpaired dark images (arrays or paths), resized to size x size."""

    def __init__(self, images: Sequence[np.ndarray | str | Path], size: int = 256) -> None:
        if not images:
            raise ValueError("no dark images")
        self.images, self.size = list(images), size

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> torch.Tensor:
        im = self.images[i]
        x = load_image(im) if isinstance(im, (str, Path)) else im
        x = cv2.resize(np.asarray(x, np.float32), (self.size, self.size), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()


class ZeroDCELoss(torch.nn.Module):
    def __init__(self, exposure: float = 0.6, w_tv: float = 200.0, w_spa: float = 1.0,
                 w_col: float = 5.0, w_exp: float = 10.0, patch: int = 16) -> None:
        super().__init__()
        from third_party.zerodce import Myloss

        self.L_color, self.L_spa = Myloss.L_color(), Myloss.L_spa()
        self.L_exp, self.L_TV = Myloss.L_exp(patch, exposure), Myloss.L_TV()
        self.w = (w_tv, w_spa, w_col, w_exp)

    def forward(self, img, enhanced, A) -> tuple[torch.Tensor, dict]:
        w_tv, w_spa, w_col, w_exp = self.w
        parts = {"tv": w_tv * self.L_TV(A),
                 "spa": w_spa * torch.mean(self.L_spa(enhanced, img)),
                 "col": w_col * torch.mean(self.L_color(enhanced)),
                 "exp": w_exp * torch.mean(self.L_exp(enhanced))}
        return sum(parts.values()), {k: float(v.item()) for k, v in parts.items()}


def finetune(model: torch.nn.Module, dataset: Dataset, exposure: float = 0.6, epochs: int = 10,
             batch_size: int = 8, lr: float = 1e-4, weight_decay: float = 1e-4,
             grad_clip: float = 0.1, max_iters: int | None = None, device: str = "auto",
             log_every: int = 10) -> tuple[torch.nn.Module, list[float]]:
    dev = get_device(device)
    log = get_logger("finetune_zerodce")
    model = model.to(dev).train()
    for p in model.parameters():
        p.requires_grad_(True)
    loss_fn = ZeroDCELoss(exposure).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    history: list[float] = []
    it = 0
    for ep in range(epochs):
        for img in loader:
            img = img.to(dev)
            _, enhanced, A = model(img)
            loss, parts = loss_fn(img, enhanced, A)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            history.append(float(loss.item()))
            it += 1
            if it % log_every == 0:
                log.info("epoch %d iter %d loss %.4f %s", ep, it, history[-1], parts)
            if max_iters is not None and it >= max_iters:
                return model.eval(), history
    return model.eval(), history


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--exposure", type=float, default=None, help="override E")
    args = ap.parse_args(argv)
    from src.common.config import load_config, resolve_path
    from src.common.rawdata import scene_degraded_images

    cfg = load_config(args.config)
    ft = cfg["zerodce_finetune"]
    seed_everything(cfg["seed"])
    E = args.exposure if args.exposure is not None else ft.get("exposure", 0.6)
    paths = scene_degraded_images(cfg, artifact="lowlight", split="adapt")
    ds = DarkImageDataset(paths, ft.get("size", 256))
    init = ft.get("init_weights", "third_party/weights/zerodce/Epoch99.pth")
    model = load_zerodce(resolve_path(init)) if init else build_zerodce()
    model, hist = finetune(model, ds, E, ft.get("epochs", 10), ft.get("batch_size", 8),
                           ft.get("lr", 1e-4), ft.get("weight_decay", 1e-4), ft.get("grad_clip", 0.1),
                           ft.get("max_iters"), cfg.get("device", "auto"))
    out = resolve_path(ft["output"].format(E=E))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    get_logger().info("saved %s (E=%.2f, %d dark images, final loss %.4f)", out, E, len(ds),
                      hist[-1] if hist else float("nan"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
