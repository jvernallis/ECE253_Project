"""Fine-tune NAFNet (GoPro weights) on our blur data (adaptation split only).

Training data = registered real (blurred, sharp) pairs that passed the
registration threshold + synthetic Eq. 5 blur made from our sharp references.
If registration is unreliable, set `use_real_pairs: false` and train on synthetic
blur only (and say so in the report).

Loss: PSNR loss as in the official NAFNet training (10/ln10 * log(MSE)).
The checkpoint is saved as {"params": state_dict} like the released weights.

CLI:  python -m src.blur.finetune_nafnet --config configs/blur.yaml
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.device import get_device
from src.common.io import load_image, resize_long_side
from src.common.logging_utils import get_logger
from src.common.seeding import seed_everything
from src.degrade.blur import motion_blur

from .nafnet_wrapper import build_nafnet, load_state


class PSNRLoss(torch.nn.Module):
    """Official NAFNet PSNR loss: mean over batch of 10/ln(10) * log(MSE + 1e-8)."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = ((pred - target) ** 2).mean(dim=(1, 2, 3))
        return (10.0 / math.log(10.0)) * torch.log(mse + 1e-8).mean()


@dataclass
class SyntheticBlurSpec:
    L_range: tuple[float, float] = (5.0, 40.0)
    noise_sigma: float = 0.005


class BlurPairDataset(Dataset):
    """Random 'crop'-sized patches from (blurred, sharp) pairs.

    real_pairs: list of (blurred HxWx3, sharp HxWx3) arrays already registered.
    sharp_refs: list of sharp arrays; a fresh Eq. 5 blur is drawn per sample."""

    def __init__(self, real_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
                 sharp_refs: Sequence[np.ndarray], crop: int = 256, samples_per_epoch: int = 200,
                 synthetic: SyntheticBlurSpec | None = None, synthetic_fraction: float = 0.5,
                 seed: int = 0) -> None:
        if not real_pairs and not sharp_refs:
            raise ValueError("no training data")
        self.real, self.refs = list(real_pairs), list(sharp_refs)
        self.crop, self.n = crop, samples_per_epoch
        self.syn = synthetic or SyntheticBlurSpec()
        self.p_syn = 1.0 if not self.real else (0.0 if not self.refs else synthetic_fraction)
        self.seed = seed

    def __len__(self) -> int:
        return self.n

    @staticmethod
    def _random_crop(rng, size: int, *arrs):
        h, w = arrs[0].shape[:2]
        c = min(size, h, w)
        y, x = rng.integers(0, h - c + 1), rng.integers(0, w - c + 1)
        return [a[y:y + c, x:x + c] for a in arrs]

    def __getitem__(self, i: int):
        rng = np.random.default_rng((self.seed, i, torch.initial_seed() % 2**31))
        if rng.random() < self.p_syn:
            ref = self.refs[rng.integers(len(self.refs))]
            margin = int(self.syn.L_range[1]) + 2          # blur a larger patch, keep the center
            (big,) = self._random_crop(rng, self.crop + 2 * margin, ref)
            blurred = motion_blur(np.ascontiguousarray(big), rng.uniform(*self.syn.L_range),
                                  rng.uniform(0, 180), self.syn.noise_sigma, rng)
            k = min(self.crop, *big.shape[:2])
            m0, m1 = (big.shape[0] - k) // 2, (big.shape[1] - k) // 2
            b, s = blurred[m0:m0 + k, m1:m1 + k], big[m0:m0 + k, m1:m1 + k]
        else:
            b, s = self._random_crop(rng, self.crop, *self.real[rng.integers(len(self.real))])
        if rng.random() < 0.5:
            b, s = b[:, ::-1], s[:, ::-1]
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float()
        return to_t(b), to_t(s)


def finetune(model: torch.nn.Module, dataset: Dataset, epochs: int = 3, batch_size: int = 4,
             lr: float = 1e-5, weight_decay: float = 0.0, max_iters: int | None = None,
             device: str = "auto", log_every: int = 10, grad_clip: float = 1.0,
             accum_steps: int = 1) -> tuple[torch.nn.Module, list[float]]:
    """`batch_size` is the effective batch per optimizer step; with accum_steps > 1 it is
    split into accum_steps micro-batches whose gradients are averaged (same update, less
    memory: used on the 16 GB M1). `max_iters` and the history count optimizer steps."""
    if batch_size % accum_steps:
        raise ValueError("batch_size must be a multiple of accum_steps")
    dev = get_device(device)
    log = get_logger("finetune_nafnet")
    model = model.to(dev).train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.9))
    loss_fn = PSNRLoss()
    loader = DataLoader(dataset, batch_size=batch_size // accum_steps, shuffle=True, num_workers=0,
                        drop_last=accum_steps > 1)
    history: list[float] = []
    it = 0
    for ep in range(epochs):
        batches = iter(loader)
        while True:
            micro = [b for _, b in zip(range(accum_steps), batches)]
            if len(micro) < accum_steps:
                break
            opt.zero_grad()
            total = 0.0
            for blurred, sharp in micro:
                blurred, sharp = blurred.to(dev), sharp.to(dev)
                loss = loss_fn(model(blurred), sharp) / accum_steps
                loss.backward()
                total += float(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            history.append(total)
            it += 1
            if it % log_every == 0:
                log.info("epoch %d iter %d loss %.4f", ep, it, history[-1])
            if max_iters is not None and it >= max_iters:
                return model.eval(), history
    return model.eval(), history


def save_checkpoint(model: torch.nn.Module, path: str | Path, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params": model.state_dict(), "meta": meta or {}}, path)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    from src.common.config import load_config, resolve_path
    from src.common.rawdata import load_registered_pairs, scene_refs

    cfg = load_config(args.config)
    ft = cfg["nafnet_finetune"]
    seed_everything(cfg["seed"])
    real = load_registered_pairs(cfg, split="adapt") if ft.get("use_real_pairs", True) else []
    refs = [resize_long_side(load_image(p), cfg.get("working_long_side"))
            for p in scene_refs(cfg, artifact="blur", split="adapt")]
    ds = BlurPairDataset(real, refs, crop=ft.get("crop", 256),
                         samples_per_epoch=ft.get("samples_per_epoch", 400),
                         synthetic=SyntheticBlurSpec(tuple(ft.get("synthetic_L_range", (5, 40))),
                                                     ft.get("synthetic_noise_sigma", 0.005)),
                         synthetic_fraction=ft.get("synthetic_fraction", 0.5), seed=cfg["seed"])
    model = build_nafnet(local=False)
    load_state(model, resolve_path(ft.get("init_weights", "third_party/weights/nafnet/NAFNet-GoPro-width64.pth")))
    model, hist = finetune(model, ds, ft.get("epochs", 3), ft.get("batch_size", 4), ft.get("lr", 1e-5),
                           device=cfg.get("device", "auto"), max_iters=ft.get("max_iters"))
    out = save_checkpoint(model, resolve_path(ft["output"]),
                          {"n_real_pairs": len(real), "n_refs": len(refs), "final_loss": hist[-1] if hist else None})
    get_logger().info("saved %s (real pairs: %d, synthetic refs: %d)", out, len(real), len(refs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
