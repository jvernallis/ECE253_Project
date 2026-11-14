"""CLASSIFIER-SIDE BASELINE (kept separate from the main experiments).

This is the only place a classifier is trained (Hard rule 1 exception). It
answers "is it better to repair the image or the network?": fine-tune the
ImageNet classifier on degraded images of the ADAPTATION split, then evaluate
it on the TEST split with no image restoration.

Rows are written with method="classifier_finetune" and classifier
"<arch>_ft_<artifact>" so tables can never mix them up with frozen models.

Usage:
  python experiments/classifier_finetune/finetune_classifier.py --config configs/classifier_finetune.yaml --artifact blur
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.classify.models import _to_tensor  # noqa: E402
from src.common.config import load_config, resolve_path  # noqa: E402
from src.common.device import get_device  # noqa: E402
from src.common.experiment import (load_items, plot_accuracy_vs_severity, resolve_conditions,  # noqa: E402
                                   run_rows, synthetic_conditions)
from src.common.io import load_image, resize_long_side  # noqa: E402
from src.common.logging_utils import get_logger  # noqa: E402
from src.common.metrics import summarize  # noqa: E402
from src.common.runmeta import write_run_metadata  # noqa: E402
from src.common.seeding import seed_everything  # noqa: E402

log = get_logger("classifier_finetune")

_ARCHS = {"resnet50": ("resnet50", "ResNet50_Weights", "IMAGENET1K_V2"),
          "resnet18": ("resnet18", "ResNet18_Weights", "IMAGENET1K_V1"),
          "vit_b_16": ("vit_b_16", "ViT_B_16_Weights", "IMAGENET1K_V1")}


def build_model(arch: str, pretrained: bool = True):
    fn, wname, wkey = _ARCHS[arch]
    weights = getattr(torchvision.models, wname)[wkey]
    model = getattr(torchvision.models, fn)(weights=weights if pretrained else None)
    return model, weights.transforms()


class DegradedTrainSet(Dataset):
    """Adaptation-split images, each sample degraded with a random condition
    drawn from the configured synthetic conditions (or clean with p_clean)."""

    def __init__(self, cfg: dict, items, transform, p_clean: float = 0.2, seed: int = 0):
        self.cfg, self.items, self.tf, self.p_clean, self.seed = cfg, items, transform, p_clean, seed
        self.specs = [c for c in resolve_conditions(cfg) if c["type"] != "clean"]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        rng = np.random.default_rng((self.seed, i, torch.initial_seed() % 2**31))
        img = resize_long_side(load_image(it.path), self.cfg.get("working_long_side"))
        if self.specs and rng.random() >= self.p_clean:
            spec = self.specs[rng.integers(len(self.specs))]
            conds = list(synthetic_conditions(img, it, [spec], int(rng.integers(1 << 30))))
            img = conds[rng.integers(len(conds))].image
        if rng.random() < 0.5:
            img = img[:, ::-1]
        return self.tf(_to_tensor(np.ascontiguousarray(img))), it.label


def train(model, loader, epochs: int, lr: float, freeze_backbone: bool, device, max_iters=None):
    model = model.to(device).train()
    if freeze_backbone:
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith(("fc.", "heads.")))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    hist, it = [], 0
    for ep in range(epochs):
        for x, y in loader:
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist.append(float(loss.item()))
            it += 1
            if max_iters and it >= max_iters:
                return model.eval(), hist
        log.info("epoch %d mean loss %.4f", ep, float(np.mean(hist[-len(loader):])))
    return model.eval(), hist


class FineTunedClassifier:
    """predict_proba wrapper for the fine-tuned (NOT frozen) baseline model."""

    def __init__(self, name: str, model, transform, device, batch_size: int = 32):
        self.name, self.model, self.tf, self.device, self.bs = name, model.eval(), transform, device, batch_size

    @torch.no_grad()
    def predict_proba(self, images):
        out = []
        for i in range(0, len(images), self.bs):
            b = torch.stack([self.tf(_to_tensor(im)) for im in images[i:i + self.bs]]).to(self.device)
            out.append(F.softmax(self.model(b).float(), 1).cpu())
        return torch.cat(out).numpy()


def run(cfg: dict, artifact: str, out_root: Path, eval_max_per_class: int | None = None) -> pd.DataFrame:
    ft = cfg["classifier_finetune"]
    acfg = dict(cfg)
    acfg["conditions"] = ft["artifacts"][artifact]["conditions"]
    acfg["data"] = dict(cfg["data"], artifact=artifact)
    device = get_device(cfg.get("device", "auto"))
    model, tf = build_model(ft.get("arch", "resnet50"), ft.get("pretrained", True))
    train_items = load_items(acfg, ["adapt"])        # always the full adaptation split
    loader = DataLoader(DegradedTrainSet(acfg, train_items, tf, ft.get("p_clean", 0.2), cfg["seed"]),
                        batch_size=ft.get("batch_size", 32), shuffle=True, num_workers=ft.get("num_workers", 0))
    model, hist = train(model, loader, ft.get("epochs", 3), ft.get("lr", 1e-4),
                        ft.get("freeze_backbone", False), device, ft.get("max_iters"))
    name = f"{ft.get('arch', 'resnet50')}_ft_{artifact}"
    ckpt = resolve_path(ft.get("checkpoint_dir", "results/checkpoints")) / f"classifier_{name}.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": ft.get("arch", "resnet50"),
                "artifact": artifact, "train_loss_last": hist[-1] if hist else None}, ckpt)
    clf = FineTunedClassifier(name, model, tf, device, ft.get("batch_size", 32))
    ecfg = dict(acfg, data=dict(acfg["data"], max_per_class=eval_max_per_class)) if eval_max_per_class else acfg
    test_items = load_items(ecfg, list(cfg.get("eval_splits", ["test"])))
    df = run_rows(acfg, test_items, [{"label": "classifier_finetune", "type": "none"}], {name: clf}, None, "eval")
    out = out_root / artifact / ("synthetic" if cfg["data"]["source"] == "imagenet" else "real")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)
    write_run_metadata(out / "per_image.csv", acfg, {"baseline": "classifier-side fine-tuning (NOT frozen)",
                                                    "checkpoint": str(ckpt), "n_train": len(train_items),
                                                    "eval_max_per_class": eval_max_per_class,
                                                    "n_test_scenes": len({i.scene_id for i in test_items})})
    b = cfg.get("bootstrap", {})
    summ = summarize(df, ["source", "condition_type", "severity", "severity_value", "method", "classifier"],
                     n_boot=b.get("n_boot", 2000), seed=cfg["seed"])
    summ.to_csv(out / "summary.csv", index=False)
    plot_accuracy_vs_severity(summ, out)
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/classifier_finetune.yaml")
    ap.add_argument("--artifact", default="blur", choices=["blur", "lowlight", "composite"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="evaluate on only the first N test scenes per class (training still uses the "
                         "full adaptation split); outputs go to <output_dir>_mpcN unless --out is given")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    out = args.out or (f"{cfg['output_dir']}_mpc{args.max_per_class}" if args.max_per_class else cfg["output_dir"])
    run(cfg, args.artifact, resolve_path(out), args.max_per_class)
    return 0


if __name__ == "__main__":
    sys.exit(main())
