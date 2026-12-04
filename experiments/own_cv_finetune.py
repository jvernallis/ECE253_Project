"""5-fold cross-validated fine-tuning of the learned methods on our own photos.

Stage 3 as redesigned on 2026-12-02 (docs/decisions.md). Our 100 photos are clean,
so the training data is synthetic, made only from photos OUTSIDE the held-out fold:
  nafnet  : (Eq. 5 blurred, sharp) patch pairs, same recipe as src/blur/finetune_nafnet.py
            with synthetic data only (there are no real blurred captures)
  zerodce : unpaired dark images = Eq. 6 versions of the training photos at every
            configured level (own noise stream, "ft_eq6"), Zero-DCE's non-reference
            losses, exposure target E from zerodce_finetune.exposure (not tuned: no
            validation photos are left over)
For fold k the checkpoint never sees a photo of fold k, and in evaluation each photo is
restored by its own fold's checkpoint (`weights_by_fold`), so every photo is a test photo.

  python experiments/own_cv_finetune.py --config configs/blur_own.yaml --model nafnet
  python experiments/own_cv_finetune.py --config configs/lowlight_own.yaml --model zerodce

Checkpoints: own_cv.<model>_output (with {fold}); a training log per fold goes to
own_cv.log_dir (small CSV/JSON, committed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd
import torch

from src.common.classes import load_classes
from src.common.config import load_config, resolve_path
from src.common.io import load_image, resize_long_side
from src.common.logging_utils import get_logger
from src.common.own_photos import OwnPhoto, list_own
from src.common.runmeta import write_run_metadata
from src.common.seeding import rng_for, seed_everything
from src.degrade.lowlight import low_light

log = get_logger("own_cv_finetune")


def training_photos(photos: list[OwnPhoto], fold: int) -> list[OwnPhoto]:
    train = [p for p in photos if p.fold != fold]
    if not train or len(train) == len(photos):
        raise ValueError(f"fold {fold}: bad fold split ({len(train)} of {len(photos)} photos)")
    return train


def _load(p: OwnPhoto, cfg: dict) -> np.ndarray:
    return resize_long_side(load_image(p.path), cfg.get("working_long_side"), cfg.get("allow_upscale", False))


def nafnet_min_side(ft: dict) -> int:
    """Smallest image side that fits one training patch plus the blur margin."""
    return int(ft.get("crop", 256)) + 2 * (int(tuple(ft.get("synthetic_L_range", (5, 40)))[1]) + 2)


def nafnet_refs(cfg: dict, train: list[OwnPhoto], ft: dict, skipped: list[str] | None = None) -> list[np.ndarray]:
    """Training photos at the working resolution. Photos too narrow for a full patch
    (two very narrow photos at a 500 px long side) are left out of NAFNet training only;
    they are still evaluated. Their ids are appended to `skipped`."""
    refs = []
    for p in train:
        im = _load(p, cfg)
        if min(im.shape[:2]) < nafnet_min_side(ft):
            if skipped is not None:
                skipped.append(p.image_id)
            continue
        refs.append(im)
    return refs


def train_nafnet_fold(cfg: dict, train: list[OwnPhoto], model: torch.nn.Module | None = None,
                      max_iters: int | None = None, device: str | None = None,
                      skipped: list[str] | None = None) -> tuple[torch.nn.Module, list[float]]:
    from src.blur.finetune_nafnet import BlurPairDataset, SyntheticBlurSpec, finetune
    from src.blur.nafnet_wrapper import build_nafnet, load_state

    ft = {**cfg["nafnet_finetune"], **cfg.get("own_cv", {}).get("nafnet", {})}
    refs = nafnet_refs(cfg, train, ft, skipped)
    ds = BlurPairDataset([], refs, crop=ft.get("crop", 256), samples_per_epoch=ft.get("samples_per_epoch", 400),
                         synthetic=SyntheticBlurSpec(tuple(ft.get("synthetic_L_range", (5, 40))),
                                                     ft.get("synthetic_noise_sigma", 0.005)),
                         synthetic_fraction=1.0, seed=cfg["seed"])
    if model is None:
        model = build_nafnet(local=False)
        load_state(model, resolve_path(ft["init_weights"]))
    return finetune(model, ds, ft.get("epochs", 3), ft.get("batch_size", 4), ft.get("lr", 1e-5),
                    device=device or cfg.get("device", "auto"),
                    max_iters=max_iters if max_iters is not None else ft.get("max_iters"),
                    accum_steps=ft.get("accum_steps", 1))


def dark_versions(cfg: dict, train: list[OwnPhoto], size: int) -> list[np.ndarray]:
    """Eq. 6 versions of each training photo at every configured level, degraded at the
    working resolution, then resized to the Zero-DCE training size."""
    eq6 = cfg["degradations"]["eq6"]
    out = []
    for p in train:
        img = _load(p, cfg)
        for i, lvl in enumerate(eq6["levels"], start=1):
            rng = rng_for(p.image_id, "ft_eq6", i, base_seed=cfg["seed"])
            d = low_light(img, lvl["kappa"], lvl["gamma"], lvl["sigma"], eq6["Q"], rng)
            out.append(cv2.resize(d.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA))
    return out


def train_zerodce_fold(cfg: dict, train: list[OwnPhoto], model: torch.nn.Module | None = None,
                       max_iters: int | None = None, device: str | None = None,
                       skipped: list[str] | None = None) -> tuple[torch.nn.Module, list[float]]:
    from src.lowlight.finetune_zerodce import DarkImageDataset, finetune
    from src.lowlight.zerodce_wrapper import load_zerodce

    ft = {**cfg["zerodce_finetune"], **cfg.get("own_cv", {}).get("zerodce", {})}
    ds = DarkImageDataset(dark_versions(cfg, train, ft.get("size", 256)), ft.get("size", 256))
    if model is None:
        model = load_zerodce(resolve_path(ft["init_weights"]))
    return finetune(model, ds, ft.get("exposure", 0.6), ft.get("epochs", 10), ft.get("batch_size", 8),
                    ft.get("lr", 1e-4), ft.get("weight_decay", 1e-4), ft.get("grad_clip", 0.1),
                    max_iters if max_iters is not None else ft.get("max_iters"),
                    device or cfg.get("device", "auto"))


def save(model: torch.nn.Module, kind: str, path: Path, meta: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "nafnet":                       # {"params": ...} like the released NAFNet weights
        torch.save({"params": model.state_dict(), "meta": meta}, path)
    else:                                      # plain state_dict like the released Zero-DCE weights
        torch.save(model.state_dict(), path)
    return path


def run_fold(cfg: dict, kind: str, photos: list[OwnPhoto], fold: int, max_iters: int | None = None,
             model: torch.nn.Module | None = None, device: str | None = None) -> dict:
    seed_everything(cfg["seed"] + fold)
    train = training_photos(photos, fold)
    t0 = time.time()
    fn = train_nafnet_fold if kind == "nafnet" else train_zerodce_fold
    skipped: list[str] = []
    model, hist = fn(cfg, train, model=model, max_iters=max_iters, device=device, skipped=skipped)
    oc = cfg["own_cv"]
    out = resolve_path(oc[f"{kind}_output"].format(fold=fold))
    meta = {"model": kind, "fold": fold, "n_train_photos": len(train),
            "train_image_ids": [p.image_id for p in train],
            "held_out_image_ids": [p.image_id for p in photos if p.fold == fold],
            "n_iters": len(hist), "final_loss": hist[-1] if hist else None,
            "skipped_too_small": skipped,
            "seconds": round(time.time() - t0, 1)}
    save(model, kind, out, meta)
    log_dir = resolve_path(oc["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"iter": np.arange(1, len(hist) + 1), "loss": hist}).to_csv(
        log_dir / f"{kind}_fold{fold}_loss.csv", index=False)
    (log_dir / f"{kind}_fold{fold}.json").write_text(json.dumps({**meta, "checkpoint": str(oc[f"{kind}_output"]
                                                                  .format(fold=fold))}, indent=2))
    log.info("%s fold %d: %d photos, %d iters, loss %.4f, %.0fs -> %s", kind, fold, len(train), len(hist),
             meta["final_loss"] or float("nan"), meta["seconds"], out)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, choices=["nafnet", "zerodce"])
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="default: all folds")
    ap.add_argument("--max-iters", type=int, default=None, help="stop each fold early (smoke tests)")
    ap.add_argument("--skip-existing", action="store_true", help="skip folds whose checkpoint exists (resume)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    photos = list_own(resolve_path(cfg["paths"]["own_manifest"]),
                      load_classes(resolve_path(cfg["classes_file"])))
    folds = args.folds if args.folds is not None else sorted({p.fold for p in photos})
    oc = cfg["own_cv"]
    for k in folds:
        if args.skip_existing and resolve_path(oc[f"{args.model}_output"].format(fold=k)).exists():
            log.info("%s fold %d: checkpoint exists, skipped", args.model, k)
            continue
        run_fold(cfg, args.model, photos, k, args.max_iters)
    write_fold_summary(cfg, args.model)
    return 0


def write_fold_summary(cfg: dict, kind: str) -> Path:
    """<log_dir>/<kind>_folds.csv from every per-fold JSON log (so resumed runs keep all folds)."""
    log_dir = resolve_path(cfg["own_cv"]["log_dir"])
    metas = [json.loads(f.read_text()) for f in sorted(log_dir.glob(f"{kind}_fold[0-9]*.json"))]
    summary = log_dir / f"{kind}_folds.csv"
    pd.DataFrame([{k: (";".join(v) if isinstance(v, list) else v) for k, v in m.items()
                   if not k.endswith("_ids")} for m in metas]).to_csv(summary, index=False)
    write_run_metadata(summary, cfg, {"model": kind, "folds": [m["fold"] for m in metas]})
    return summary


if __name__ == "__main__":
    sys.exit(main())
