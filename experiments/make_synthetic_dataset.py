"""Save the synthetic blurred / darkened ImageNet images to disk and classify them
with the frozen classifiers (ResNet-50, ViT-B/16).

Images are generated with the same functions and seeds as experiment 01
(src.common.experiment.synthetic_conditions), so each saved image is the one
experiment 01 classified, up to 8-bit PNG quantization.

Layout:  <dataset_dir>/synthetic_<condition>/<class_folder>/<stem>.png
         <dataset_dir>/manifest.csv (+ manifest.meta.json)
Results: <output_dir>/synthetic/per_image.csv, summary.csv, accuracy-vs-severity plots

Usage:
  python experiments/make_synthetic_dataset.py --config configs/synthetic_dataset.yaml --max-per-class 1
  ... --no-eval           only write the images
  ... --eval-only         only classify an existing dataset (reads manifest.csv)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from src.classify.models import build_classifiers
from src.common.config import load_config, resolve_path
from src.common.experiment import (load_items, plot_accuracy_vs_severity, resolve_conditions,
                                   synthetic_conditions)
from src.common.io import load_image, resize_long_side, to_uint8
from src.common.logging_utils import get_logger
from src.common.metrics import classification_rows, summarize
from src.common.runmeta import write_run_metadata
from src.common.seeding import seed_everything

log = get_logger("synthetic_dataset")


def write_dataset(cfg: dict, out: Path) -> pd.DataFrame:
    from PIL import Image

    items = load_items(cfg, list(cfg.get("splits", ["adapt", "val", "test"])))
    specs = resolve_conditions(cfg)
    rows = []
    for n, it in enumerate(items):
        img = resize_long_side(load_image(it.path), cfg.get("working_long_side"), cfg.get("allow_upscale", False))
        stem = Path(it.path).stem
        for cond in synthetic_conditions(img, it, specs, cfg["seed"]):
            rel = Path(f"synthetic_{cond.name}") / it.class_folder / f"{stem}.png"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(to_uint8(cond.image)).save(out / rel)
            row = {"path": rel.as_posix(), "scene_id": it.scene_id, "split": it.split,
                   "class_folder": it.class_folder, "label": it.label, "source": "synthetic",
                   "condition": cond.name, "condition_type": cond.ctype, "severity": cond.severity,
                   "severity_value": cond.severity_value}
            row.update({k: v for k, v in cond.extra.items() if np.isscalar(v)})
            rows.append(row)
        if (n + 1) % max(1, len(items) // 10) == 0:
            log.info("wrote %d/%d source images", n + 1, len(items))
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False)
    write_run_metadata(out / "manifest.csv", cfg, {"n_images": len(man), "n_scenes": len(items),
                                                    "format": "8-bit PNG"})
    return man


def evaluate_dataset(cfg: dict, data_dir: Path, man: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    classifiers = build_classifiers(cfg)
    bs = int(cfg.get("batch_size", 32))
    parts = []
    for cname, clf in classifiers.items():
        for i in range(0, len(man), bs):
            chunk = man.iloc[i:i + bs]
            probs = clf.predict_proba([load_image(data_dir / p) for p in chunk["path"]])
            cols = classification_rows(probs, chunk["label"].tolist())
            df = chunk.copy()
            df["artifact"], df["method"], df["classifier"] = "none", "none", cname
            for k, v in cols.items():
                df[k] = v
            parts.append(df)
        log.info("classified %d images with %s", len(man), cname)
    res = pd.concat(parts, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "per_image.csv", index=False)
    write_run_metadata(out_dir / "per_image.csv", cfg, {"dataset_dir": str(data_dir), "n_rows": len(res),
                                                         "classifiers": "frozen torchvision ImageNet-1k"})
    b = cfg.get("bootstrap", {})
    summ = summarize(res, ["source", "condition_type", "severity", "severity_value", "method", "classifier"],
                     n_boot=b.get("n_boot", 2000), ci=b.get("ci", 0.95), seed=cfg["seed"])
    summ.to_csv(out_dir / "summary.csv", index=False)
    plot_accuracy_vs_severity(summ, out_dir)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/synthetic_dataset.yaml")
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="first N scenes per class in each split; dirs get an _mpcN suffix")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--out", default=None, help="results dir (default: output_dir from the config)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--no-eval", action="store_true")
    g.add_argument("--eval-only", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    sfx = ""
    if args.max_per_class:
        cfg["data"]["max_per_class"] = args.max_per_class
        sfx = f"_mpc{args.max_per_class}"
    data_dir = resolve_path(args.dataset_dir or cfg["dataset_dir"] + sfx)
    out_dir = resolve_path(args.out or cfg["output_dir"] + sfx) / "synthetic"
    if args.eval_only:
        man = pd.read_csv(data_dir / "manifest.csv")
    else:
        man = write_dataset(cfg, data_dir)
        log.info("dataset: %d images in %s", len(man), data_dir)
    if not args.no_eval:
        evaluate_dataset(cfg, data_dir, man, out_dir)
        log.info("results in %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
