"""Register every hand-held blur capture (lv1-3) to its tripod reference.

Writes a CSV (one row per capture) with the homography, residual and pass flag;
pairs above `registration.max_residual` are excluded from PSNR/SSIM and from
NAFNet fine-tuning. Prints how many pairs pass, per level.
Usage: python experiments/register_blur_pairs.py --config configs/blur.yaml [--artifact blur]
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401
import pandas as pd

from src.common.config import load_config, resolve_path
from src.common.io import load_image, resize_long_side
from src.common.logging_utils import get_logger
from src.common.rawdata import discover_scenes
from src.common.registration import register_pair
from src.common.runmeta import write_run_metadata
from src.common.seeding import seed_everything
from src.common.splits import read_splits, scene_to_split


def run(cfg: dict, artifact: str = "blur") -> pd.DataFrame:
    rc = cfg["registration"]
    root = resolve_path(cfg["paths"]["raw"])
    s2s = scene_to_split(read_splits(resolve_path(cfg["paths"]["splits"]), prefix=f"{artifact}_"))
    rows = []
    for s in discover_scenes(root, artifact):
        if s.ref is None:
            continue
        ref = resize_long_side(load_image(s.ref), cfg.get("working_long_side"))
        for lv, p in s.levels.items():
            img = resize_long_side(load_image(p), cfg.get("working_long_side"))
            r = register_pair(img, ref, rc.get("max_side", 512), rc.get("smooth_sigma", 2.0),
                              rc.get("iterations", 200))
            rows.append({"scene_id": s.scene_id, "class_folder": s.class_folder, "level": lv,
                         "split": s2s.get(s.scene_id, "unassigned"), "img_path": str(p),
                         "ref_path": str(s.ref), "residual": r.residual, "ecc": r.ecc,
                         "init": r.init, "success": int(r.success),
                         "passed": int(r.success and r.residual <= rc["max_residual"]),
                         "H": r.H_str()})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--artifact", default="blur")
    ap.add_argument("--out", default=None, help="override registration.output_csv")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    log = get_logger()
    df = run(cfg, args.artifact)
    out = resolve_path(args.out or cfg["registration"]["output_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    write_run_metadata(out, cfg)
    if len(df):
        summ = df.groupby("level")["passed"].agg(["sum", "count"])
        log.info("registration pass counts (threshold %.3f):\n%s", cfg["registration"]["max_residual"], summ)
    log.info("wrote %s (%d captures, %d passed)", out, len(df), int(df["passed"].sum()) if len(df) else 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
