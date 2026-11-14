"""Write scene-level 60/20/20 split files (adapt / val / test), stratified by class.

Our photos:   python experiments/make_splits.py --artifact blur --root data/raw
ImageNet:     python experiments/make_splits.py --artifact imagenet --root data/external/imagenet_val30
Writes data/splits/<artifact>_{adapt,val,test}.txt. Refuses to overwrite existing
split files unless --force (splits must stay fixed once results exist).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from src.common.classes import load_classes
from src.common.imagenet_subset import list_subset
from src.common.rawdata import discover_scenes, scene_class_map
from src.common.splits import make_scene_splits, write_splits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", required=True, choices=["blur", "lowlight", "composite", "imagenet"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=253)
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.6, 0.2, 0.2])
    ap.add_argument("--classes", default="configs/classes.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    classes = load_classes(args.classes)
    if args.artifact == "imagenet":
        s2c = {im.scene_id: im.class_folder for im in list_subset(args.root, classes)}
    else:
        valid = {c.folder for c in classes}
        s2c = {k: v for k, v in scene_class_map(discover_scenes(args.root, args.artifact)).items()
               if v in valid}
    if not s2c:
        print(f"no scenes found for {args.artifact} under {args.root}")
        return 1
    out = Path(args.out)
    if (out / f"{args.artifact}_test.txt").exists() and not args.force:
        print(f"{out}/{args.artifact}_*.txt exist; use --force to overwrite")
        return 1
    sp = make_scene_splits(s2c, args.fractions, args.seed)
    write_splits(sp, out, prefix=f"{args.artifact}_")
    print({k: len(v) for k, v in sp.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
