"""Build data/external/imagenet_val30/ from a local ImageNet validation set.

ImageNet must be downloaded by you under its license (we do not download it).
(a) wnid-folder layout:  --val-dir <val with 1000 wnid folders> [--synset-mapping LOC_synset_mapping.txt]
(b) Kaggle layout:       --val-dir <flat val folder> --solution-csv LOC_val_solution.csv
                         --synset-mapping LOC_synset_mapping.txt
Expect 50 images per class (1500 total); exits 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from src.common.classes import load_classes
from src.common.imagenet_subset import prepare_subset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out", default="data/external/imagenet_val30")
    ap.add_argument("--synset-mapping", default=None)
    ap.add_argument("--solution-csv", default=None)
    ap.add_argument("--symlink", action="store_true", help="symlink instead of copying")
    ap.add_argument("--classes", default="configs/classes.yaml")
    ap.add_argument("--expect", type=int, default=50)
    args = ap.parse_args(argv)
    counts = prepare_subset(args.val_dir, args.out, load_classes(args.classes), args.synset_mapping,
                            args.solution_csv, copy=not args.symlink)
    bad = {k: v for k, v in counts.items() if v != args.expect}
    print(f"{sum(counts.values())} images in {len(counts)} classes -> {args.out}")
    for k, v in bad.items():
        print(f"  {k}: {v} images (expected {args.expect})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
