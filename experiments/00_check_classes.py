"""Check configs/classes.yaml against torchvision's ImageNet-1k category names.

Needs no weights download: the category list ships with torchvision.
Usage: python experiments/00_check_classes.py --config configs/classes.yaml
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401
from torchvision.models import ResNet50_Weights

from src.common.classes import check_against_categories, load_classes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/classes.yaml")
    args = ap.parse_args(argv)
    classes = load_classes(args.config)
    cats = ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
    problems = check_against_categories(classes, cats)
    for c in classes:
        flag = "" if cats[c.imagenet_idx] == c.name else "  <-- MISMATCH"
        conf = f"  (confusable: {', '.join(cats[i] for i in c.confusable)})" if c.confusable else ""
        print(f"{c.imagenet_idx:4d}  {c.name:22s} {c.folder:20s}{conf}{flag}")
    print(f"\n{len(classes)} classes, {len(problems)} problem(s)")
    for p in problems:
        print("  -", p)
    return 1 if problems or len(classes) != 30 else 0


if __name__ == "__main__":
    sys.exit(main())
