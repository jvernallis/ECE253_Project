"""Check the raw-data tree: folder structure, files, metadata, scenes per class.

Run this first in Stage 3, before anything else.
Usage: python experiments/check_raw_data.py --root data/raw [--classes configs/classes.yaml]
Exit code 1 if there are problems (missing files/metadata, unknown class folders).
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from src.common.classes import load_classes
from src.common.rawdata import ARTIFACTS, check_tree


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--classes", default="configs/classes.yaml")
    ap.add_argument("--artifacts", nargs="+", default=list(ARTIFACTS))
    ap.add_argument("--target", type=int, default=5, help="target scenes per class")
    args = ap.parse_args(argv)
    rep = check_tree(args.root, load_classes(args.classes), tuple(args.artifacts), args.target)
    for art, counts in rep["counts"].items():
        n = rep["n_scenes"].get(art, 0)
        nonzero = {k: v for k, v in counts.items() if v}
        print(f"[{art}] {n} scenes in {len(nonzero)} classes")
        for k, v in sorted(nonzero.items()):
            print(f"    {k:20s} {v}")
    for w in rep["warnings"]:
        print("WARNING:", w)
    for p in rep["problems"]:
        print("PROBLEM:", p)
    print(f"\n{len(rep['problems'])} problem(s), {len(rep['warnings'])} warning(s)")
    return 1 if rep["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
