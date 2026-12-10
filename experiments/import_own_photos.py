"""Import our own photos from the dataset spreadsheet (Stage 3, redesigned 2026-12-02).

Reads the pictures anchored in column A and the label in column B, maps each label to
an ImageNet class (configs/own_classes.yaml: aliases fix typos/synonyms), groups
consecutive same-class rows into scenes and assigns 5 cross-validation folds by scene.

  python experiments/import_own_photos.py --xlsx data/Ece253_dataset.xlsx

Writes data/raw/own/<class>/r<row>.<ext> (not committed) and the manifest
data/own_photos.csv (committed). Refuses to overwrite an existing manifest unless
--force, since folds must stay fixed once results exist.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from src.common.classes import load_classes
from src.common.config import REPO_ROOT, resolve_path
from src.common.own_photos import import_xlsx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xlsx", default="data/Ece253_dataset.xlsx")
    ap.add_argument("--out", default="data/raw/own")
    ap.add_argument("--manifest", default="data/own_photos.csv")
    ap.add_argument("--classes", default="configs/own_classes.yaml")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=253)
    ap.add_argument("--rel-to", default=str(REPO_ROOT), help="manifest `file` paths are relative to this")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    manifest = resolve_path(args.manifest)
    if manifest.exists() and not args.force:
        print(f"{manifest} exists; use --force to rebuild (folds must stay fixed once results exist)")
        return 1
    df = import_xlsx(resolve_path(args.xlsx), resolve_path(args.out), load_classes(resolve_path(args.classes)),
                     args.folds, args.seed, args.rel_to)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest, index=False)
    print(f"{len(df)} photos, {df['folder'].nunique()} classes, {df['scene_id'].nunique()} scenes -> {manifest}")
    print("images per fold:", df.groupby("fold").size().to_dict())
    print("scenes per fold:", df.groupby("fold")["scene_id"].nunique().to_dict())
    relabeled = df[df["label_raw"].str.strip().str.lower() != df["class_name"]]
    print("label -> ImageNet class:",
          dict(sorted({(r.label_raw, r.class_name) for r in relabeled.itertuples()})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
