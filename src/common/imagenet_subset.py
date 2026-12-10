"""ImageNet validation subset for our 30 classes (Stage 2).

Prepared layout (by experiments/prepare_imagenet_subset.py):
    data/external/imagenet_val30/<class_folder>/<ILSVRC2012_val_XXXXXXXX>.JPEG
Each image is its own "scene"; scene id = "imagenet/<class_folder>/<stem>".

ImageNet must be downloaded by the user under its license; we never scrape it.
Supported sources:
  (a) val images in 1000 WordNet-id folders (the common `valprep.sh` layout),
      with a synset mapping file (LOC_synset_mapping.txt, one "wnid name" per
      line in class-index order) or, if absent, sorted folder names (requires
      all 1000 folders, sorted order == torchvision index order);
  (b) Kaggle layout: flat val folder + LOC_val_solution.csv + LOC_synset_mapping.txt;
  (c) class-index folders (e.g. Kaggle "sautkin/imagenet1kvalid"): 1000 folders named by
      the zero-padded torchvision class index (00000 ... 00999). Detected automatically
      when no mapping/CSV is given and every folder name is numeric.
"""
from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

from .classes import ClassInfo
from .io import IMAGE_EXTS


@dataclass
class SubsetImage:
    scene_id: str
    path: Path
    class_folder: str
    label: int


def read_synset_mapping(path: str | Path) -> list[str]:
    """Return wnids in class-index order from LOC_synset_mapping.txt."""
    return [ln.split()[0] for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def _is_index_layout(val_dir: Path) -> bool:
    dirs = [p.name for p in val_dir.iterdir() if p.is_dir()]
    return bool(dirs) and all(d.isdigit() for d in dirs)


def prepare_subset(val_dir: str | Path, out_dir: str | Path, classes: list[ClassInfo],
                   synset_mapping: str | Path | None = None, solution_csv: str | Path | None = None,
                   copy: bool = True) -> dict[str, int]:
    """Copy (or symlink) the 50 val images of each of our classes into out_dir.
    Returns {class_folder: n_images}."""
    val_dir, out_dir = Path(val_dir), Path(out_dir)
    want = {c.imagenet_idx: c for c in classes}
    if synset_mapping is not None:
        wnids = read_synset_mapping(synset_mapping)
    elif solution_csv is None and _is_index_layout(val_dir):
        # folder name is the class index; only the folders of our classes need to exist
        by_idx = {int(d.name): d.name for d in val_dir.iterdir() if d.is_dir()}
        wnids = [by_idx.get(i, f"{i:05d}") for i in range(max(max(by_idx), max(want)) + 1)]
    else:
        wnids = sorted(p.name for p in val_dir.iterdir() if p.is_dir() and p.name.startswith("n"))
        if len(wnids) != 1000:
            raise ValueError("without a synset mapping file all 1000 wnid folders are required "
                             f"(found {len(wnids)})")
    idx_of = {w: i for i, w in enumerate(wnids)}
    counts = {c.folder: 0 for c in classes}

    def _place(src: Path, cls: ClassInfo) -> None:
        dst = out_dir / cls.folder / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        if copy:
            shutil.copy2(src, dst)
        else:
            dst.symlink_to(src.resolve())
        counts[cls.folder] += 1

    if solution_csv is not None:  # Kaggle flat layout
        with open(solution_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                wnid = row["PredictionString"].split()[0]
                i = idx_of.get(wnid)
                if i in want:
                    src = next((val_dir / (row["ImageId"] + e) for e in (".JPEG", ".jpeg", ".jpg")
                                if (val_dir / (row["ImageId"] + e)).exists()), None)
                    if src is None:
                        raise FileNotFoundError(f"{row['ImageId']} listed in CSV but missing")
                    _place(src, want[i])
    else:
        for i, cls in want.items():
            folder = val_dir / wnids[i]
            if not folder.exists():
                raise FileNotFoundError(f"missing folder {folder} for class {cls.name}")
            for src in sorted(folder.iterdir()):
                if src.suffix.lower() in IMAGE_EXTS:
                    _place(src, cls)
    return counts


def list_subset(root: str | Path, classes: list[ClassInfo]) -> list[SubsetImage]:
    root = Path(root)
    out = []
    for c in classes:
        d = root / c.folder
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                out.append(SubsetImage(f"imagenet/{c.folder}/{p.stem}", p, c.folder, c.imagenet_idx))
    return out
