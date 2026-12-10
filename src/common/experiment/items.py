"""Data items: the images an experiment runs on, one `Item` per image (or real capture).

Sources (cfg["data"]["source"]):
  imagenet : ImageNet val30 subset (data/external/imagenet_val30), split by the
             committed data/splits/imagenet_*.txt files
  own      : our own photos (data/own_photos.csv); all of them are test data
  raw      : real degraded captures in data/raw/<artifact>/ (original capture plan, unused)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.common.classes import load_classes
from src.common.config import resolve_path
from src.common.imagenet_subset import list_subset
from src.common.own_photos import list_own
from src.common.rawdata import discover_scenes
from src.common.splits import read_splits, scene_to_split


@dataclass
class Item:
    scene_id: str
    split: str
    class_folder: str
    label: int
    artifact: str
    source: str                       # synthetic | real
    path: Path                        # image to load (clean for synthetic, capture for real)
    ref_path: Path | None = None
    level: str = "clean"              # real: lv1/lv2/lv3/ref
    meta: dict = field(default_factory=dict)
    image_id: str = ""                # seeds the synthetic degradations (defaults to scene_id)
    dataset: str = ""                 # imagenet_val30 | own_photos | raw
    fold: int = -1                    # own photos: cross-validation fold (-1 = none)
    correct: tuple[int, ...] = ()     # ImageNet indices counted correct (default: (label,))
    lenient: tuple[int, ...] = ()     # secondary lenient metric (empty = not reported)

    def __post_init__(self) -> None:
        self.image_id = self.image_id or self.scene_id
        self.correct = tuple(self.correct) or (self.label,)


def load_items(cfg: dict, splits: list[str]) -> list[Item]:
    """All items of cfg's data source that fall in `splits`, optionally limited to the
    first `data.max_per_class` scenes per class and split (sample runs)."""
    d = cfg["data"]
    classes = load_classes(resolve_path(cfg.get("classes_file", "configs/classes.yaml")))
    f2i = {c.folder: c.imagenet_idx for c in classes}
    by_folder = {c.folder: c for c in classes}
    sets = {f: (c.correct_set, c.lenient_set if c.lenient else ()) for f, c in by_folder.items()}
    split_dir = resolve_path(cfg["paths"]["splits"])
    items: list[Item] = []
    if d["source"] == "imagenet":
        s2s = scene_to_split(read_splits(split_dir, prefix="imagenet_"))
        for im in list_subset(resolve_path(cfg["paths"]["imagenet_subset"]), classes):
            sp = s2s.get(im.scene_id)
            if sp in splits:
                items.append(Item(im.scene_id, sp, im.class_folder, im.label, d.get("artifact", "none"),
                                  "synthetic", im.path, im.path, dataset="imagenet_val30",
                                  correct=sets[im.class_folder][0], lenient=sets[im.class_folder][1]))
    elif d["source"] == "own":
        # every photo is test data (no tuning on our photos); the fold is only used to
        # pick the cross-validated fine-tuned checkpoint that never saw the photo
        if "test" in splits:
            any_lenient = any(c.lenient for c in classes)
            for ph in list_own(resolve_path(cfg["paths"]["own_manifest"]), classes):
                cs, ls = sets[ph.class_folder]
                items.append(Item(ph.scene_id, "test", ph.class_folder, ph.label, d.get("artifact", "none"),
                                  "synthetic", ph.path, ph.path, image_id=ph.image_id, dataset="own_photos",
                                  fold=ph.fold, correct=cs, lenient=(ls or cs) if any_lenient else ()))
    elif d["source"] == "raw":
        art = d["artifact"]
        s2s = scene_to_split(read_splits(split_dir, prefix=f"{art}_"))
        levels = list(d.get("levels", ["lv1", "lv2", "lv3"]))
        for s in discover_scenes(resolve_path(cfg["paths"]["raw"]), art):
            sp = s2s.get(s.scene_id)
            if sp not in splits or s.class_folder not in f2i:
                continue
            if d.get("include_ref", True) and s.ref is not None:
                items.append(Item(s.scene_id, sp, s.class_folder, f2i[s.class_folder], art, "real",
                                  s.ref, s.ref, "ref", s.meta, dataset="raw",
                                  correct=sets[s.class_folder][0], lenient=sets[s.class_folder][1]))
            for lv in levels:
                if lv in s.levels:
                    items.append(Item(s.scene_id, sp, s.class_folder, f2i[s.class_folder], art, "real",
                                      s.levels[lv], s.ref, lv, s.meta, dataset="raw",
                                      correct=sets[s.class_folder][0], lenient=sets[s.class_folder][1]))
    else:
        raise ValueError(f"unknown data source {d['source']}")
    mpc = d.get("max_per_class")
    if mpc:
        keep, seen = [], {}
        for it in items:
            k = (it.class_folder, it.split)
            ids = seen.setdefault(k, [])
            if it.scene_id in ids or len(ids) < mpc:
                if it.scene_id not in ids:
                    ids.append(it.scene_id)
                keep.append(it)
        items = keep
    if not items:
        raise RuntimeError(f"no items for splits {splits} (source={d['source']})")
    return items


def output_subdir(source: str) -> str:
    """synthetic/ for synthetically degraded data (ImageNet or our photos), real/ for real captures."""
    return "real" if source == "raw" else "synthetic"


def thin_scenes(items: list[Item], n: int | None) -> list[Item]:
    """Keep n scenes spread evenly over the (class-ordered) item list, with all items of
    each kept scene. Used to shrink the tuning set; None or n >= #scenes keeps all."""
    scenes = list(dict.fromkeys(i.scene_id for i in items))
    if not n or n >= len(scenes):
        return items
    keep = {scenes[int(k)] for k in np.linspace(0, len(scenes) - 1, n).round()}
    return [i for i in items if i.scene_id in keep]


def shard_items(items: list[Item], shard: tuple[int, int] | None) -> list[Item]:
    """Scenes i, i+N, i+2N, ... of the sorted scene list (all conditions of a scene stay
    together). Conditions are seeded per scene, so sharding does not change any result."""
    if not shard:
        return items
    i, n = shard
    scenes = sorted({it.scene_id for it in items})
    keep = set(scenes[i::n])
    return [it for it in items if it.scene_id in keep]
