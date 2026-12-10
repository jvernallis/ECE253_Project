"""Real degraded captures (the ORIGINAL capture plan): scene discovery, structure
checks, and dataset helpers. No such scenes were collected; the photos we did take are
handled by own_photos.py. This code is kept and tested.

Layout:  data/raw/<artifact>/<class_folder>/<scene_id>/
           ref.<ext>                 sharp, well-lit tripod reference
           lv1.<ext> lv2.<ext> lv3.<ext>   degraded captures, lv1 = mildest
           meta.json                 device, shutter, iso, lux, handheld, date
artifact in {blur, lowlight, composite}; composite scenes need ref + at least lv1.
Global scene id: "<artifact>/<class_folder>/<scene_id>".
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .classes import ClassInfo, load_classes
from .config import resolve_path
from .io import IMAGE_EXTS, find_image

ARTIFACTS = ("blur", "lowlight", "composite")
LEVELS = ("lv1", "lv2", "lv3")
META_REQUIRED = ("device", "shutter", "iso", "lux", "handheld", "date")


@dataclass
class Scene:
    artifact: str
    class_folder: str
    name: str
    path: Path
    ref: Path | None
    levels: dict[str, Path] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def scene_id(self) -> str:
        return f"{self.artifact}/{self.class_folder}/{self.name}"


def discover_scenes(root: str | Path, artifact: str) -> list[Scene]:
    root = Path(root) / artifact
    scenes: list[Scene] = []
    if not root.exists():
        return scenes
    for cdir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for sdir in sorted(p for p in cdir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            meta = {}
            mf = sdir / "meta.json"
            if mf.exists():
                try:
                    meta = json.loads(mf.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    meta = {"_invalid": True}
            levels = {lv: p for lv in LEVELS if (p := find_image(sdir, lv)) is not None}
            scenes.append(Scene(artifact, cdir.name, sdir.name, sdir, find_image(sdir, "ref"),
                                levels, meta))
    return scenes


def check_tree(root: str | Path, classes: list[ClassInfo] | None = None,
               artifacts: tuple[str, ...] = ARTIFACTS, target_per_class: int = 5) -> dict:
    """Validate the raw-data tree. Returns {"problems": [...], "warnings": [...],
    "counts": {artifact: {class: n_scenes}}, "n_scenes": {artifact: n}}."""
    classes = classes or load_classes()
    valid = {c.folder for c in classes}
    root = Path(root)
    problems: list[str] = []
    warnings: list[str] = []
    counts: dict[str, dict[str, int]] = {}
    if not root.exists():
        return {"problems": [f"root {root} does not exist"], "warnings": [], "counts": {},
                "n_scenes": {}}
    for art in artifacts:
        adir = root / art
        counts[art] = {c.folder: 0 for c in classes}
        if not adir.exists():
            warnings.append(f"{art}: folder missing")
            continue
        for cdir in sorted(p for p in adir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if cdir.name not in valid:
                problems.append(f"{art}/{cdir.name}: not a class folder in configs/classes.yaml")
        for s in discover_scenes(root, art):
            if s.class_folder not in valid:
                continue
            counts[art][s.class_folder] += 1
            sid = s.scene_id
            if s.ref is None:
                problems.append(f"{sid}: missing ref image")
            needed = ("lv1",) if art == "composite" else LEVELS
            for lv in needed:
                if lv not in s.levels:
                    problems.append(f"{sid}: missing {lv} image")
            stray = [p.name for p in s.path.iterdir() if p.suffix.lower() in IMAGE_EXTS
                     and p.stem not in ("ref",) + LEVELS]
            if stray:
                warnings.append(f"{sid}: unexpected image files {stray}")
            if not s.meta:
                problems.append(f"{sid}: missing meta.json")
            elif s.meta.get("_invalid"):
                problems.append(f"{sid}: meta.json is not valid JSON")
            else:
                miss = [k for k in META_REQUIRED if k not in s.meta]
                if miss:
                    problems.append(f"{sid}: meta.json missing keys {miss}")
        for c, n in counts[art].items():
            if 0 < n < target_per_class:
                warnings.append(f"{art}/{c}: {n} scenes (target {target_per_class})")
    n_scenes = {a: sum(v.values()) for a, v in counts.items()}
    return {"problems": problems, "warnings": warnings, "counts": counts, "n_scenes": n_scenes}


def scene_class_map(scenes: list[Scene]) -> dict[str, str]:
    return {s.scene_id: s.class_folder for s in scenes}


# ------------------------------------------------------- helpers for training
def _scenes_in_split(cfg: dict, artifact: str, split: str) -> list[Scene]:
    from .splits import read_splits

    root = resolve_path(cfg["paths"]["raw"])
    sp = read_splits(resolve_path(cfg["paths"]["splits"]), prefix=f"{artifact}_")
    ids = set(sp.get(split, []))
    if not ids:
        raise FileNotFoundError(f"no scenes in split '{split}' for {artifact}; run make_splits first")
    return [s for s in discover_scenes(root, artifact) if s.scene_id in ids]


def scene_refs(cfg: dict, artifact: str, split: str) -> list[Path]:
    return [s.ref for s in _scenes_in_split(cfg, artifact, split) if s.ref is not None]


def scene_degraded_images(cfg: dict, artifact: str, split: str) -> list[Path]:
    return [p for s in _scenes_in_split(cfg, artifact, split) for p in s.levels.values()]


def load_registered_pairs(cfg: dict, split: str = "adapt") -> list[tuple[np.ndarray, np.ndarray]]:
    """Registered (blurred, sharp) pairs that passed the residual threshold,
    read from the registration CSV written by experiments/register_blur_pairs.py."""
    import pandas as pd

    from .io import load_image, resize_long_side
    from .registration import warp_to_ref

    csv = resolve_path(cfg["registration"]["output_csv"])
    if not csv.exists():
        raise FileNotFoundError(f"{csv} not found; run experiments/register_blur_pairs.py first")
    df = pd.read_csv(csv)
    df = df[(df["split"] == split) & (df["passed"] == 1)]
    pairs = []
    for _, r in df.iterrows():
        ref = resize_long_side(load_image(r["ref_path"]), cfg.get("working_long_side"))
        mov = resize_long_side(load_image(r["img_path"]), cfg.get("working_long_side"))
        H = np.array([float(v) for v in str(r["H"]).split(";")]).reshape(3, 3)
        pairs.append((warp_to_ref(mov, H, ref.shape[:2]), ref))
    return pairs
