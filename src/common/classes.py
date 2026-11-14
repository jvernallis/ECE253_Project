"""Class list handling (configs/classes.yaml)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import REPO_ROOT

DEFAULT_CLASSES_FILE = REPO_ROOT / "configs" / "classes.yaml"


@dataclass(frozen=True)
class ClassInfo:
    name: str
    imagenet_idx: int
    folder: str
    confusable: tuple[int, ...] = field(default_factory=tuple)


def load_classes(path: str | Path = DEFAULT_CLASSES_FILE) -> list[ClassInfo]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)["classes"]
    return [ClassInfo(name=c["name"], imagenet_idx=int(c["imagenet_idx"]),
                      folder=c.get("folder", c["name"].replace(" ", "_").lower()),
                      confusable=tuple(c.get("confusable", []) or []))
            for c in raw]


def folder_to_idx(classes: list[ClassInfo]) -> dict[str, int]:
    return {c.folder: c.imagenet_idx for c in classes}


def idx_to_class(classes: list[ClassInfo]) -> dict[int, ClassInfo]:
    return {c.imagenet_idx: c for c in classes}


def check_against_categories(classes: list[ClassInfo], categories: list[str]) -> list[str]:
    """Return a list of problems (empty if every name matches torchvision's list)."""
    problems: list[str] = []
    seen_idx: set[int] = set()
    seen_folder: set[str] = set()
    for c in classes:
        if not 0 <= c.imagenet_idx < len(categories):
            problems.append(f"{c.name}: index {c.imagenet_idx} out of range")
            continue
        if categories[c.imagenet_idx] != c.name:
            problems.append(f"{c.name}: index {c.imagenet_idx} is "
                            f"'{categories[c.imagenet_idx]}' in torchvision")
        if c.imagenet_idx in seen_idx:
            problems.append(f"duplicate index {c.imagenet_idx}")
        if c.folder in seen_folder:
            problems.append(f"duplicate folder {c.folder}")
        seen_idx.add(c.imagenet_idx)
        seen_folder.add(c.folder)
    return problems
