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
    # Extra ImageNet indices counted CORRECT: only for labels broader than any single
    # ImageNet class (own photos: chair, clock, phone). {idx: torchvision name}.
    accept: dict[int, str] = field(default_factory=dict, hash=False, compare=False)
    # Close neighbors counted correct only in the secondary "lenient" metric.
    lenient: dict[int, str] = field(default_factory=dict, hash=False, compare=False)
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def correct_set(self) -> tuple[int, ...]:
        """ImageNet indices that count as correct (primary metrics)."""
        return (self.imagenet_idx, *sorted(self.accept))

    @property
    def lenient_set(self) -> tuple[int, ...]:
        """Indices correct under the secondary lenient metric (correct_set + lenient)."""
        return (*self.correct_set, *sorted(self.lenient))


def _idx_map(raw) -> dict[int, str]:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    return {int(k): "" for k in raw}


def load_classes(path: str | Path = DEFAULT_CLASSES_FILE) -> list[ClassInfo]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)["classes"]
    return [ClassInfo(name=c["name"], imagenet_idx=int(c["imagenet_idx"]),
                      folder=c.get("folder", c["name"].replace(" ", "_").lower()),
                      confusable=tuple(c.get("confusable", []) or []),
                      accept=_idx_map(c.get("accept")), lenient=_idx_map(c.get("lenient")),
                      aliases=tuple(c.get("aliases", []) or []))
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
        for kind, extra in (("accept", c.accept), ("lenient", c.lenient)):
            for i, nm in extra.items():
                if not 0 <= i < len(categories):
                    problems.append(f"{c.name}: {kind} index {i} out of range")
                elif nm and categories[i] != nm:
                    problems.append(f"{c.name}: {kind} index {i} is '{categories[i]}' in torchvision, not '{nm}'")
        if set(c.accept) & set(c.lenient):
            problems.append(f"{c.name}: an index is in both accept and lenient")
    return problems
