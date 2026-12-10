"""Scene-level 60/20/20 splits (adapt / val / test), stratified by class.

A scene and all of its degraded versions always live in exactly one split.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

SPLITS = ("adapt", "val", "test")


def make_scene_splits(scene_to_class: Mapping[str, str], fractions: Sequence[float] = (0.6, 0.2, 0.2),
                      seed: int = 0) -> dict[str, list[str]]:
    """Split scene ids per class. With 5 scenes per class this gives exactly 3/1/1.

    Counts per class: n_val = round(f_val * n), n_test = round(f_test * n),
    n_adapt = rest (so every scene is assigned)."""
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    by_class: dict[str, list[str]] = defaultdict(list)
    for sid, cls in scene_to_class.items():
        by_class[cls].append(sid)
    rng = np.random.default_rng(seed)
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    for cls in sorted(by_class):
        ids = sorted(by_class[cls])
        rng.shuffle(ids)
        n = len(ids)
        n_val = int(round(fractions[1] * n))
        n_test = int(round(fractions[2] * n))
        if n >= 3:  # keep at least one scene in each split when possible
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        n_adapt = n - n_val - n_test
        out["adapt"] += ids[:n_adapt]
        out["val"] += ids[n_adapt:n_adapt + n_val]
        out["test"] += ids[n_adapt + n_val:]
    return {k: sorted(v) for k, v in out.items()}


def check_disjoint(splits: Mapping[str, Sequence[str]]) -> None:
    seen: dict[str, str] = {}
    for name, ids in splits.items():
        for sid in ids:
            if sid in seen:
                raise ValueError(f"scene {sid} is in both {seen[sid]} and {name}")
            seen[sid] = name


def write_splits(splits: Mapping[str, Sequence[str]], out_dir: str | Path, prefix: str = "") -> None:
    """Write `<prefix>adapt.txt`, `<prefix>val.txt`, `<prefix>test.txt` (one scene id per line)."""
    check_disjoint(splits)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        (out_dir / f"{prefix}{name}.txt").write_text("\n".join(splits.get(name, [])) + "\n",
                                                   encoding="utf-8", newline="\n")


def read_splits(split_dir: str | Path, prefix: str = "") -> dict[str, list[str]]:
    split_dir = Path(split_dir)
    out = {}
    for name in SPLITS:
        f = split_dir / f"{prefix}{name}.txt"
        out[name] = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()] if f.exists() else []
    check_disjoint(out)
    return out


def scene_to_split(splits: Mapping[str, Sequence[str]]) -> dict[str, str]:
    return {sid: name for name, ids in splits.items() for sid in ids}
