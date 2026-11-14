"""Builders for fake data trees used ONLY in tests (pytest tmp dirs).

These images are skimage samples with synthetic degradations; nothing built
here is a result and nothing is written outside the given temp directory.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from skimage import data

from src.common.io import save_image, to_float
from src.degrade.blur import motion_blur
from src.degrade.lowlight import low_light

_SOURCES = ["astronaut", "coffee", "chelsea", "rocket", "camera", "immunohistochemistry", "hubble_deep_field"]


def _source(i: int, size: tuple[int, int]) -> np.ndarray:
    im = to_float(getattr(data, _SOURCES[i % len(_SOURCES)])())
    if im.ndim == 2:
        im = np.stack([im] * 3, -1)
    h, w = size
    rng = np.random.default_rng(i)
    y = rng.integers(0, max(im.shape[0] - h, 0) + 1)
    x = rng.integers(0, max(im.shape[1] - w, 0) + 1)
    crop = im[y:y + h, x:x + w]
    if crop.shape[:2] != (h, w):
        crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(crop, dtype=np.float32)


def known_warp(img: np.ndarray, dx: float, dy: float, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Warp with a small rotation + shift. Returns (warped, H) where H maps
    reference coords to warped-image coords (the registration convention)."""
    h, w = img.shape[:2]
    A = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    A[:, 2] += (dx, dy)
    H = np.vstack([A, [0, 0, 1]])
    warped = cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_REFLECT)
    return warped.astype(np.float32), H


def _meta(art: str, lv: str | None = None) -> dict:
    return {"device": "fake", "shutter": {"lv1": "1/30", "lv2": "1/15", "lv3": "1/8"}.get(lv, "1/60"),
            "iso": 800, "lux": 300, "handheld": art in ("blur", "composite"), "date": "2026-11-13",
            "synthetic": True}


def build_fake_tree(root: str | Path, classes: tuple[str, ...] = ("banana", "laptop"),
                    n_scenes: int = 5, size: tuple[int, int] = (192, 256),
                    artifacts: tuple[str, ...] = ("blur", "lowlight", "composite")) -> Path:
    root = Path(root)
    k = 0
    for art in artifacts:
        for ci, cls in enumerate(classes):
            for s in range(n_scenes):
                k += 1
                sdir = root / art / cls / f"s{s + 1:02d}"
                sdir.mkdir(parents=True, exist_ok=True)
                ref = _source(ci * 31 + s, size)
                save_image(sdir / "ref.png", ref)
                rng = np.random.default_rng(k)
                levels = ("lv1",) if art == "composite" else ("lv1", "lv2", "lv3")
                for li, lv in enumerate(levels):
                    if art == "blur":
                        warped, _ = known_warp(ref, 2.0 + li, -1.5, 0.8)
                        img = motion_blur(warped, 3 + 3 * li, 20 * li, 0.005, rng)
                    elif art == "lowlight":
                        img = low_light(ref, [0.4, 0.2, 0.08][li], 1.4, 0.01, 2000, rng)
                    else:
                        warped, _ = known_warp(ref, 1.5, 1.0, -0.5)
                        img = low_light(motion_blur(warped, 6, 45, 0.0, rng), 0.15, 1.4, 0.01, 2000, rng)
                    save_image(sdir / f"{lv}.jpg", img)
                (sdir / "meta.json").write_text(json.dumps(_meta(art)))
    return root


def build_fake_imagenet(root: str | Path, class_folders: tuple[str, ...] = ("banana", "laptop"),
                        n_per_class: int = 5, size: tuple[int, int] = (160, 200)) -> Path:
    """Fake prepared ImageNet subset: <root>/<class_folder>/ILSVRC2012_val_*.JPEG."""
    root = Path(root)
    k = 0
    for ci, cf in enumerate(class_folders):
        for i in range(n_per_class):
            k += 1
            save_image(root / cf / f"ILSVRC2012_val_{k:08d}.JPEG", _source(ci * 17 + i, size))
    return root
