"""Image I/O. Images inside the pipeline are float32 HxWx3 RGB arrays in [0, 1]."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".heic", ".webp")


def load_image(path: str | Path) -> np.ndarray:
    """Load an image, apply EXIF orientation, convert to RGB float32 in [0, 1]."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16B", "I"):
            arr = np.asarray(im, dtype=np.float32)
            arr = arr / (65535.0 if arr.max() > 255 else 255.0)
            arr = np.repeat(arr[..., None], 3, axis=2)
            return np.clip(arr, 0, 1).astype(np.float32)
        im = im.convert("RGB")
        return np.asarray(im, dtype=np.float32) / 255.0


def save_image(path: str | Path, img: np.ndarray, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(img)).save(path, quality=quality)


def to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def to_float(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)


def resize_long_side(img: np.ndarray, long_side: int | None,
                     allow_upscale: bool = False) -> np.ndarray:
    """Resize so the longer side equals `long_side` (area interpolation when shrinking)."""
    if long_side is None:
        return img
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    if scale == 1.0 or (scale > 1.0 and not allow_upscale):
        return img
    new = (max(1, round(w * scale)), max(1, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    out = cv2.resize(img, new, interpolation=interp)
    return np.clip(out, 0, 1).astype(np.float32) if img.dtype != np.uint8 else out


def find_image(folder: str | Path, stem: str) -> Path | None:
    """Find `<stem>.<ext>` in a folder (case-insensitive extension)."""
    folder = Path(folder)
    for p in sorted(folder.iterdir()) if folder.exists() else []:
        if p.stem == stem and p.suffix.lower() in IMAGE_EXTS:
            return p
    return None


def rgb_to_luma(img: np.ndarray) -> np.ndarray:
    """Rec. 709 luma of an RGB image in [0, 1]."""
    return (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)
