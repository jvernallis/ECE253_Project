"""Conditions: the degraded versions of one item that every method is run on.

Synthetic items get the configured degradations (clean, ImageNet-C, Eq. 5, Eq. 6,
composite), each seeded from the item's image_id so every run sees the same images.
A real capture is a single condition, compared with its reference when one is aligned.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

from src.common.io import load_image, resize_long_side
from src.common.metrics import psnr, ssim
from src.common.seeding import rng_for, stable_seed
from src.degrade.blur import linear_motion_psf, motion_blur
from src.degrade.imagenet_c import imagecorruptions_version, imagenet_c_motion_blur
from src.degrade.lowlight import low_light

from .items import Item


@dataclass
class Condition:
    name: str                         # e.g. "eq5_L15", "imagenet_c_s3", "real_lv2"
    ctype: str                        # clean | imagenet_c | eq5 | eq6 | composite | real
    severity: int
    severity_value: float
    image: np.ndarray
    ref: np.ndarray | None            # aligned reference for PSNR/SSIM (None if unavailable)
    true_psf: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


def resolve_conditions(cfg: dict) -> list[dict]:
    """Expand `{use: eq6, ...overrides}` entries from cfg['degradations']
    (configs/degradations.yaml), so severity grids live in one place."""
    out = []
    for c in cfg.get("conditions", []):
        if "use" in c:
            base = copy.deepcopy(cfg["degradations"][c["use"]])
            base.update({k: v for k, v in c.items() if k != "use"})
            out.append(base)
        else:
            out.append(c)
    return out


def synthetic_conditions(clean: np.ndarray, item: Item, specs: list[dict], seed: int) -> Iterator[Condition]:
    """Every degraded version of `clean` described by `specs` (from resolve_conditions)."""
    for spec in specs:
        t = spec["type"]
        if t == "clean":
            yield Condition("clean", "clean", 0, 0.0, clean, clean)
        elif t == "imagenet_c":
            for s in spec["severities"]:
                img = imagenet_c_motion_blur(clean, s, stable_seed(item.image_id, "inc", s, base_seed=seed))
                yield Condition(f"imagenet_c_s{s}", "imagenet_c", s, float(s), img, clean,
                                extra={"imagecorruptions": imagecorruptions_version()})
        elif t == "eq5":
            for i, L in enumerate(spec["lengths"], start=1):
                rng = rng_for(item.image_id, "eq5", L, base_seed=seed)
                th = float(rng.uniform(0, 180)) if spec.get("angle", "random") == "random" else float(spec["angle"])
                img = motion_blur(clean, L, th, spec.get("noise_sigma", 0.0), rng)
                yield Condition(f"eq5_L{L}", "eq5", i, float(L), img, clean, linear_motion_psf(L, th),
                                {"true_L": L, "true_theta": th, "blur_noise_sigma": spec.get("noise_sigma", 0.0)})
        elif t == "eq6":
            Q = spec["Q"]
            for i, lvl in enumerate(spec["levels"], start=1):
                rng = rng_for(item.image_id, "eq6", i, base_seed=seed)
                img = low_light(clean, lvl["kappa"], lvl["gamma"], lvl["sigma"], Q, rng)
                yield Condition(f"eq6_l{i}", "eq6", i, float(lvl["kappa"]), img, clean,
                                extra={"kappa": lvl["kappa"], "gamma": lvl["gamma"], "sigma": lvl["sigma"], "Q": Q})
        elif t == "composite":
            Q = spec["Q"]
            for i, combo in enumerate(spec["combos"], start=1):
                rng = rng_for(item.image_id, "comp", i, base_seed=seed)
                th = float(rng.uniform(0, 180))
                L = combo["L"]
                blurred = motion_blur(clean, L, th, 0.0, rng)
                img = low_light(blurred, combo["kappa"], combo["gamma"], combo["sigma"], Q, rng)
                yield Condition(f"composite_c{i}", "composite", i, float(i), img, clean, linear_motion_psf(L, th),
                                {"true_L": L, "true_theta": th, "kappa": combo["kappa"], "gamma": combo["gamma"],
                                 "sigma": combo["sigma"], "Q": Q})
        else:
            raise ValueError(f"unknown condition type {t}")


def real_condition(item: Item, img: np.ndarray, cfg: dict, reg: pd.DataFrame | None) -> Condition:
    """A real capture as one condition. Its reference: the tripod `ref` for low light (assumed
    aligned), or {ref, homography} for a hand-held blur capture that passed registration."""
    ref = None
    if item.ref_path is not None:
        r = resize_long_side(load_image(item.ref_path), cfg.get("working_long_side"))
        if item.level == "ref" or item.artifact == "lowlight":
            ref = r if r.shape == img.shape else None      # tripod: assumed pixel-aligned
        elif reg is not None:
            row = reg[(reg["scene_id"] == item.scene_id) & (reg["level"] == item.level) & (reg["passed"] == 1)]
            if len(row):
                H = np.array([float(v) for v in str(row.iloc[0]["H"]).split(";")]).reshape(3, 3)
                ref = {"ref": r, "H": H}                   # restored output gets warped to ref
    sev = 0 if item.level == "ref" else int(item.level[2:])
    return Condition(f"real_{item.level}", "clean" if item.level == "ref" else "real", sev, float(sev),
                     img, ref, extra={f"meta_{k}": v for k, v in item.meta.items()
                                      if isinstance(v, (int, float, str, bool))})


def quality(ref, out: np.ndarray) -> tuple[float, float]:
    """(PSNR, SSIM) of a restored image against the condition's reference; NaN when there is
    no aligned reference. A registered real pair is warped to the reference first."""
    if ref is None:
        return float("nan"), float("nan")
    if isinstance(ref, dict):                              # registered real blur pair
        from src.common.registration import warp_to_ref
        out = warp_to_ref(out, ref["H"], ref["ref"].shape[:2])
        ref = ref["ref"]
    if ref.shape != out.shape:
        return float("nan"), float("nan")
    return psnr(ref, out), ssim(ref, out)
