"""Seeding helpers. Every script calls `seed_everything(cfg['seed'])`."""
from __future__ import annotations

import hashlib
import random

import numpy as np


def seed_everything(seed: int, deterministic_torch: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # pragma: no cover
        pass


def stable_seed(*parts: object, base_seed: int = 0) -> int:
    """Deterministic 32-bit seed from arbitrary parts (independent of call order)."""
    h = hashlib.sha256(("|".join(map(str, parts)) + f"|{base_seed}").encode()).hexdigest()
    return int(h[:8], 16)


def rng_for(*parts: object, base_seed: int = 0) -> np.random.Generator:
    """Per-item RNG, e.g. rng_for(scene_id, 'eq6', level, base_seed=cfg['seed'])."""
    return np.random.default_rng(stable_seed(*parts, base_seed=base_seed))
