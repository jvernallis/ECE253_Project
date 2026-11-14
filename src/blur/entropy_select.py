"""Per-image choice of the Wiener constant K or the RL iteration count.

Our modification (proposal Sec. 5.2): pick the candidate that MINIMIZES the
frozen classifier's prediction entropy (label-free). For comparison, the
PSNR-chosen variant picks the candidate with the highest PSNR against a
reference (only possible on synthetic or registered pairs).

Guards against degenerate low-entropy outputs (a classifier can be very
confident on an artifact-ridden image):
 - `at_edge`: the chosen value lies at the end of the grid. Experiments report
   how often this happens; frequent edge choices mean the grid is too narrow or
   the criterion is drifting to an extreme.
 - clipping guard: candidates whose fraction of clipped pixels (0 or 1) exceeds
   `max_clip_frac` (heavy ringing / noise blow-up) are excluded, unless all are.
 - optional `include_identity`: the unrestored input competes as a candidate, so
   the selector can decline to deconvolve.
The classifier used for selection is configurable; by default it is the primary
classifier (ResNet-50), and the same restored image is then passed to every
classifier being evaluated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from src.common.metrics import entropy as _entropy
from src.common.metrics import psnr as _psnr

from .wiener_rl import richardson_lucy_path, wiener_path

IDENTITY = "identity"


@dataclass
class SelectionResult:
    method: str                      # "wiener" | "rl"
    criterion: str                   # "entropy" | "psnr" | "fixed"
    best_param: float | str
    grid: list
    scores: list[float]              # entropy (lower better) or PSNR (higher better)
    at_edge: bool
    excluded: list = field(default_factory=list)   # params removed by the clipping guard
    restored: np.ndarray | None = field(default=None, repr=False)

    def summary(self) -> dict:
        return {"sel_method": self.method, "sel_criterion": self.criterion,
                "sel_param": self.best_param, "sel_at_edge": int(self.at_edge),
                "sel_n_excluded": len(self.excluded),
                "sel_scores": ";".join(f"{s:.4f}" for s in self.scores)}


def candidates(img: np.ndarray, psf: np.ndarray, method: str, grid: Sequence[float]
               ) -> dict[float, np.ndarray]:
    if method == "wiener":
        return wiener_path(img, psf, [float(k) for k in grid])
    if method == "rl":
        return {float(k): v for k, v in richardson_lucy_path(img, psf, [int(k) for k in grid]).items()}
    raise ValueError(f"unknown method {method}")


def clip_fraction(img: np.ndarray, tol: float = 1e-4) -> float:
    return float(((img <= tol) | (img >= 1 - tol)).mean())


def _choose(params: list, scores: np.ndarray, imgs: dict, lower_is_better: bool,
            max_clip_frac: float | None, ref_clip: float) -> tuple[int, list]:
    order = np.argsort(scores if lower_is_better else -scores)
    excluded = []
    if max_clip_frac is not None:
        for i, p in enumerate(params):
            if p != IDENTITY and clip_fraction(imgs[p]) > max(max_clip_frac, ref_clip + 0.01):
                excluded.append(p)
    for i in order:
        if params[i] not in excluded:
            return int(i), excluded
    return int(order[0]), excluded


def _at_edge(params: list, best) -> bool:
    numeric = [p for p in params if p != IDENTITY]
    return best != IDENTITY and len(numeric) > 1 and best in (numeric[0], numeric[-1])


def select_by_entropy(img: np.ndarray, psf: np.ndarray, method: str, grid: Sequence[float],
                      classifier, include_identity: bool = False,
                      max_clip_frac: float | None = 0.05) -> SelectionResult:
    """Pick the candidate with the lowest prediction entropy of `classifier`
    (anything with predict_proba(list_of_images) -> (N, C))."""
    imgs: dict = candidates(img, psf, method, grid)
    params = sorted(imgs)
    if include_identity:
        imgs[IDENTITY] = img
        params = params + [IDENTITY]
    probs = classifier.predict_proba([imgs[p] for p in params])
    ent = _entropy(probs)
    i, excluded = _choose(params, ent, imgs, True, max_clip_frac, clip_fraction(img))
    best = params[i]
    return SelectionResult(method, "entropy", best, params, ent.tolist(), _at_edge(params, best),
                           excluded, imgs[best])


def select_by_psnr(img: np.ndarray, psf: np.ndarray, method: str, grid: Sequence[float],
                   ref: np.ndarray, include_identity: bool = False) -> SelectionResult:
    """Pick the candidate with the highest PSNR against the reference (oracle-style
    comparison; only valid on synthetic or registered pairs)."""
    imgs: dict = candidates(img, psf, method, grid)
    params = sorted(imgs)
    if include_identity:
        imgs[IDENTITY] = img
        params = params + [IDENTITY]
    scores = np.array([_psnr(ref, imgs[p]) for p in params])
    i, excluded = _choose(params, scores, imgs, False, None, 0.0)
    best = params[i]
    return SelectionResult(method, "psnr", best, params, scores.tolist(), _at_edge(params, best),
                           excluded, imgs[best])
