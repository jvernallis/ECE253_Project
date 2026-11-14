"""Classification and restoration metrics, plus scene-level bootstrap CIs."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ---------------------------------------------------------------- classification
def topk_correct(probs: np.ndarray, labels: Sequence[int], k: int) -> np.ndarray:
    """Boolean array: is the true label among the top-k predictions?"""
    labels = np.asarray(labels)
    topk = np.argpartition(-probs, kth=min(k, probs.shape[1] - 1), axis=1)[:, :k]
    return (topk == labels[:, None]).any(axis=1)


def prob_true(probs: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    labels = np.asarray(labels)
    return probs[np.arange(len(labels)), labels]


def entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy (nats) of each softmax row."""
    p = np.clip(probs, eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def classification_rows(probs: np.ndarray, labels: Sequence[int]) -> dict[str, np.ndarray]:
    """Per-image classification columns used in every results CSV."""
    return {
        "pred_top1": probs.argmax(axis=1),
        "correct_top1": topk_correct(probs, labels, 1).astype(int),
        "correct_top5": topk_correct(probs, labels, 5).astype(int),
        "prob_true": prob_true(probs, labels).astype(float),
        "entropy": entropy(probs).astype(float),
    }


# ------------------------------------------------------------------ restoration
PSNR_CAP_DB = 100.0


def psnr(ref: np.ndarray, img: np.ndarray) -> float:
    """PSNR in dB for images in [0, 1], capped at 100 dB (identical images)."""
    mse = float(np.mean((ref.astype(np.float64) - np.clip(img, 0, 1).astype(np.float64)) ** 2))
    if mse <= 10 ** (-PSNR_CAP_DB / 10):
        return PSNR_CAP_DB
    return float(peak_signal_noise_ratio(ref.astype(np.float64), np.clip(img, 0, 1).astype(np.float64),
                                         data_range=1.0))


def ssim(ref: np.ndarray, img: np.ndarray) -> float:
    ch = -1 if ref.ndim == 3 else None
    return float(structural_similarity(ref.astype(np.float64), np.clip(img, 0, 1).astype(np.float64),
                                       data_range=1.0, channel_axis=ch))


# -------------------------------------------------------------------- bootstrap
def bootstrap_ci(values: Sequence[float], scenes: Sequence[str], n_boot: int = 2000,
                 ci: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Mean over images with a percentile CI from resampling SCENES with replacement.

    Each bootstrap replicate draws scenes, then pools all images of the drawn
    scenes (ratio of sums), so scenes with several images keep their weight."""
    v = np.asarray(values, dtype=float)
    s = np.asarray(scenes)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    uniq, inv = np.unique(s, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    alpha = (1 - ci) / 2
    return float(v.mean()), float(np.quantile(boot, alpha)), float(np.quantile(boot, 1 - alpha))


def summarize(df: pd.DataFrame, group_cols: list[str], metrics: Sequence[str] = (
        "correct_top1", "correct_top5", "prob_true"), scene_col: str = "scene_id",
        n_boot: int = 2000, ci: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """Mean, std, n and scene-bootstrap CI for each metric within each group."""
    rows = []
    for key, g in df.groupby(group_cols, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        row["n_images"] = len(g)
        row["n_scenes"] = g[scene_col].nunique()
        for m in metrics:
            if m not in g or g[m].isna().all():
                continue
            vals = g[m].dropna()
            mean, lo, hi = bootstrap_ci(vals.values, g.loc[vals.index, scene_col].values,
                                        n_boot, ci, seed)
            row[f"{m}_mean"] = mean
            row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{m}_ci_lo"] = lo
            row[f"{m}_ci_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)
