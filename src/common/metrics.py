"""Classification and restoration metrics, plus scene-level bootstrap CIs."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ---------------------------------------------------------------- classification
Label = int | Sequence[int]          # one ImageNet index, or a set of indices that all count as correct


def label_mask(labels: Sequence[Label], n_classes: int) -> np.ndarray:
    """Boolean (n, n_classes) matrix: True where a class counts as correct for that row.
    A label is a single index or a sequence of accepted indices (own photos: chair,
    clock, phone; and the secondary lenient metric)."""
    m = np.zeros((len(labels), n_classes), dtype=bool)
    for i, lab in enumerate(labels):
        m[i, np.atleast_1d(np.asarray(lab, dtype=int))] = True
    return m


def topk_correct(probs: np.ndarray, labels: Sequence[Label], k: int) -> np.ndarray:
    """Boolean array: is a correct label among the top-k predictions?"""
    topk = np.argpartition(-probs, kth=min(k, probs.shape[1] - 1), axis=1)[:, :k]
    mask = label_mask(labels, probs.shape[1])
    return mask[np.arange(len(labels))[:, None], topk].any(axis=1)


def prob_true(probs: np.ndarray, labels: Sequence[Label]) -> np.ndarray:
    """Probability of the true class (summed over the accepted set for set labels)."""
    return (probs * label_mask(labels, probs.shape[1])).sum(axis=1)


def entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy (nats) of each softmax row."""
    p = np.clip(probs, eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def classification_rows(probs: np.ndarray, labels: Sequence[Label],
                        lenient_labels: Sequence[Label] | None = None) -> dict[str, np.ndarray]:
    """Per-image classification columns used in every results CSV. With lenient_labels,
    adds the secondary `correct_top1_lenient` / `correct_top5_lenient` columns."""
    out = {
        "pred_top1": probs.argmax(axis=1),
        "correct_top1": topk_correct(probs, labels, 1).astype(int),
        "correct_top5": topk_correct(probs, labels, 5).astype(int),
        "prob_true": prob_true(probs, labels).astype(float),
        "entropy": entropy(probs).astype(float),
    }
    if lenient_labels is not None:
        out["correct_top1_lenient"] = topk_correct(probs, lenient_labels, 1).astype(int)
        out["correct_top5_lenient"] = topk_correct(probs, lenient_labels, 5).astype(int)
    return out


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
# default grouping of per-image rows for summary.csv and the by-severity tables
SUMMARY_GROUPS = ["source", "condition_type", "severity", "severity_value", "method", "classifier"]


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


# ------------------------------------------------- recovery relative to clean
def bootstrap_ratio_ci(num: Sequence[float], num_scenes: Sequence[str], den: Sequence[float],
                       den_scenes: Sequence[str], n_boot: int = 2000, ci: float = 0.95,
                       seed: int = 0) -> tuple[float, float, float]:
    """mean(num) / mean(den) with a CI from resampling scenes (the same scene draw is
    used for numerator and denominator). Used for accuracy relative to clean accuracy."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or len(den) == 0 or den.mean() == 0:
        return float("nan"), float("nan"), float("nan")
    uniq = np.unique(np.concatenate([np.asarray(num_scenes), np.asarray(den_scenes)]))
    pos = {s: i for i, s in enumerate(uniq)}
    ni = np.array([pos[s] for s in num_scenes])
    di = np.array([pos[s] for s in den_scenes])
    ns, nc = np.bincount(ni, num, len(uniq)), np.bincount(ni, minlength=len(uniq)).astype(float)
    ds, dc = np.bincount(di, den, len(uniq)), np.bincount(di, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (ns[idx].sum(1) / nc[idx].sum(1)) / (ds[idx].sum(1) / dc[idx].sum(1))
    boot = boot[np.isfinite(boot)]
    alpha = (1 - ci) / 2
    point = float(num.mean() / den.mean())
    if len(boot) == 0:
        return point, float("nan"), float("nan")
    return point, float(np.quantile(boot, alpha)), float(np.quantile(boot, 1 - alpha))


def recovery_summary(df: pd.DataFrame, group_cols: Sequence[str] = ("condition_type", "severity",
                     "severity_value", "method", "classifier"), image_col: str = "image_id",
                     scene_col: str = "scene_id", n_boot: int = 2000, ci: float = 0.95,
                     seed: int = 0) -> pd.DataFrame:
    """Accuracy measured against what the classifier could do on the CLEAN image.

    For each classifier, the clean reference is method `none` on condition `clean`.
      clean_top1             : top-1 on the clean images (same for every row of a classifier)
      top1_rel_clean         : degraded top-1 / clean top-1 (scene-bootstrap CI)
      top1_on_clean_correct  : top-1 restricted to images the classifier gets right when
                               clean, i.e. how much of what the degradation broke comes back
    Degraded conditions only (condition_type != clean)."""
    if image_col not in df:
        image_col = scene_col
    clean = df[(df["condition_type"] == "clean") & (df["method"] == "none")]
    rows = []
    deg = df[df["condition_type"] != "clean"]
    for clf, cg in clean.groupby("classifier"):
        cc = cg.drop_duplicates(image_col)
        ok = set(cc.loc[cc["correct_top1"] == 1, image_col])
        dg = deg[deg["classifier"] == clf]
        cols = [c for c in group_cols if c != "classifier" and c in dg]
        for key, g in dg.groupby(cols, dropna=False, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            row = dict(zip(cols, key))
            row["classifier"] = clf
            row["n_images"] = len(g)
            row["clean_top1"] = float(cc["correct_top1"].mean())
            r = bootstrap_ratio_ci(g["correct_top1"], g[scene_col], cc["correct_top1"], cc[scene_col],
                                   n_boot, ci, seed)
            row["top1_rel_clean"], row["top1_rel_clean_ci_lo"], row["top1_rel_clean_ci_hi"] = r
            sub = g[g[image_col].isin(ok)]
            row["n_clean_correct"] = int(sub[image_col].nunique())
            m = bootstrap_ci(sub["correct_top1"].values, sub[scene_col].values, n_boot, ci, seed)
            row["top1_on_clean_correct"], row["top1_on_clean_correct_ci_lo"], \
                row["top1_on_clean_correct_ci_hi"] = m
            rows.append(row)
    return pd.DataFrame(rows)


def paired_diff_ci(df: pd.DataFrame, method_a: str, method_b: str, metric: str = "correct_top1",
                   pair_cols: Sequence[str] = ("image_id", "condition", "classifier"),
                   scene_col: str = "scene_id", n_boot: int = 2000, ci: float = 0.95,
                   seed: int = 0) -> dict:
    """Mean of (method_a - method_b) over matched rows (same image, condition, classifier),
    with a CI from resampling scenes. Also returns how many pairs a wins / loses."""
    cols = [c for c in pair_cols if c in df]
    a = df[df["method"] == method_a].set_index(cols)
    b = df[df["method"] == method_b].set_index(cols)
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return {"n_pairs": 0, "diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "a_wins": 0, "b_wins": 0}
    d = a.loc[common, metric].to_numpy(float) - b.loc[common, metric].to_numpy(float)
    m, lo, hi = bootstrap_ci(d, a.loc[common, scene_col].to_numpy(), n_boot, ci, seed)
    return {"n_pairs": int(len(d)), "diff": m, "ci_lo": lo, "ci_hi": hi,
            "a_wins": int((d > 0).sum()), "b_wins": int((d < 0).sum())}
