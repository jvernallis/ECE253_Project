import numpy as np
import pandas as pd

from src.common.metrics import (bootstrap_ci, classification_rows, entropy, prob_true, psnr,
                                ssim, summarize, topk_correct)
from src.common.splits import (check_disjoint, make_scene_splits, read_splits, scene_to_split,
                               write_splits)


def test_topk_and_prob_true():
    probs = np.array([[0.1, 0.6, 0.3], [0.5, 0.2, 0.3]])
    labels = [2, 0]
    assert topk_correct(probs, labels, 1).tolist() == [False, True]
    assert topk_correct(probs, labels, 2).tolist() == [True, True]
    assert np.allclose(prob_true(probs, labels), [0.3, 0.5])
    rows = classification_rows(probs, labels)
    assert rows["correct_top1"].tolist() == [0, 1]


def test_entropy_bounds():
    assert abs(entropy(np.full((1, 4), 0.25))[0] - np.log(4)) < 1e-9
    assert entropy(np.array([[1.0, 0, 0]]))[0] < 1e-6


def test_psnr_ssim(sharp_rgb):
    assert psnr(sharp_rgb, sharp_rgb) == 100.0  # capped for identical images
    noisy = np.clip(sharp_rgb + 0.05 * np.random.default_rng(0).normal(size=sharp_rgb.shape), 0, 1)
    assert 20 < psnr(sharp_rgb, noisy) < 30
    assert ssim(sharp_rgb, sharp_rgb) > 0.999 > ssim(sharp_rgb, noisy)


def test_bootstrap_resamples_scenes():
    # two scenes: one all-correct with many images, one all-wrong with one image
    vals = [1] * 9 + [0]
    scenes = ["a"] * 9 + ["b"]
    mean, lo, hi = bootstrap_ci(vals, scenes, n_boot=4000, seed=0)
    assert mean == 0.9
    # scene-level resampling can draw "b" twice -> pooled accuracy 0/2 = 0
    assert lo == 0.0 and hi == 1.0


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(0)
    vals = rng.random(300) < 0.7
    scenes = np.repeat(np.arange(100), 3).astype(str)
    mean, lo, hi = bootstrap_ci(vals, scenes)
    assert lo < mean < hi and hi - lo < 0.25


def test_summarize():
    df = pd.DataFrame({"method": ["a"] * 4 + ["b"] * 4, "scene_id": list("wxyz") * 2,
                       "correct_top1": [1, 1, 0, 1, 0, 0, 1, 0], "correct_top5": 1, "prob_true": 0.5})
    s = summarize(df, ["method"], n_boot=200)
    assert s.set_index("method").loc["a", "correct_top1_mean"] == 0.75
    assert {"correct_top1_ci_lo", "n_scenes"} <= set(s.columns)


def test_scene_splits_stratified_and_disjoint(tmp_path):
    s2c = {f"{c}/s{i}": c for c in ["banana", "laptop", "sock"] for i in range(5)}
    sp = make_scene_splits(s2c, seed=1)
    assert [len(sp[k]) for k in ("adapt", "val", "test")] == [9, 3, 3]
    for c in ["banana", "laptop", "sock"]:
        assert sum(sid.startswith(c) for sid in sp["val"]) == 1
    check_disjoint(sp)
    assert make_scene_splits(s2c, seed=1) == sp
    write_splits(sp, tmp_path, prefix="blur_")
    assert read_splits(tmp_path, prefix="blur_") == sp
    assert set(scene_to_split(sp)) == set(s2c)


def test_imagenet_style_50_per_class():
    s2c = {f"img{c}_{i}": str(c) for c in range(3) for i in range(50)}
    sp = make_scene_splits(s2c)
    assert [len(sp[k]) for k in ("adapt", "val", "test")] == [90, 30, 30]


def test_thin_scenes_spreads_and_keeps_whole_scenes():
    from pathlib import Path as _P
    from src.common.experiment import Item, thin_scenes
    items = [Item(f"s{k:02d}", "val", f"c{k}", k, "blur", "real", _P("x"), _P("x"), lv)
             for k in range(30) for lv in ("ref", "lv1")]
    out = thin_scenes(items, 10)
    kept = list(dict.fromkeys(i.scene_id for i in out))
    assert len(kept) == 10 and kept[0] == "s00" and kept[-1] == "s29" and len(out) == 20
    assert thin_scenes(items, None) == items and thin_scenes(items, 99) == items
