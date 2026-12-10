"""Stage 3 redesign (2026-12-02): our own photos as clean inputs + synthetic degradations.

Covers the spreadsheet importer, the class mapping (accept sets / lenient neighbors),
label-set metrics, the recovery-vs-clean summary, the `own` data source in the runner
(test-only, chosen params reused, per-fold checkpoints) and CV fine-tuning smoke runs.
All outputs go to pytest temp dirs; the dummy classifier's numbers mean nothing.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import load_script
from fake_data import build_fake_xlsx
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights

from src.common.classes import check_against_categories, load_classes
from src.common.config import REPO_ROOT, load_config
from src.common.metrics import (bootstrap_ratio_ci, classification_rows, prob_true, recovery_summary,
                                topk_correct)
from src.common.own_photos import (assign_folds, import_xlsx, label_lookup, list_own, normalize_label,
                                   read_xlsx_images, scene_groups)

OWN_CLASSES = REPO_ROOT / "configs" / "own_classes.yaml"


# ------------------------------------------------------------------ class mapping
def test_own_classes_match_torchvision():
    classes = load_classes(OWN_CLASSES)
    assert len(classes) == 32
    for w in (ResNet50_Weights.IMAGENET1K_V2, ViT_B_16_Weights.IMAGENET1K_V1):
        assert check_against_categories(classes, w.meta["categories"]) == []
    label_lookup(classes)                                   # no spelling maps to two classes


def test_accept_sets_only_for_broad_labels():
    classes = {c.folder: c for c in load_classes(OWN_CLASSES)}
    assert {f for f, c in classes.items() if c.accept} == {"chair", "clock", "cell_phone"}
    assert classes["clock"].correct_set == (409, 892)
    assert 504 not in classes["cup"].correct_set and 504 in classes["cup"].lenient_set


def test_spreadsheet_spellings_resolve():
    classes = load_classes(OWN_CLASSES)
    for raw, name in [("ubrella", "umbrella"), ("streets sign ", "street sign"), ("back pack", "backpack"),
                      ("bookshelf", "bookcase"), ("Ball Point Pen", "ballpoint"), ("mug", "coffee mug"),
                      ("trash can", "ashcan"), ("chair ", "folding chair"), ("running shoes", "running shoe")]:
        assert normalize_label(raw, classes).name == name
    with pytest.raises(KeyError):
        normalize_label("giraffe", classes)


def test_committed_manifest_is_consistent():
    m = REPO_ROOT / "data" / "own_photos.csv"
    if not m.exists():
        pytest.skip("manifest not built")
    df = pd.read_csv(m)
    folders = {c.folder for c in load_classes(OWN_CLASSES)}
    assert set(df["folder"]) <= folders and df["image_id"].is_unique
    assert df.groupby("scene_id")["fold"].nunique().eq(1).all()      # scenes never split across folds
    assert set(df["fold"]) == set(range(5))


# ------------------------------------------------------------------ importer
def test_read_and_import_xlsx(tmp_path):
    labels = ["banana", "mug", "mug", "ubrella", "banana", "banana"]
    x = build_fake_xlsx(tmp_path / "d.xlsx", labels, two_cell_rows=(3,))
    ims = read_xlsx_images(x)
    assert [im.row for im in ims] == [1, 2, 3, 4, 5, 6] and [im.label_raw for im in ims] == labels
    df = import_xlsx(x, tmp_path / "raw" / "own", load_classes(OWN_CLASSES), n_folds=2, seed=0, rel_to=tmp_path)
    assert list(df["folder"]) == ["banana", "coffee_mug", "coffee_mug", "umbrella", "banana", "banana"]
    assert df.loc[1, "scene_id"] == df.loc[2, "scene_id"] == "own/coffee_mug/g002"
    assert df.loc[4, "scene_id"] == df.loc[5, "scene_id"] != df.loc[0, "scene_id"]
    assert all((tmp_path / f).exists() for f in df["file"])
    assert df.groupby("scene_id")["fold"].nunique().eq(1).all()
    df.to_csv(tmp_path / "m.csv", index=False)
    photos = list_own(tmp_path / "m.csv", load_classes(OWN_CLASSES), root=tmp_path)
    assert photos[1].label == 504 and photos[1].path.exists()


def test_unlabeled_picture_is_rejected(tmp_path):
    x = build_fake_xlsx(tmp_path / "d.xlsx", ["banana", "mug"], unlabeled_picture_row=5)
    with pytest.raises(ValueError, match="no label"):
        read_xlsx_images(x)


def test_scene_groups_and_folds():
    assert scene_groups([1, 2, 3, 5, 6], ["a", "a", "b", "b", "b"]) == \
        ["own/a/g001", "own/a/g001", "own/b/g003", "own/b/g005", "own/b/g005"]
    scenes = [f"s{i // 2}" for i in range(20)] + ["big"] * 6
    cls = [f"c{i % 3}" for i in range(20)] + ["c0"] * 6
    f1 = assign_folds(scenes, cls, 5, seed=1)
    assert f1 == assign_folds(scenes, cls, 5, seed=1)
    per_scene = {}
    for s, k in zip(scenes, f1):
        per_scene.setdefault(s, set()).add(k)
    assert all(len(v) == 1 for v in per_scene.values())
    sizes = np.bincount(f1, minlength=5)
    assert sizes.min() > 0 and sizes.max() - sizes.min() <= 6


# ------------------------------------------------------------------ metrics
def test_label_sets_in_metrics():
    p = np.full((3, 10), 0.01)
    p[0, 4] = p[1, 7] = p[2, 2] = 0.5
    p /= p.sum(1, keepdims=True)
    assert topk_correct(p, [4, 4, 4], 1).tolist() == [True, False, False]           # ints unchanged
    assert topk_correct(p, [(4,), (6, 7), (1, 3)], 1).tolist() == [True, True, False]
    assert np.allclose(prob_true(p, [(6, 7)] * 3), p[:, 6] + p[:, 7])
    rows = classification_rows(p, [(4,)] * 3, lenient_labels=[(4, 7)] * 3)
    assert rows["correct_top1"].tolist() == [1, 0, 0] and rows["correct_top1_lenient"].tolist() == [1, 1, 0]
    assert "correct_top1_lenient" not in classification_rows(p, [4, 4, 4])


def test_recovery_summary():
    rows = []
    for i in range(4):                       # images 0,1 correct when clean; 2,3 wrong
        rows.append(dict(image_id=f"i{i}", scene_id=f"s{i}", condition_type="clean", severity=0,
                         severity_value=0, method="none", classifier="c", correct_top1=int(i < 2)))
        for m, ok in (("none", 0), ("fix", int(i == 0))):
            rows.append(dict(image_id=f"i{i}", scene_id=f"s{i}", condition_type="eq5", severity=1,
                             severity_value=5, method=m, classifier="c", correct_top1=ok))
    s = recovery_summary(pd.DataFrame(rows), n_boot=200).set_index("method")
    assert s.loc["fix", "clean_top1"] == 0.5
    assert s.loc["fix", "top1_rel_clean"] == pytest.approx(0.5)
    assert s.loc["fix", "top1_on_clean_correct"] == pytest.approx(0.5)
    assert s.loc["none", "top1_on_clean_correct"] == 0.0 and s.loc["fix", "n_clean_correct"] == 2
    m, lo, hi = bootstrap_ratio_ci([1, 0, 1], ["a", "b", "c"], [1, 0, 1], ["a", "b", "c"], 200)
    assert m == 1.0 and lo == hi == 1.0


# ------------------------------------------------------------------ runner + CV
@pytest.fixture(scope="module")
def own_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("own")
    labels = ["banana", "banana", "mug", "ubrella", "ubrella", "chair", "banana", "mug", "orange", "orange"]
    x = build_fake_xlsx(root / "d.xlsx", labels)
    df = import_xlsx(x, root / "raw" / "own", load_classes(OWN_CLASSES), n_folds=2, seed=0, rel_to=root)
    df["file"] = [str(root / f) for f in df["file"]]               # absolute: list_own resolves vs repo root
    df.to_csv(root / "own_photos.csv", index=False)
    (root / "chosen_lowlight.json").write_text(json.dumps({"gamma": {"gamma": 0.6},
                                                           "msrcr_adapted": {"retinex.target_median": 0.3}}))
    return root


def own_config(root, name, keep, **over):
    cfg = load_config(f"configs/{name}_own.yaml")
    cfg.pop("_config_path", None)
    cfg["paths"]["own_manifest"] = str(root / "own_photos.csv")
    cfg["classifiers"] = {"dummy": {"seed": 0}}
    cfg["selection_classifier"] = "dummy"
    cfg["bootstrap"] = {"n_boot": 50, "ci": 0.95}
    cfg["device"] = "cpu"
    cfg["degradations"]["eq5"]["lengths"] = [5, 9]
    cfg["degradations"]["imagenet_c"]["severities"] = [1]
    cfg["degradations"]["eq6"]["levels"] = cfg["degradations"]["eq6"]["levels"][1:4:2]
    cfg["methods"] = [m for m in cfg["methods"] if m["label"] in keep]
    for m in cfg["methods"]:
        if m.get("denoiser") == "bm3d":
            m["denoiser"] = "nlmeans"
    cfg["own_cv"].update(log_dir=str(root / "cv_logs"),
                         zerodce_output=str(root / "ck" / "zerodce_fold{fold}.pth"),
                         nafnet_output=str(root / "ck" / "nafnet_fold{fold}.pth"))
    cfg.update(over)
    p = root / f"{name}_{len(list(root.glob('*.yaml')))}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(p), cfg


def test_own_cv_zerodce_then_eval(own_env, tmp_path):
    from src.lowlight.zerodce_wrapper import build_zerodce

    cv = load_script("experiments/own_cv_finetune.py")
    cfg_path, cfg = own_config(own_env, "lowlight", ["none", "gamma", "msrcr_adapted_no_denoise",
                                                     "zerodce_finetuned_cv"])
    cfg["methods"][-1]["weights_by_fold"] = cfg["own_cv"]["zerodce_output"]
    cfg["chosen_params_from"] = [str(own_env / "chosen_lowlight.json")]
    (own_env / "ll.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    photos = list_own(cfg["paths"]["own_manifest"], load_classes(OWN_CLASSES))
    for k in (0, 1):
        meta = cv.run_fold(cfg, "zerodce", photos, k, max_iters=1, model=build_zerodce(), device="cpu")
        assert set(meta["held_out_image_ids"]).isdisjoint(meta["train_image_ids"])
    mod = load_script("experiments/03_lowlight_methods.py")
    assert mod.main_for(str(own_env / "ll.yaml"), ["--config", str(own_env / "ll.yaml"), "--out", str(tmp_path)]) == 0
    out = tmp_path / "synthetic"
    df = pd.read_csv(out / "per_image.csv")
    assert set(df["source"]) == {"synthetic"} and set(df["dataset"]) == {"own_photos"}
    assert set(df["split"]) == {"test"} and df["image_id"].nunique() == 10
    ft = df[df.method == "zerodce_finetuned_cv"]
    assert len(ft) and (ft["info_fold"] == ft["fold"]).all()          # each photo -> its own fold's model
    assert "correct_top1_lenient" in df and (df["correct_top1_lenient"] >= df["correct_top1"]).all()
    assert (out / "summary_vs_clean.csv").exists()
    chosen = json.loads((out / "chosen_params.json").read_text())
    assert chosen["chosen"]["msrcr_adapted_no_denoise"]["retinex.target_median"] == 0.3   # shared from adapted
    assert df.loc[df.method == "gamma", "info_gamma"].eq(0.6).all()
    with pytest.raises(ValueError, match="test-only"):                # never tune on our photos
        mod.main_for(str(own_env / "ll.yaml"), ["--config", str(own_env / "ll.yaml"), "--mode", "tune",
                                                "--out", str(tmp_path)])


def test_own_blur_eval_and_nafnet_cv_smoke(own_env, tmp_path):
    from src.blur.nafnet_wrapper import build_nafnet

    cv = load_script("experiments/own_cv_finetune.py")
    _, cfg = own_config(own_env, "blur", [])
    cfg["own_cv"]["nafnet"] = {"crop": 64, "samples_per_epoch": 4, "batch_size": 2}
    tiny = build_nafnet({"width": 8, "enc_blk_nums": [1, 1], "middle_blk_num": 1, "dec_blk_nums": [1, 1]},
                        local=False)
    photos = list_own(cfg["paths"]["own_manifest"], load_classes(OWN_CLASSES))
    meta = cv.run_fold(cfg, "nafnet", photos, 0, max_iters=1, model=tiny, device="cpu")
    assert meta["n_iters"] == 1 and torch.load(cfg["own_cv"]["nafnet_output"].format(fold=0))["params"]

    chosen = own_env / "chosen_blur.json"
    chosen.write_text(json.dumps({"unsharp": {"amount": 1.0, "radius": 2.0}}))
    path, _ = own_config(own_env, "blur", ["none", "unsharp", "wiener_unmodified"],
                         chosen_params_from=[str(chosen)])
    mod = load_script("experiments/02_blur_methods.py")
    assert mod.main_for(path, ["--config", path, "--out", str(tmp_path)]) == 0
    df = pd.read_csv(tmp_path / "synthetic" / "per_image.csv")
    assert set(df["condition_type"]) == {"clean", "eq5", "imagenet_c"}
    assert df.loc[df.method == "unsharp", "info_amount"].eq(1.0).all()
    # degradations are seeded per photo, not per scene: two photos of one scene get different angles
    eq5 = df[(df.condition_type == "eq5") & (df.method == "none") & (df.classifier == "dummy")]
    same_scene = eq5.groupby(["scene_id", "severity"])["true_theta"].nunique()
    assert (same_scene[eq5.groupby(["scene_id", "severity"])["image_id"].nunique() > 1] > 1).all()


def test_07_own_vs_imagenet_tables(tmp_path):
    rng = np.random.default_rng(0)

    def fake(n, ds_cols):
        rows = []
        for i in range(n):
            for ct, sev, meths in (("clean", 0, ["none"]), ("eq5", 1, ["none", "unsharp", "nafnet_finetuned_cv"])):
                for m in meths:
                    r = dict(scene_id=f"s{i // 2}", condition=f"{ct}{sev}", condition_type=ct, severity=sev,
                             severity_value=5 * sev, method=m, classifier="resnet50",
                             correct_top1=int(rng.random() < 0.6))
                    r.update(ds_cols(i))
                    rows.append(r)
        return pd.DataFrame(rows)
    inet = fake(8, lambda i: {"scene_id": f"imagenet/x/{i}"})     # ImageNet: one image per scene
    inet = inet[inet.method != "nafnet_finetuned_cv"]                 # CV fine-tuning exists only for own photos
    own = fake(6, lambda i: {"image_id": f"own/x/r{i}", "correct_top1_lenient": 1})
    inet.to_csv(tmp_path / "inet.csv", index=False)
    inet[inet.method == "none"].to_csv(tmp_path / "inet_learned.csv", index=False)     # duplicate `none` rows
    own.to_csv(tmp_path / "own.csv", index=False)
    cfg = {"seed": 0, "n_boot": 50, "output_dir": str(tmp_path / "out"),
           "comparisons": {"blur": [["nafnet_finetuned_cv", "none"], ["unsharp", "none"], ["x", "none"]]},
           "artifacts": {"blur": {
        "imagenet": [str(tmp_path / "inet.csv"), str(tmp_path / "inet_learned.csv")],
        "own": [str(tmp_path / "own.csv"), str(tmp_path / "missing.csv")]}}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    mod = load_script("experiments/07_own_vs_imagenet.py")
    assert mod.main(["--config", str(tmp_path / "c.yaml")]) == 0
    t = pd.read_csv(tmp_path / "out" / "blur_own_vs_imagenet.csv")
    assert set(t["dataset"]) == {"imagenet_val30", "own_photos"}
    assert t.loc[t.dataset == "imagenet_val30", "n_rows"].eq(8).all()                  # duplicates dropped
    assert t.loc[t.dataset == "imagenet_val30", "top1_lenient"].isna().all()
    assert t.loc[(t.dataset == "own_photos") & (t.method == "none"), "delta_vs_none"].eq(0).all()
    md = (tmp_path / "out" / "blur_own_vs_imagenet.md").read_text()
    assert "not run" in md and "missing.csv" in md
    assert (tmp_path / "out" / "blur_resnet50_own_vs_imagenet.png").exists()
    pt = pd.read_csv(tmp_path / "out" / "blur_paired_differences.csv")
    assert set(pt["method_a"]) == {"nafnet_finetuned_cv", "unsharp"}          # missing method "x" skipped
    assert set(pt.loc[pt.method_a == "nafnet_finetuned_cv", "dataset"]) == {"own_photos"}
    assert "Paired differences" in md


def test_weights_by_fold_keeps_one_model(tmp_path):
    from src.common.methods import build_method
    from src.lowlight.zerodce_wrapper import build_zerodce

    for k in (0, 1):
        torch.save(build_zerodce().state_dict(), tmp_path / f"z{k}.pth")
    cache: dict = {}
    m = build_method({"label": "z", "type": "zerodce", "weights_by_fold": str(tmp_path / "z{fold}.pth")},
                     cache, "cpu")
    img = np.full((16, 16, 3), 0.2, np.float32)
    for f in (0, 1, 1, 0):
        _, info = m(img, {"fold": f})
        assert info["fold"] == f
        assert [k[1] for k in cache] == [str(tmp_path / f"z{f}.pth")]
    with pytest.raises(ValueError):
        m(img, {"fold": -1})
    with pytest.raises(FileNotFoundError):
        m(img, {"fold": 7})


def test_paired_diff_ci():
    from src.common.metrics import paired_diff_ci
    rows = []
    for i in range(6):
        for m, ok in (("a", 1), ("b", int(i % 2))):
            rows.append(dict(image_id=f"i{i}", scene_id=f"s{i // 2}", condition="c", classifier="r",
                             method=m, correct_top1=ok))
    rows.append(dict(image_id="i9", scene_id="s9", condition="c", classifier="r", method="a", correct_top1=0))
    r = paired_diff_ci(pd.DataFrame(rows), "a", "b", n_boot=200)
    assert r["n_pairs"] == 6 and r["diff"] == pytest.approx(0.5)      # unmatched row i9 ignored
    assert r["a_wins"] == 3 and r["b_wins"] == 0 and r["ci_lo"] <= 0.5 <= r["ci_hi"]
