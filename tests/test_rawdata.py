"""Phase 8: real-data tooling on a fake scene tree (temp dir only)."""
import csv
import json

import numpy as np
import pytest
from conftest import load_script
from fake_data import build_fake_imagenet, build_fake_tree, known_warp

from src.common.classes import ClassInfo, load_classes
from src.common.imagenet_subset import list_subset, prepare_subset
from src.common.io import load_image
from src.common.rawdata import check_tree, discover_scenes
from src.common.registration import register_pair, warp_to_ref
from src.common.splits import read_splits
from src.degrade.blur import motion_blur


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    return build_fake_tree(tmp_path_factory.mktemp("raw"))


def test_discover_and_check_clean_tree(tree):
    scenes = discover_scenes(tree, "blur")
    assert len(scenes) == 10 and all(s.ref and len(s.levels) == 3 for s in scenes)
    assert scenes[0].scene_id.startswith("blur/banana/")
    rep = check_tree(tree)
    assert rep["problems"] == []
    assert rep["n_scenes"] == {"blur": 10, "lowlight": 10, "composite": 10}
    assert rep["counts"]["blur"]["banana"] == 5


def test_check_detects_problems(tmp_path):
    root = build_fake_tree(tmp_path, classes=("banana",), n_scenes=2, artifacts=("blur",))
    (root / "blur" / "banana" / "s01" / "lv2.jpg").unlink()
    (root / "blur" / "banana" / "s02" / "meta.json").write_text(json.dumps({"device": "x"}))
    (root / "blur" / "bananas").mkdir()
    rep = check_tree(root, artifacts=("blur",))
    text = "\n".join(rep["problems"])
    assert "s01: missing lv2" in text and "meta.json missing keys" in text and "bananas" in text
    assert any("2 scenes (target 5)" in w for w in rep["warnings"])


def test_check_raw_data_script(tree, capsys):
    mod = load_script("experiments/check_raw_data.py")
    assert mod.main(["--root", str(tree)]) == 0
    out = capsys.readouterr().out
    assert "[blur] 10 scenes in 2 classes" in out
    assert mod.main(["--root", str(tree / "nope")]) == 1


def test_make_splits_from_folders(tree, tmp_path):
    mod = load_script("experiments/make_splits.py")
    out = tmp_path / "splits"
    assert mod.main(["--artifact", "blur", "--root", str(tree), "--out", str(out)]) == 0
    sp = read_splits(out, prefix="blur_")
    assert [len(sp[k]) for k in ("adapt", "val", "test")] == [6, 2, 2]
    assert mod.main(["--artifact", "blur", "--root", str(tree), "--out", str(out)]) == 1  # no overwrite


def test_registration_recovers_known_warp(sharp_rgb):
    ref = sharp_rgb
    warped, H_true = known_warp(ref, 6.0, -4.0, 1.5)
    blurred = motion_blur(warped, 9, 30, 0.005, np.random.default_rng(0))
    r = register_pair(blurred, ref)
    assert r.success and r.residual < 0.05
    h, w = ref.shape[:2]
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float).T
    p_true = H_true @ corners
    p_est = r.H @ corners
    err = np.abs(p_true[:2] / p_true[2] - p_est[:2] / p_est[2]).max()
    assert err < 1.5
    aligned = warp_to_ref(blurred, r.H, ref.shape[:2])
    assert np.abs(aligned - motion_blur(ref, 9, 30))[20:-20, 20:-20].mean() < 0.03


def test_registration_flags_wrong_pair(sharp_rgb, cat_rgb):
    import cv2
    other = cv2.resize(cat_rgb, (sharp_rgb.shape[1], sharp_rgb.shape[0]))
    r = register_pair(other, sharp_rgb)
    assert r.residual > 0.3


def test_register_blur_pairs_script(tree, tmp_path):
    mk = load_script("experiments/make_splits.py")
    split_dir = tmp_path / "splits"
    mk.main(["--artifact", "blur", "--root", str(tree), "--out", str(split_dir)])
    cfg_path = tmp_path / "cfg.yaml"
    out_csv = tmp_path / "reg.csv"
    cfg_path.write_text(
        f"seed: 1\nworking_long_side: 1024\npaths: {{raw: {tree}, splits: {split_dir}}}\n"
        f"registration: {{max_residual: 0.1, max_side: 512, smooth_sigma: 1.5, output_csv: {out_csv}}}\n")
    mod = load_script("experiments/register_blur_pairs.py")
    assert mod.main(["--config", str(cfg_path)]) == 0
    rows = list(csv.DictReader(open(out_csv)))
    assert len(rows) == 30 and {r["split"] for r in rows} == {"adapt", "val", "test"}
    assert sum(int(r["passed"]) for r in rows) >= 27
    assert (tmp_path / "reg.meta.json").exists()
    from src.common.config import load_config
    from src.common.rawdata import load_registered_pairs
    pairs = load_registered_pairs(load_config(cfg_path), split="adapt")
    assert len(pairs) >= 15 and pairs[0][0].shape == pairs[0][1].shape


def test_prepare_imagenet_subset_wnid_layout(tmp_path):
    classes = [ClassInfo("banana", 2, "banana"), ClassInfo("laptop", 0, "laptop")]
    val = tmp_path / "val"
    wnids = ["n001", "n002", "n003"]
    for i, w in enumerate(wnids):
        build_fake_imagenet(tmp_path / "tmpsrc" / w, ("x",), n_per_class=3)
        (val / w).mkdir(parents=True)
        for p in (tmp_path / "tmpsrc" / w / "x").iterdir():
            p.rename(val / w / f"{w}_{p.name}")
    mapping = tmp_path / "LOC_synset_mapping.txt"
    mapping.write_text("\n".join(f"{w} name{i}" for i, w in enumerate(wnids)))
    out = tmp_path / "subset"
    counts = prepare_subset(val, out, classes, synset_mapping=mapping)
    assert counts == {"banana": 3, "laptop": 3}
    assert all(p.name.startswith("n003") for p in (out / "banana").iterdir())  # index 2 -> n003
    items = list_subset(out, classes)
    assert len(items) == 6 and {i.label for i in items} == {0, 2}


def test_prepare_imagenet_subset_kaggle_layout(tmp_path):
    classes = [ClassInfo("banana", 1, "banana")]
    flat = tmp_path / "val"
    build_fake_imagenet(tmp_path / "src", ("a",), n_per_class=4)
    flat.mkdir()
    ids = []
    for p in sorted((tmp_path / "src" / "a").iterdir()):
        p.rename(flat / p.name)
        ids.append(p.stem)
    (tmp_path / "map.txt").write_text("n0 zero\nn1 one\n")
    with open(tmp_path / "sol.csv", "w") as f:
        f.write("ImageId,PredictionString\n")
        for i, s in enumerate(ids):
            f.write(f"{s},{'n1' if i % 2 == 0 else 'n0'} 1 2 3 4\n")
    counts = prepare_subset(flat, tmp_path / "out", classes, tmp_path / "map.txt", tmp_path / "sol.csv")
    assert counts == {"banana": 2}


def test_prepare_imagenet_subset_index_layout(tmp_path):
    classes = [ClassInfo("banana", 2, "banana"), ClassInfo("laptop", 0, "laptop")]
    val = tmp_path / "val"
    for i in (0, 2):  # a partial extraction: folder 00001 is absent
        build_fake_imagenet(tmp_path / "tmpsrc" / str(i), ("x",), n_per_class=2)
        (val / f"{i:05d}").mkdir(parents=True)
        for p in (tmp_path / "tmpsrc" / str(i) / "x").iterdir():
            p.rename(val / f"{i:05d}" / f"c{i}_{p.name}")
    counts = prepare_subset(val, tmp_path / "out", classes)
    assert counts == {"banana": 2, "laptop": 2}
    assert all(p.name.startswith("c2_") for p in (tmp_path / "out" / "banana").iterdir())


def test_fake_tree_images_load(tree):
    s = discover_scenes(tree, "lowlight")[0]
    ref, lv3 = load_image(s.ref), load_image(s.levels["lv3"])
    assert lv3.mean() < 0.5 * ref.mean()
    assert json.loads((s.path / "meta.json").read_text())["synthetic"] is True


def test_real_class_list_folders_unique():
    folders = [c.folder for c in load_classes()]
    assert len(set(folders)) == 30
