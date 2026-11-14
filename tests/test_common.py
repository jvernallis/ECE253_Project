import json

import numpy as np
from PIL import Image

from src.common.config import config_hash, load_config
from src.common.io import load_image, resize_long_side, save_image
from src.common.runmeta import write_run_metadata
from src.common.seeding import rng_for, seed_everything, stable_seed


def test_config_include_and_override(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 1\npaths: {a: x, b: y}\n")
    (tmp_path / "exp.yaml").write_text("include: [base.yaml]\npaths: {b: z}\nfoo: 2\n")
    cfg = load_config(tmp_path / "exp.yaml")
    assert cfg["seed"] == 1 and cfg["paths"] == {"a": "x", "b": "z"} and cfg["foo"] == 2
    assert config_hash(cfg) == config_hash(dict(cfg))


def test_repo_configs_load():
    for name in ["baseline", "blur", "lowlight", "composite"]:
        cfg = load_config(f"configs/{name}.yaml")
        assert "seed" in cfg and "classifiers" in cfg


def test_seeding_reproducible():
    seed_everything(3)
    a = np.random.rand(3)
    seed_everything(3)
    assert np.allclose(a, np.random.rand(3))
    assert stable_seed("s1", "eq6", 2) == stable_seed("s1", "eq6", 2)
    assert rng_for("x", base_seed=1).random() != rng_for("x", base_seed=2).random()


def test_load_image_applies_exif_orientation(tmp_path):
    arr = np.zeros((20, 40, 3), np.uint8)
    arr[:, :20] = 255  # left half white
    im = Image.fromarray(arr)
    exif = im.getexif()
    exif[0x0112] = 6  # rotate 90 CW on display
    p = tmp_path / "rot.jpg"
    im.save(p, exif=exif, quality=100)
    out = load_image(p)
    assert out.shape == (40, 20, 3) and out.dtype == np.float32
    assert out.max() <= 1.0
    # after 90 deg CW rotation the white half is on top
    assert out[:15].mean() > 0.9 and out[-15:].mean() < 0.1


def test_load_grayscale_png_becomes_rgb(tmp_path):
    p = tmp_path / "g.png"
    Image.fromarray(np.full((8, 8), 128, np.uint8)).save(p)
    out = load_image(p)
    assert out.shape == (8, 8, 3)


def test_resize_long_side(sharp_rgb):
    out = resize_long_side(sharp_rgb, 300)
    assert max(out.shape[:2]) == 300
    assert resize_long_side(sharp_rgb, 2000) is sharp_rgb  # no upscale by default


def test_save_roundtrip(tmp_path, sharp_rgb):
    save_image(tmp_path / "a.png", sharp_rgb)
    assert np.abs(load_image(tmp_path / "a.png") - sharp_rgb).max() < 1 / 255 + 1e-6


def test_run_metadata(tmp_path):
    meta_path = write_run_metadata(tmp_path / "r.csv", {"seed": 1})
    meta = json.loads(meta_path.read_text())
    assert meta["packages"]["torch"] != "not installed"
    assert "commit" in meta["git"] and meta["config"]["seed"] == 1
