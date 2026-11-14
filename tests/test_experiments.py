"""Phase 9: every experiment script runs end to end on fixture configs.

All outputs go to pytest temp dirs (never results/ or reports/); the dummy
classifier is a deterministic test stand-in, so the numbers mean nothing.
"""
import json

import pandas as pd
import pytest
import yaml
from conftest import load_script
from fake_data import build_fake_imagenet, build_fake_tree

from src.common.config import load_config
from src.common.imagenet_subset import list_subset
from src.common.classes import load_classes
from src.common.splits import make_scene_splits, write_splits
from src.blur.nafnet_wrapper import nafnet_weights_available
from src.lowlight.zerodce_wrapper import zerodce_weights_available

REQUIRED_COLS = {"scene_id", "split", "artifact", "severity", "source", "method", "classifier",
                 "correct_top1", "correct_top5", "prob_true"}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("exp")
    inet = build_fake_imagenet(root / "imagenet_val30", ("banana", "laptop"), n_per_class=5)
    raw = build_fake_tree(root / "raw", ("banana", "laptop"), n_scenes=5)
    splits = root / "splits"
    s2c = {im.scene_id: im.class_folder for im in list_subset(inet, load_classes())}
    write_splits(make_scene_splits(s2c, seed=0), splits, prefix="imagenet_")
    mk = load_script("experiments/make_splits.py")
    for art in ("blur", "lowlight", "composite"):
        assert mk.main(["--artifact", art, "--root", str(raw), "--out", str(splits)]) == 0
    return {"root": root, "inet": inet, "raw": raw, "splits": splits}


def fixture_config(env, name: str, methods_keep: list[str] | None = None, **over) -> str:
    cfg = load_config(f"configs/{name}.yaml")
    cfg.pop("_config_path", None)
    cfg["paths"].update(imagenet_subset=str(env["inet"]), raw=str(env["raw"]), splits=str(env["splits"]))
    cfg["classes_file"] = "configs/classes.yaml"
    cfg["classifiers"] = {"dummy": {"seed": 0}}
    cfg["selection_classifier"] = "dummy"
    cfg["bootstrap"] = {"n_boot": 50, "ci": 0.95}
    cfg["device"] = "cpu"
    cfg["degradations"]["eq5"]["lengths"] = [5, 9]
    cfg["degradations"]["imagenet_c"]["severities"] = [1, 3]
    cfg["degradations"]["eq6"]["levels"] = cfg["degradations"]["eq6"]["levels"][1:4:2]
    cfg["degradations"]["composite"]["combos"] = cfg["degradations"]["composite"]["combos"][:2]
    cfg.setdefault("methods", [])
    if methods_keep is not None:
        cfg["methods"] = [m for m in cfg["methods"] if m["label"] in methods_keep]
    for m in cfg["methods"]:  # fast denoiser for tests
        for sub in (m, m.get("enhance", {})):
            if sub.get("denoiser") == "bm3d":
                sub["denoiser"] = "nlmeans"
    cfg["tune"] = {k: v for k, v in (cfg.get("tune") or {}).items()
                   if k in {m["label"] for m in cfg["methods"]}}
    cfg.update(over)
    path = env["root"] / f"{name}_{len(list(env['root'].glob('*.yaml')))}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(path)


def _check_outputs(out_dir, source, splits=("test",)):
    df = pd.read_csv(out_dir / "per_image.csv")
    assert REQUIRED_COLS <= set(df.columns)
    assert set(df["source"]) == {source}
    assert set(df["split"]) <= set(splits)
    assert (out_dir / "per_image.meta.json").exists() and (out_dir / "summary.csv").exists()
    meta = json.loads((out_dir / "per_image.meta.json").read_text())
    assert "packages" in meta and "config_hash" in meta
    assert list(out_dir.glob("*_acc_vs_severity.png"))
    return df


def test_01_baseline(env, tmp_path):
    mod = load_script("experiments/01_baseline_synthetic.py")
    cfg = fixture_config(env, "baseline")
    assert mod.main_for(cfg, ["--config", cfg, "--out", str(tmp_path)]) == 0
    df = _check_outputs(tmp_path / "synthetic", "synthetic", ("adapt", "val", "test"))
    assert set(df["condition_type"]) == {"clean", "imagenet_c", "eq5", "eq6"}
    assert df["scene_id"].nunique() == 10 and set(df["method"]) == {"none"}
    assert df.loc[df.condition_type == "eq6", "Q"].eq(2000).all()           # Q logged per row
    assert df.loc[df.condition_type == "eq5", "true_L"].isin([5, 9]).all()


def test_02_blur_synthetic_tune_then_eval(env, tmp_path):
    keep = ["none", "unsharp", "wiener_unmodified", "rl_adapted", "wiener_adapted", "wiener_psnr_select",
            "wiener_oracle_psf_entropy"] + (["nafnet_released"] if nafnet_weights_available() else [])
    cfg = fixture_config(env, "blur", keep)
    mod = load_script("experiments/02_blur_methods.py")
    assert mod.main_for(cfg, ["--config", cfg, "--mode", "all", "--out", str(tmp_path)]) == 0
    out = tmp_path / "synthetic"
    tune_df = pd.read_csv(out / "tune_val.csv")
    assert set(tune_df["split"]) == {"val"}                                   # tuning never sees test
    chosen = json.loads((out / "chosen_params.json").read_text())
    assert set(chosen) == {"unsharp", "wiener_unmodified"}
    df = _check_outputs(out, "synthetic")
    assert set(keep) <= set(df["method"])
    assert df.loc[df.method == "wiener_oracle_psf_entropy", "condition_type"].eq("eq5").all()
    assert df.loc[df.method == "wiener_adapted", "info_sel_at_edge"].isin([0, 1]).all()
    assert df["psnr"].notna().any()


def test_02_blur_real(env, tmp_path):
    cfg = fixture_config(env, "blur", ["none", "unsharp", "wiener_adapted", "wiener_psnr_select"],
                         tune={})
    mod = load_script("experiments/02_blur_methods.py")
    assert mod.main_for(cfg, ["--config", cfg, "--source", "raw", "--out", str(tmp_path)]) == 0
    df = _check_outputs(tmp_path / "real", "real")
    assert set(df["level"]) == {"ref", "lv1", "lv2", "lv3"}
    # without registration only the ref level has an aligned reference for PSNR selection
    assert set(df.loc[df.method == "wiener_psnr_select", "level"]) == {"ref"}
    assert df.loc[df.level != "ref", "psnr"].isna().all()
    assert df["meta_device"].eq("fake").all()


def test_03_lowlight_synthetic_and_real(env, tmp_path):
    keep = ["none", "histeq", "gamma", "msrcr_unmodified", "msrcr_adapted", "msrcr_adapted_enhance_first"] + \
        (["zerodce_released"] if zerodce_weights_available() else [])
    cfg = fixture_config(env, "lowlight", keep)
    mod = load_script("experiments/03_lowlight_methods.py")
    assert mod.main_for(cfg, ["--config", cfg, "--mode", "all", "--out", str(tmp_path)]) == 0
    df = _check_outputs(tmp_path / "synthetic", "synthetic")
    assert set(keep) <= set(df["method"])
    chosen = json.loads((tmp_path / "synthetic" / "chosen_params.json").read_text())
    assert "retinex.target_median" in chosen["msrcr_adapted"]
    assert mod.main_for(cfg, ["--config", cfg, "--source", "raw", "--out", str(tmp_path)]) == 0
    real = _check_outputs(tmp_path / "real", "real")
    assert real["psnr"].notna().all()            # tripod low-light pairs are aligned with ref


def test_04_composite(env, tmp_path):
    keep = ["none", "conv_A_enhance_then_deblur", "conv_B_deblur_then_enhance", "conv_A_gated"]
    if nafnet_weights_available() and zerodce_weights_available():
        keep.append("learned_A_zerodce_then_nafnet")
    cfg = fixture_config(env, "composite", keep)
    mod = load_script("experiments/04_composite.py")
    assert mod.main_for(cfg, ["--config", cfg, "--mode", "all", "--out", str(tmp_path)]) == 0
    df = _check_outputs(tmp_path / "synthetic", "synthetic")
    assert set(keep) <= set(df["method"])
    a = df[df.method == "conv_A_enhance_then_deblur"]
    assert a["info_order"].eq("enhance_then_deblur").all()
    assert df.loc[df.method == "conv_A_gated", "info_ran_deblur"].isin([0, 1]).all()
    assert mod.main_for(cfg, ["--config", cfg, "--source", "raw", "--out", str(tmp_path)]) == 0
    _check_outputs(tmp_path / "real", "real")


def test_classifier_finetune_baseline_smoke(env, tmp_path):
    cfg = load_config(fixture_config(env, "classifier_finetune"))
    cfg["classifier_finetune"].update(arch="resnet18", pretrained=False, epochs=1, batch_size=2,
                                      max_iters=2, checkpoint_dir=str(tmp_path / "ckpt"))
    cfg["working_long_side"] = 128
    mod = load_script("experiments/classifier_finetune/finetune_classifier.py")
    df = mod.run(cfg, "blur", tmp_path / "cft")
    assert set(df["method"]) == {"classifier_finetune"} and set(df["classifier"]) == {"resnet18_ft_blur"}
    assert set(df["split"]) == {"test"}
    assert (tmp_path / "ckpt" / "classifier_resnet18_ft_blur.pth").exists()
    assert (tmp_path / "cft" / "blur" / "synthetic" / "per_image.meta.json").exists()


def test_05_report_tables_from_fixture_csv(tmp_path):
    rows = []
    for method in ["none", "unsharp", "wiener_adapted"]:
        for i in range(12):
            for clf in ["resnet50", "vit_b_16"]:
                rows.append({"scene_id": f"imagenet/banana/{i}", "split": "test", "artifact": "blur",
                             "source": "synthetic", "condition_type": "eq5", "severity": 1, "severity_value": 5,
                             "method": method, "classifier": clf, "correct_top1": int((i + len(method)) % 3 == 0),
                             "correct_top5": 1, "prob_true": 0.4, "psnr": 25.0, "ssim": 0.8})
    res = tmp_path / "results" / "02_blur" / "synthetic"
    res.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(res / "per_image.csv", index=False)
    mod = load_script("experiments/05_make_report_tables.py")
    out = tmp_path / "tables"
    assert mod.main(["--results", str(tmp_path / "results"), "--out", str(out), "--n-boot", "100"]) == 0
    md = (out / "blur_comparison.md").read_text()
    assert "not run" in md                        # e.g. NAFNet rows without results
    assert "No preprocessing" in md and "+" in md or "-" in md
    t = pd.read_csv(out / "blur_comparison.csv")
    ok = t[t["status"] == "ok"]
    assert set(ok["method"]) == {"none", "unsharp", "wiener_adapted"}
    assert ok.loc[ok.method == "none", "delta_top1_vs_none"].abs().max() < 1e-12
    assert "not run" in (out / "lowlight_comparison.md").read_text()


@pytest.mark.weights
@pytest.mark.slow
def test_runner_with_real_resnet50(env, tmp_path):
    cfg = fixture_config(env, "blur", ["none", "wiener_adapted"], tune={},
                         classifiers={"resnet50": {"weights": "IMAGENET1K_V2"}},
                         selection_classifier="resnet50")
    mod = load_script("experiments/02_blur_methods.py")
    assert mod.main_for(cfg, ["--config", cfg, "--out", str(tmp_path)]) == 0
    df = pd.read_csv(tmp_path / "synthetic" / "per_image.csv")
    assert set(df["classifier"]) == {"resnet50"} and df["prob_true"].between(0, 1).all()
