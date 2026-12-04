"""Shared experiment runner used by experiments/01-04.

Flow:  items (ImageNet subset or our scenes)  ->  conditions (synthetic
degradations, or the real captures)  ->  methods (restoration)  ->  every
classifier  ->  one CSV row per (image, condition, method, classifier).

Modes (Hard rule 2: never tune on test):
  tune : evaluate the `tune` grids on the VALIDATION split only, write
         tune_val.csv and chosen_params.json (best mean top-1 of the selection
         classifier, ties -> first grid value).
  eval : apply chosen_params.json (if present) and evaluate on `eval_splits`
         (default: test). Writes per_image.csv, summary.csv, figures.
Synthetic rows have source="synthetic"; our photos have source="real".

Data sources (data.source):
  imagenet : ImageNet val30 subset, synthetic degradations (Stage 2), dataset=imagenet_val30
  own      : our own photos as clean inputs, the same synthetic degradations
             (Stage 3 as redesigned 2026-12-02), dataset=own_photos. Test-only: no
             tuning on these photos; parameters come from `chosen_params_from`
             (Stage 2 ImageNet validation). Each row carries the photo's CV fold.
  raw      : real degraded captures in data/raw/<artifact>/ (original Stage 3 design)
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from src.classify.models import build_classifiers
from src.common.classes import load_classes
from src.common.config import resolve_path
from src.common.imagenet_subset import list_subset
from src.common.io import load_image, resize_long_side
from src.common.logging_utils import get_logger
from src.common.methods import build_method, expand_tuning, set_dotted
from src.common.metrics import classification_rows, psnr, recovery_summary, ssim, summarize
from src.common.own_photos import list_own
from src.common.rawdata import discover_scenes
from src.common.runmeta import write_run_metadata
from src.common.seeding import rng_for, seed_everything, stable_seed
from src.common.splits import read_splits, scene_to_split
from src.degrade.blur import linear_motion_psf, motion_blur
from src.degrade.imagenet_c import imagecorruptions_version, imagenet_c_motion_blur
from src.degrade.lowlight import low_light

log = get_logger("experiment")


@dataclass
class Item:
    scene_id: str
    split: str
    class_folder: str
    label: int
    artifact: str
    source: str                       # synthetic | real
    path: Path                        # image to load (clean for synthetic, capture for real)
    ref_path: Path | None = None
    level: str = "clean"              # real: lv1/lv2/lv3/ref
    meta: dict = field(default_factory=dict)
    image_id: str = ""                # seeds the synthetic degradations (defaults to scene_id)
    dataset: str = ""                 # imagenet_val30 | own_photos | raw
    fold: int = -1                    # own photos: cross-validation fold (-1 = none)
    correct: tuple[int, ...] = ()     # ImageNet indices counted correct (default: (label,))
    lenient: tuple[int, ...] = ()     # secondary lenient metric (empty = not reported)

    def __post_init__(self) -> None:
        self.image_id = self.image_id or self.scene_id
        self.correct = tuple(self.correct) or (self.label,)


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


# ----------------------------------------------------------------- data items
def load_items(cfg: dict, splits: list[str]) -> list[Item]:
    d = cfg["data"]
    classes = load_classes(resolve_path(cfg.get("classes_file", "configs/classes.yaml")))
    f2i = {c.folder: c.imagenet_idx for c in classes}
    by_folder = {c.folder: c for c in classes}
    sets = {f: (c.correct_set, c.lenient_set if c.lenient else ()) for f, c in by_folder.items()}
    split_dir = resolve_path(cfg["paths"]["splits"])
    items: list[Item] = []
    if d["source"] == "imagenet":
        s2s = scene_to_split(read_splits(split_dir, prefix="imagenet_"))
        for im in list_subset(resolve_path(cfg["paths"]["imagenet_subset"]), classes):
            sp = s2s.get(im.scene_id)
            if sp in splits:
                items.append(Item(im.scene_id, sp, im.class_folder, im.label, d.get("artifact", "none"),
                                  "synthetic", im.path, im.path, dataset="imagenet_val30",
                                  correct=sets[im.class_folder][0], lenient=sets[im.class_folder][1]))
    elif d["source"] == "own":
        # every photo is test data (no tuning on our photos); the fold is only used to
        # pick the cross-validated fine-tuned checkpoint that never saw the photo
        if "test" in splits:
            any_lenient = any(c.lenient for c in classes)
            for ph in list_own(resolve_path(cfg["paths"]["own_manifest"]), classes):
                cs, ls = sets[ph.class_folder]
                items.append(Item(ph.scene_id, "test", ph.class_folder, ph.label, d.get("artifact", "none"),
                                  "synthetic", ph.path, ph.path, image_id=ph.image_id, dataset="own_photos",
                                  fold=ph.fold, correct=cs, lenient=(ls or cs) if any_lenient else ()))
    elif d["source"] == "raw":
        art = d["artifact"]
        s2s = scene_to_split(read_splits(split_dir, prefix=f"{art}_"))
        levels = list(d.get("levels", ["lv1", "lv2", "lv3"]))
        for s in discover_scenes(resolve_path(cfg["paths"]["raw"]), art):
            sp = s2s.get(s.scene_id)
            if sp not in splits or s.class_folder not in f2i:
                continue
            if d.get("include_ref", True) and s.ref is not None:
                items.append(Item(s.scene_id, sp, s.class_folder, f2i[s.class_folder], art, "real",
                                  s.ref, s.ref, "ref", s.meta, dataset="raw",
                                  correct=sets[s.class_folder][0], lenient=sets[s.class_folder][1]))
            for lv in levels:
                if lv in s.levels:
                    items.append(Item(s.scene_id, sp, s.class_folder, f2i[s.class_folder], art, "real",
                                      s.levels[lv], s.ref, lv, s.meta, dataset="raw",
                                      correct=sets[s.class_folder][0], lenient=sets[s.class_folder][1]))
    else:
        raise ValueError(f"unknown data source {d['source']}")
    mpc = d.get("max_per_class")
    if mpc:
        keep, seen = [], {}
        for it in items:
            k = (it.class_folder, it.split)
            ids = seen.setdefault(k, [])
            if it.scene_id in ids or len(ids) < mpc:
                if it.scene_id not in ids:
                    ids.append(it.scene_id)
                keep.append(it)
        items = keep
    if not items:
        raise RuntimeError(f"no items for splits {splits} (source={d['source']})")
    return items


def output_subdir(source: str) -> str:
    """synthetic/ for synthetically degraded data (ImageNet or our photos), real/ for real captures."""
    return "real" if source == "raw" else "synthetic"


def thin_scenes(items: list[Item], n: int | None) -> list[Item]:
    """Keep n scenes spread evenly over the (class-ordered) item list, with all items of
    each kept scene. Used to shrink the tuning set; None or n >= #scenes keeps all."""
    scenes = list(dict.fromkeys(i.scene_id for i in items))
    if not n or n >= len(scenes):
        return items
    keep = {scenes[int(k)] for k in np.linspace(0, len(scenes) - 1, n).round()}
    return [i for i in items if i.scene_id in keep]


# ----------------------------------------------------------------- conditions
def synthetic_conditions(clean: np.ndarray, item: Item, specs: list[dict], seed: int) -> Iterator[Condition]:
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
    ref = None
    if item.ref_path is not None:
        r = resize_long_side(load_image(item.ref_path), cfg.get("working_long_side"))
        if item.level == "ref" or item.artifact == "lowlight":
            ref = r if r.shape == img.shape else None      # tripod: assumed pixel-aligned
        elif reg is not None:
            row = reg[(reg["scene_id"] == item.scene_id) & (reg["level"] == item.level) & (reg["passed"] == 1)]
            if len(row):
                from src.common.registration import warp_to_ref
                H = np.array([float(v) for v in str(row.iloc[0]["H"]).split(";")]).reshape(3, 3)
                ref = {"ref": r, "H": H}                   # restored output gets warped to ref
    sev = 0 if item.level == "ref" else int(item.level[2:])
    return Condition(f"real_{item.level}", "clean" if item.level == "ref" else "real", sev, float(sev),
                     img, ref, extra={f"meta_{k}": v for k, v in item.meta.items()
                                      if isinstance(v, (int, float, str, bool))})


def _quality(ref, out: np.ndarray) -> tuple[float, float]:
    if ref is None:
        return float("nan"), float("nan")
    if isinstance(ref, dict):                              # registered real blur pair
        from src.common.registration import warp_to_ref
        out = warp_to_ref(out, ref["H"], ref["ref"].shape[:2])
        ref = ref["ref"]
    if ref.shape != out.shape:
        return float("nan"), float("nan")
    return psnr(ref, out), ssim(ref, out)


# --------------------------------------------------------------------- runner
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


def active_methods(cfg: dict) -> list[dict]:
    """Enabled methods; `only_sources: [own]` restricts a method to some data sources."""
    src = cfg.get("data", {}).get("source")
    return [m for m in cfg["methods"] if m.get("enabled", True)
            and (not m.get("only_sources") or src in m["only_sources"])]


def _apply_params(spec: dict, params: dict) -> dict:
    s = copy.deepcopy(spec)
    for k, v in params.items():
        set_dotted(s, k, v)
    return s


def run_rows(cfg: dict, items: list[Item], method_specs: list[dict], classifiers: dict,
             sel_classifier, phase: str) -> pd.DataFrame:
    seed = cfg["seed"]
    cache: dict = {}
    device = cfg.get("device", "auto")
    methods = [(m["label"], m, build_method(m, cache, device)) for m in method_specs]
    reg = None
    rc = cfg.get("registration", {})
    if items and items[0].source == "real" and rc.get("output_csv"):
        p = resolve_path(rc["output_csv"])
        reg = pd.read_csv(p) if p.exists() else None
    rows: list[dict] = []
    skipped: dict[str, int] = {}
    t0 = time.time()
    for n, item in enumerate(items):
        img = resize_long_side(load_image(item.path), cfg.get("working_long_side"), cfg.get("allow_upscale", False))
        if item.source == "synthetic":
            conds = synthetic_conditions(img, item, resolve_conditions(cfg), seed)
        else:
            conds = [real_condition(item, img, cfg, reg)]
        for cond in conds:
            outs, infos, labels = [], [], []
            for label, spec, fn in methods:
                if spec.get("only_conditions") and cond.ctype not in spec["only_conditions"]:
                    continue
                ctx = {"ref": cond.ref if isinstance(cond.ref, np.ndarray) else None,
                       "true_psf": cond.true_psf, "sel_classifier": sel_classifier, "fold": item.fold}
                try:
                    out, info = fn(cond.image, ctx)
                except ValueError as e:                    # e.g. PSNR selection without aligned ref
                    skipped[label] = skipped.get(label, 0) + 1
                    log.debug("skip %s on %s: %s", label, item.scene_id, e)
                    continue
                outs.append(out)
                infos.append(info)
                labels.append(label)
            if not outs:
                continue
            quality = [_quality(cond.ref, o) for o in outs]
            for cname, clf in classifiers.items():
                probs = clf.predict_proba(outs)
                cls_cols = classification_rows(probs, [item.correct] * len(outs),
                                               [item.lenient] * len(outs) if item.lenient else None)
                for j, label in enumerate(labels):
                    row = {"scene_id": item.scene_id, "image_id": item.image_id, "dataset": item.dataset,
                           "fold": item.fold, "split": item.split, "artifact": item.artifact,
                           "source": item.source, "class_folder": item.class_folder, "label": item.label,
                           "level": item.level, "condition": cond.name, "condition_type": cond.ctype,
                           "severity": cond.severity, "severity_value": cond.severity_value,
                           "method": label, "classifier": cname, "phase": phase,
                           "psnr": quality[j][0], "ssim": quality[j][1]}
                    row.update({k: (v[j].item() if hasattr(v[j], "item") else v[j]) for k, v in cls_cols.items()})
                    row.update(cond.extra)
                    row.update({f"info_{k}": v for k, v in infos[j].items()})
                    rows.append(row)
        if (n + 1) % max(1, len(items) // 10) == 0:
            log.info("%s: %d/%d items (%.0fs)", phase, n + 1, len(items), time.time() - t0)
    for label, k in skipped.items():
        log.warning("method %s skipped on %d conditions (missing aligned reference or true PSF)", label, k)
    return pd.DataFrame(rows)


def tune(cfg: dict, out_dir: Path) -> dict:
    """Grid-search the `tune` entries on the validation split; returns chosen params."""
    grids = cfg.get("tune") or {}
    if cfg["data"]["source"] == "own":
        raise ValueError("our own photos are test-only: parameters come from `chosen_params_from` "
                         "(Stage 2 ImageNet validation), never from tuning on these photos")
    if not grids:
        return {}
    items = thin_scenes(load_items(cfg, ["val"]), cfg.get("tune_max_scenes"))
    log.info("tuning on %d val scenes", len({i.scene_id for i in items}))
    classifiers = build_classifiers(cfg)
    sel_name = cfg.get("selection_classifier") or next(iter(classifiers))
    sel = classifiers[sel_name]
    by_label = {m["label"]: m for m in active_methods(cfg)}
    chosen: dict = {}
    all_rows = []
    for label, grid in grids.items():
        if label not in by_label:
            log.warning("tune entry %s has no active method; skipped", label)
            continue
        variants = expand_tuning(by_label[label], grid)
        specs = []
        for v, params in variants:
            v["label"] = f"{label}|" + ",".join(f"{k}={params[k]}" for k in params)
            specs.append(v)
        df = run_rows(cfg, items, specs, {sel_name: sel}, sel, phase="tune")
        df = df[df["condition_type"] != "clean"] if (df["condition_type"] != "clean").any() else df
        acc = df.groupby("method")["correct_top1"].mean()
        best_i, best_acc = 0, -1.0
        for i, s in enumerate(specs):            # first maximum wins ties
            a = float(acc.get(s["label"], -1.0))
            if a > best_acc:
                best_i, best_acc = i, a
        chosen[label] = dict(variants[best_i][1])
        log.info("tuned %s on val: %s (top-1 %.3f)", label, chosen[label], best_acc)
        all_rows.append(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    tune_csv = out_dir / "tune_val.csv"
    pd.concat(all_rows).to_csv(tune_csv, index=False)
    write_run_metadata(tune_csv, cfg, {"selection_classifier": sel_name,
                                       "n_tune_scenes": len({i.scene_id for i in items})})
    (out_dir / "chosen_params.json").write_text(json.dumps(chosen, indent=2, default=str), encoding="utf-8")
    return chosen


def chosen_from_files(paths: list[str]) -> tuple[dict, dict]:
    """Merge chosen_params.json files in order (later files win per method).
    Returns (chosen, {method: source file})."""
    chosen, origin = {}, {}
    for p in paths:
        f = resolve_path(p)
        if not f.exists():
            raise FileNotFoundError(f"chosen_params_from: {f} not found")
        for k, v in json.loads(f.read_text(encoding="utf-8")).items():
            chosen[k], origin[k] = v, str(p)
    return chosen, origin


def _load_chosen(cfg: dict, out_dir: Path, required: bool = False) -> dict:
    if cfg.get("chosen_params_from"):                 # parameters tuned elsewhere (own photos)
        chosen, origin = chosen_from_files(list(cfg["chosen_params_from"]))
        # ablations inherit the tuned parameters of the method they ablate, so that they
        # differ from it in one change only ({ablation_label: source_label})
        for tgt, src in (cfg.get("chosen_params_share") or {}).items():
            if src in chosen:
                chosen[tgt] = {**chosen[src], **chosen.get(tgt, {})}
                origin[tgt] = f"shared from {src}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "chosen_params.json").write_text(
            json.dumps({"chosen": chosen, "source_files": origin}, indent=2, default=str), encoding="utf-8")
        return chosen
    chosen_file = out_dir / "chosen_params.json"
    chosen = json.loads(chosen_file.read_text(encoding="utf-8")) if chosen_file.exists() else {}
    if cfg.get("tune") and not chosen:
        if required:
            raise FileNotFoundError(f"no chosen_params.json in {out_dir}: run --mode tune before sharded eval")
        log.warning("no chosen_params.json in %s: using config defaults (run --mode tune first)", out_dir)
    return chosen


def shard_items(items: list[Item], shard: tuple[int, int] | None) -> list[Item]:
    """Scenes i, i+N, i+2N, ... of the sorted scene list (all conditions of a scene stay
    together). Conditions are seeded per scene, so sharding does not change any result."""
    if not shard:
        return items
    i, n = shard
    scenes = sorted({it.scene_id for it in items})
    keep = set(scenes[i::n])
    return [it for it in items if it.scene_id in keep]


def shard_csv(out_dir: Path, shard: tuple[int, int]) -> Path:
    return out_dir / f"per_image.shard{shard[0]}of{shard[1]}.csv"


def evaluate(cfg: dict, out_dir: Path, shard: tuple[int, int] | None = None) -> pd.DataFrame:
    chosen = _load_chosen(cfg, out_dir, required=shard is not None)
    specs = [_apply_params(m, chosen.get(m["label"], {})) for m in active_methods(cfg)]
    items = shard_items(load_items(cfg, list(cfg.get("eval_splits", ["test"]))), shard)
    classifiers = build_classifiers(cfg)
    sel_name = cfg.get("selection_classifier") or next(iter(classifiers))
    if shard:
        log.info("shard %d/%d: %d scenes", shard[0], shard[1], len({i.scene_id for i in items}))
    df = run_rows(cfg, items, specs, classifiers, classifiers[sel_name], phase="eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    if shard:                                          # partial result; --merge-shards finishes it
        df.to_csv(shard_csv(out_dir, shard), index=False)
        return df
    return finalize_eval(cfg, out_dir, df, chosen, sel_name)


def merge_shards(cfg: dict, out_dir: Path, n: int) -> pd.DataFrame:
    files = [shard_csv(out_dir, (i, n)) for i in range(n)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"missing shard results: {missing}")
    def _read(f: Path) -> pd.DataFrame:                # an empty shard (N > scenes) has no columns
        try:
            return pd.read_csv(f)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=["scene_id"])
    parts = [_read(f) for f in files]
    seen: set = set()
    for f, p in zip(files, parts):
        s = set(p["scene_id"])
        if s & seen:
            raise ValueError(f"{f.name} repeats scenes from another shard")
        seen |= s
    expected = {it.scene_id for it in load_items(cfg, list(cfg.get("eval_splits", ["test"])))}
    if seen != expected:
        raise ValueError(f"shards cover {len(seen)} scenes, expected {len(expected)}")
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    sel_name = cfg.get("selection_classifier") or next(iter(cfg.get("classifiers") or {}), None)
    out = finalize_eval(cfg, out_dir, df, _load_chosen(cfg, out_dir), sel_name, n_shards=n)
    for f in files:
        f.unlink()
    return out


def finalize_eval(cfg: dict, out_dir: Path, df: pd.DataFrame, chosen: dict, sel_name,
                  n_shards: int | None = None) -> pd.DataFrame:
    csv = out_dir / "per_image.csv"
    df.to_csv(csv, index=False)
    extra = {"chosen_params": chosen, "selection_classifier": sel_name, "n_rows": len(df),
             "methods": sorted(set(df["method"])) if len(df) else []}
    if cfg.get("chosen_params_from"):
        extra["chosen_params_from"] = list(cfg["chosen_params_from"])
    if n_shards:
        extra["merged_from_shards"] = n_shards
    write_run_metadata(csv, cfg, extra)
    b = cfg.get("bootstrap", {})
    metrics = ("correct_top1", "correct_top5", "prob_true", "psnr", "ssim")
    if "correct_top1_lenient" in df:
        metrics += ("correct_top1_lenient", "correct_top5_lenient")
    groups = ["source", "condition_type", "severity", "severity_value", "method", "classifier"]
    if "dataset" in df:
        groups.insert(1, "dataset")
    summ = summarize(df, groups, metrics=metrics,
                     n_boot=b.get("n_boot", 2000), ci=b.get("ci", 0.95), seed=cfg["seed"])
    summ.to_csv(out_dir / "summary.csv", index=False)
    if len(df) and (df["condition_type"] == "clean").any() and (df["condition_type"] != "clean").any():
        recovery_summary(df, n_boot=b.get("n_boot", 2000), ci=b.get("ci", 0.95), seed=cfg["seed"]) \
            .to_csv(out_dir / "summary_vs_clean.csv", index=False)
    plot_accuracy_vs_severity(summ, out_dir)
    return df


def plot_accuracy_vs_severity(summ: pd.DataFrame, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for (src, ctype, clf), g in summ.groupby(["source", "condition_type", "classifier"]):
        if ctype == "clean":
            continue
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for m, gm in g.groupby("method"):
            gm = gm.sort_values("severity_value")
            ax.plot(gm["severity_value"], gm["correct_top1_mean"], marker="o", label=m)
            ax.fill_between(gm["severity_value"], gm["correct_top1_ci_lo"], gm["correct_top1_ci_hi"], alpha=0.15)
        xl = {"eq5": "blur length L (px)", "eq6": "kappa (light gain)", "imagenet_c": "ImageNet-C severity",
              "real": "capture level", "composite": "composite level"}.get(ctype, "severity")
        ax.set_xlabel(xl)
        ax.set_ylabel("top-1 accuracy")
        if ctype == "eq6":
            ax.invert_xaxis()
        ax.set_ylim(0, 1)
        ax.set_title(f"{src} {ctype} - {clf}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        p = out_dir / f"{src}_{ctype}_{clf}_acc_vs_severity.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def main_for(default_config: str, argv: list[str] | None = None, doc: str = "") -> int:
    """CLI shared by experiments 01-04."""
    import argparse

    from src.common.config import load_config

    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--config", default=default_config)
    ap.add_argument("--mode", choices=["tune", "eval", "all"], default="eval")
    ap.add_argument("--source", choices=["imagenet", "own", "raw"], default=None, help="override data.source")
    ap.add_argument("--out", default=None, help="override output_dir")
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="use only the first N scenes per class in each split (a sample run); "
                         "outputs go to <output_dir>_mpcN unless --out is given")
    ap.add_argument("--tune-max-scenes", type=int, default=None,
                    help="tune on only N validation scenes, spread evenly over the classes")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="run only these method labels (`none` is always kept)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--shard", default=None, metavar="I/N",
                   help="eval only scenes I, I+N, ... of the test set into per_image.shardIofN.csv "
                        "(needs chosen_params.json from --mode tune)")
    g.add_argument("--merge-shards", type=int, default=None, metavar="N",
                   help="merge N shard CSVs into per_image.csv, summary.csv and plots")
    args = ap.parse_args(argv)
    shard = None
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            ap.error("--shard I/N needs 0 <= I < N")
        if args.mode != "eval":
            ap.error("--shard only works with --mode eval")
        shard = (i, n)
    cfg = load_config(args.config)
    if args.methods:
        keep = set(args.methods) | {"none"}
        unknown = keep - {m["label"] for m in cfg["methods"]}
        if unknown:
            ap.error(f"unknown methods: {sorted(unknown)}")
        cfg["methods"] = [m for m in cfg["methods"] if m["label"] in keep]
        cfg["tune"] = {k: v for k, v in (cfg.get("tune") or {}).items() if k in keep}
    if args.tune_max_scenes:
        cfg["tune_max_scenes"] = args.tune_max_scenes
    if args.source:
        cfg["data"]["source"] = args.source
    base_out = args.out or cfg["output_dir"]
    if args.max_per_class:
        cfg["data"]["max_per_class"] = args.max_per_class
        if not args.out:
            base_out = f"{base_out}_mpc{args.max_per_class}"
    seed_everything(cfg["seed"])
    tag = cfg["data"]["source"]
    out_dir = resolve_path(base_out) / output_subdir(tag)
    if args.merge_shards:
        merge_shards(cfg, out_dir, args.merge_shards)
        log.info("outputs in %s", out_dir)
        return 0
    if args.mode in ("tune", "all"):
        tune(cfg, out_dir)
    if args.mode in ("eval", "all"):
        evaluate(cfg, out_dir, shard)
    log.info("outputs in %s", out_dir)
    return 0
