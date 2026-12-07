"""Run methods on items and conditions, tune parameters on validation, evaluate on test.

  run_rows  : items -> conditions -> methods -> every classifier -> one row per
              (image, condition, method, classifier)
  tune      : grid search of cfg["tune"] on the VALIDATION split only; writes
              tune_val.csv and chosen_params.json (best mean top-1 of the selection
              classifier, ties -> first grid value)
  evaluate  : apply chosen parameters, run `eval_splits` (default: test) and write
              per_image.csv, summary.csv, summary_vs_clean.csv and plots
Parameters for our own photos come from `chosen_params_from` (ImageNet validation);
`tune` refuses to run on them.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.classify.models import build_classifiers
from src.common.config import resolve_path
from src.common.io import load_image, resize_long_side
from src.common.logging_utils import get_logger
from src.common.methods import build_method, expand_tuning, set_dotted
from src.common.metrics import SUMMARY_GROUPS, classification_rows, recovery_summary, summarize
from src.common.runmeta import write_run_metadata

from .conditions import quality, real_condition, resolve_conditions, synthetic_conditions
from .items import Item, load_items, shard_items, thin_scenes
from .plots import plot_accuracy_vs_severity

log = get_logger("experiment")


# ------------------------------------------------------------------ methods
def active_methods(cfg: dict) -> list[dict]:
    """Enabled methods; `only_sources: [own]` restricts a method to some data sources."""
    src = cfg.get("data", {}).get("source")
    return [m for m in cfg["methods"] if m.get("enabled", True)
            and (not m.get("only_sources") or src in m["only_sources"])]


def apply_params(spec: dict, params: dict) -> dict:
    """Copy of a method spec with tuned parameters (dotted keys allowed) filled in."""
    s = copy.deepcopy(spec)
    for k, v in params.items():
        set_dotted(s, k, v)
    return s


def selection_classifier_name(cfg: dict, classifiers: dict):
    """Classifier used for entropy selection and tuning: `selection_classifier`, else the first."""
    return cfg.get("selection_classifier") or next(iter(classifiers), None)


# ------------------------------------------------------------------ rows
def run_rows(cfg: dict, items: list[Item], method_specs: list[dict], classifiers: dict,
             sel_classifier, phase: str) -> pd.DataFrame:
    """One results row per (item, condition, method, classifier)."""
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
            qual = [quality(cond.ref, o) for o in outs]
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
                           "psnr": qual[j][0], "ssim": qual[j][1]}
                    row.update({k: (v[j].item() if hasattr(v[j], "item") else v[j]) for k, v in cls_cols.items()})
                    row.update(cond.extra)
                    row.update({f"info_{k}": v for k, v in infos[j].items()})
                    rows.append(row)
        if (n + 1) % max(1, len(items) // 10) == 0:
            log.info("%s: %d/%d items (%.0fs)", phase, n + 1, len(items), time.time() - t0)
    for label, k in skipped.items():
        log.warning("method %s skipped on %d conditions (missing aligned reference or true PSF)", label, k)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ tuning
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
    sel_name = selection_classifier_name(cfg, classifiers)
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


def load_chosen(cfg: dict, out_dir: Path, required: bool = False) -> dict:
    """Tuned parameters for an eval run: from `chosen_params_from` (our photos; also
    written to out_dir with their source files), else from out_dir/chosen_params.json."""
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


# ------------------------------------------------------------------ evaluation
def shard_csv(out_dir: Path, shard: tuple[int, int]) -> Path:
    return out_dir / f"per_image.shard{shard[0]}of{shard[1]}.csv"


def evaluate(cfg: dict, out_dir: Path, shard: tuple[int, int] | None = None) -> pd.DataFrame:
    """Evaluate every active method (with chosen parameters) on `eval_splits`. With a
    shard, only that part of the scenes is run and written to a shard CSV."""
    chosen = load_chosen(cfg, out_dir, required=shard is not None)
    specs = [apply_params(m, chosen.get(m["label"], {})) for m in active_methods(cfg)]
    items = shard_items(load_items(cfg, list(cfg.get("eval_splits", ["test"]))), shard)
    classifiers = build_classifiers(cfg)
    sel_name = selection_classifier_name(cfg, classifiers)
    if shard:
        log.info("shard %d/%d: %d scenes", shard[0], shard[1], len({i.scene_id for i in items}))
    df = run_rows(cfg, items, specs, classifiers, classifiers[sel_name], phase="eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    if shard:                                          # partial result; --merge-shards finishes it
        df.to_csv(shard_csv(out_dir, shard), index=False)
        return df
    return finalize_eval(cfg, out_dir, df, chosen, sel_name)


def merge_shards(cfg: dict, out_dir: Path, n: int) -> pd.DataFrame:
    """Combine the N shard CSVs into the normal outputs (checks every scene is covered once)."""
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
    sel_name = selection_classifier_name(cfg, cfg.get("classifiers") or {})
    out = finalize_eval(cfg, out_dir, df, load_chosen(cfg, out_dir), sel_name, n_shards=n)
    for f in files:
        f.unlink()
    return out


def finalize_eval(cfg: dict, out_dir: Path, df: pd.DataFrame, chosen: dict, sel_name,
                  n_shards: int | None = None) -> pd.DataFrame:
    """Write per_image.csv (+ metadata), summary.csv, summary_vs_clean.csv and plots."""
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
    groups = list(SUMMARY_GROUPS)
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
