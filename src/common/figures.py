"""Qualitative figures: inputs, restored outputs and frozen-classifier predictions,
with and without preprocessing.

Experiments 02-04 do not store restored pixels. Every step is seeded and the tuned
parameters are in chosen_params.json, so the outputs of a few selected examples are
regenerated here. The regenerated predictions are checked against per_image.csv;
panel captions always show the values recorded in the CSV, and any mismatch is
counted and written next to the figures.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.classify.models import build_classifiers
from src.common.experiment import (Item, _apply_params, active_methods, load_items, resolve_conditions,
                                   synthetic_conditions)
from src.common.io import load_image, resize_long_side
from src.common.methods import build_method

CORRECT, WRONG = "#1a7f37", "#cf222e"


def class_names() -> list[str]:
    from torchvision.models import ResNet50_Weights
    return list(ResNet50_Weights.IMAGENET1K_V2.meta["categories"])


# ------------------------------------------------------------------ selection
def degraded_eval(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["condition_type"] != "clean"]
    return d[d["phase"] == "eval"] if "phase" in d else d


def best_method(df: pd.DataFrame, classifier: str) -> str:
    """Method (not `none`) with the highest mean top-1 over degraded test rows."""
    d = degraded_eval(df)
    d = d[(d["classifier"] == classifier) & (d["method"] != "none")]
    return str(d.groupby("method")["correct_top1"].mean().idxmax())


def select_examples(df: pd.DataFrame, method: str, classifier: str, k: int = 2) -> pd.DataFrame:
    """Pick (scene, condition) pairs in three groups, comparing `method` with `none`:
    fixed (none wrong -> method right), broke (right -> wrong), unrecovered (both wrong).
    Within a group the largest change in true-class probability comes first."""
    d = degraded_eval(df)
    d = d[d["classifier"] == classifier]
    keys = ["scene_id", "condition"]
    a = d[d["method"] == "none"].set_index(keys)[["correct_top1", "prob_true"]]
    b = d[d["method"] == method].set_index(keys)[["correct_top1", "prob_true"]]
    j = a.join(b, lsuffix="_none", rsuffix="_m", how="inner").reset_index()
    j["dp"] = j["prob_true_m"] - j["prob_true_none"]
    groups = {"fixed": (j.correct_top1_none == 0) & (j.correct_top1_m == 1),
              "broke": (j.correct_top1_none == 1) & (j.correct_top1_m == 0),
              "unrecovered": (j.correct_top1_none == 0) & (j.correct_top1_m == 0)}
    out = []
    for g, mask in groups.items():
        sel = j[mask].sort_values("dp", ascending=(g == "broke"), kind="stable")
        sel = sel.drop_duplicates("scene_id").head(k).assign(group=g)
        out.append(sel)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------- regeneration
@dataclass
class Regenerated:
    item: Item
    condition: str
    clean: np.ndarray
    degraded: np.ndarray
    outputs: dict[str, np.ndarray]          # method label -> image (includes "none")
    preds: dict[tuple[str, str], int]       # (method, classifier) -> regenerated top-1


class Regenerator:
    def __init__(self, cfg: dict, chosen: dict, methods: list[str] | None = None):
        self.cfg = cfg
        specs = [_apply_params(m, chosen.get(m["label"], {})) for m in active_methods(cfg)]
        if methods:
            specs = [s for s in specs if s["label"] in methods or s["label"] == "none"]
        self.specs = specs
        self.classifiers = build_classifiers(cfg)
        sel_name = cfg.get("selection_classifier") or next(iter(self.classifiers))
        self.sel = self.classifiers[sel_name]
        cache: dict = {}
        self.fns = {s["label"]: (s, build_method(s, cache, cfg.get("device", "auto"))) for s in specs}
        self.items = {i.scene_id: i for i in load_items(cfg, ["adapt", "val", "test"])}

    def conditions(self, scene_id: str):
        it = self.items[scene_id]
        clean = resize_long_side(load_image(it.path), self.cfg.get("working_long_side"),
                                 self.cfg.get("allow_upscale", False))
        return it, clean, list(synthetic_conditions(clean, it, resolve_conditions(self.cfg), self.cfg["seed"]))

    def run(self, scene_id: str, condition: str) -> Regenerated:
        it, clean, conds = self.conditions(scene_id)
        cond = next(c for c in conds if c.name == condition)
        outs: dict[str, np.ndarray] = {}
        for label, (spec, fn) in self.fns.items():
            if spec.get("only_conditions") and cond.ctype not in spec["only_conditions"]:
                continue
            ctx = {"ref": cond.ref if isinstance(cond.ref, np.ndarray) else None,
                   "true_psf": cond.true_psf, "sel_classifier": self.sel}
            try:
                outs[label] = fn(cond.image, ctx)[0]
            except ValueError:
                continue
        preds = {}
        labels = list(outs)
        for cname, clf in self.classifiers.items():
            p = clf.predict_proba([outs[m] for m in labels]).argmax(1)
            preds.update({(m, cname): int(v) for m, v in zip(labels, p)})
        return Regenerated(it, condition, clean, cond.image, outs, preds)


# ------------------------------------------------------------------- drawing
def _caption(df: pd.DataFrame, scene: str, cond: str, method: str, names: list[str]) -> list[tuple[str, str]]:
    r = df[(df.scene_id == scene) & (df.condition == cond) & (df.method == method)]
    lines = []
    for _, row in r.sort_values("classifier").iterrows():
        short = {"resnet50": "R50", "vit_b_16": "ViT"}.get(row.classifier, row.classifier)
        lines.append((f"{short}: {names[int(row.pred_top1)][:16]} ({row.prob_true:.2f})",
                      CORRECT if row.correct_top1 else WRONG))
    return lines


def _panel(ax, img, title: str, lines: list[tuple[str, str]]) -> None:
    ax.imshow(np.clip(img, 0, 1))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title, fontsize=8)
    for k, (txt, col) in enumerate(lines):
        ax.text(0.5, -0.06 - 0.11 * k, txt, transform=ax.transAxes, ha="center", va="top",
                fontsize=7, color=col)
    if lines:
        for s in ax.spines.values():
            s.set_edgecolor(lines[0][1]), s.set_linewidth(2)


def example_figure(reg: Regenerated, df: pd.DataFrame, names: list[str], out: Path,
                   title: str = "", ncols: int = 6) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sid, cond = reg.item.scene_id, reg.condition
    panels = [("clean reference", reg.clean, _caption(df, sid, "clean", "none", names))]
    panels.append(("degraded, no DSP", reg.outputs.get("none", reg.degraded), _caption(df, sid, cond, "none", names)))
    panels += [(m, im, _caption(df, sid, cond, m, names)) for m, im in reg.outputs.items() if m != "none"]
    ncols = min(ncols, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 2.75 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (t, im, cap) in zip(axes.ravel(), panels):
        ax.axis("on")
        _panel(ax, im, t, cap)
    fig.suptitle(title or f"SYNTHETIC  {sid}  [{cond}]  true: {names[reg.item.label]}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def severity_strip(rg: Regenerator, df: pd.DataFrame, scene_id: str, ctype: str, method: str,
                   names: list[str], out: Path) -> tuple[Path, int]:
    """Rows: no DSP and `method`; columns: increasing severity of one degradation type.
    Returns (path, number of prediction mismatches against the CSV)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, _, conds = rg.conditions(scene_id)
    conds = [c for c in conds if c.ctype == ctype]
    regs = [rg.run(scene_id, c.name) for c in conds]
    mism = sum(count_mismatches(r, df) for r in regs)
    rows = ["none", method]
    fig, axes = plt.subplots(2, len(conds), figsize=(max(2.3 * len(conds), 6.5), 5.8), squeeze=False)
    for j, (c, r) in enumerate(zip(conds, regs)):
        for i, m in enumerate(rows):
            ax = axes[i, j]
            if m not in r.outputs:
                ax.axis("off")
                continue
            t = f"{c.name}\n" + ("no DSP" if m == "none" else m)
            _panel(ax, r.outputs[m], t, _caption(df, scene_id, c.name, m, names))
    it = rg.items[scene_id]
    fig.suptitle(f"SYNTHETIC  {scene_id}\n{ctype} severity, true class: {names[it.label]}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=2.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out, mism


def count_mismatches(reg: Regenerated, df: pd.DataFrame) -> int:
    r = df[(df.scene_id == reg.item.scene_id) & (df.condition == reg.condition)]
    n = 0
    for _, row in r.iterrows():
        v = reg.preds.get((row.method, row.classifier))
        if v is not None and v != int(row.pred_top1):
            n += 1
    return n


def make_figures(cfg: dict, results_dir: Path, out_dir: Path, method: str | None = None,
                 classifier: str = "resnet50", k: int = 2, methods: list[str] | None = None) -> dict:
    """All figures for one experiment's results dir. Returns a small report dict
    (also written to out_dir/figures.json)."""
    df = pd.read_csv(results_dir / "per_image.csv")
    if "phase" in df:
        df = df[df["phase"] == "eval"]
    if classifier not in set(df["classifier"]):
        classifier = str(df["classifier"].iloc[0])
    cp = results_dir / "chosen_params.json"
    chosen = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
    names = class_names()
    method = method or best_method(df, classifier)
    rg = Regenerator(cfg, chosen, methods)
    ex = select_examples(df, method, classifier, k)
    paths, mism = [], 0
    for n, row in enumerate(ex.itertuples()):
        reg = rg.run(row.scene_id, row.condition)
        mism += count_mismatches(reg, df)
        stem = row.scene_id.split("/")[-2]
        paths.append(example_figure(reg, df, names, out_dir / f"synthetic_example_{row.group}_{n:02d}_{stem}_{row.condition}.png"))
    if len(ex):
        sid = ex.iloc[0].scene_id
        for ctype in sorted(set(degraded_eval(df)["condition_type"])):
            p, m = severity_strip(rg, df, sid, ctype, method, names,
                                  out_dir / f"synthetic_severity_{ctype}_{sid.split('/')[-2]}.png")
            paths.append(p)
            mism += m
    report = {"method_compared": method, "classifier_for_selection": classifier,
              "examples": ex[["scene_id", "condition", "group", "dp"]].to_dict("records"),
              "figures": [p.name for p in paths], "prediction_mismatches_vs_csv": int(mism)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
