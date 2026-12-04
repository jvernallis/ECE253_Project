"""Experiment 07: our own photos next to the Stage 2 ImageNet results.

Both datasets get the same synthetic degradations and the same (ImageNet-validation)
parameters, so the comparison asks: do the restoration methods carry over from
ImageNet to photos we took ourselves? Per artifact, method and classifier:
  clean_top1             top-1 of the unprocessed CLEAN images (the ceiling)
  top1 [CI]              top-1 over all degraded conditions (scene bootstrap)
  delta_vs_none          top-1 change vs no preprocessing (negative values kept)
  top1_rel_clean         degraded top-1 / clean top-1
  top1_on_clean_correct  top-1 on images the classifier gets right when clean, i.e. how
                         much of what the degradation broke comes back
  top1_lenient           own photos only: close ImageNet neighbors count (secondary)
Everything here is synthetic degradation (Hard rule 5). Missing inputs are reported
as "not run", never filled in.

  python experiments/07_own_vs_imagenet.py [--config configs/own_vs_imagenet.yaml]
Writes <output_dir>/<artifact>_own_vs_imagenet.{csv,md},
<output_dir>/<artifact>_<classifier>_own_vs_imagenet.png and, for the `comparisons` listed
in the config, <output_dir>/<artifact>_paired_differences.csv: top-1 of method A minus
method B on the SAME image, condition and classifier, with a scene-bootstrap CI (the
per-method CIs above cannot show whether one method beats another).
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
import yaml

from src.common.config import resolve_path
from src.common.metrics import bootstrap_ci, paired_diff_ci, recovery_summary

KEY = ["scene_id", "condition", "method", "classifier"]


def load_dataset(paths: list[str], dataset: str) -> tuple[pd.DataFrame, list[str]]:
    frames, missing = [], []
    for p in paths:
        f = resolve_path(p)
        if f.exists():
            frames.append(pd.read_csv(f))
        else:
            missing.append(p)
    if not frames:
        return pd.DataFrame(), missing
    df = pd.concat(frames, ignore_index=True)
    df["dataset"] = dataset
    if "image_id" not in df:
        df["image_id"] = df["scene_id"]
    return df.drop_duplicates([c for c in KEY + ["image_id"] if c in df]), missing


def method_order(artifact: str, methods: list[str]) -> list[str]:
    rep = importlib.import_module("05_make_report_tables")
    req = [k for k, _ in rep.REQUIRED_ROWS.get(artifact, [])]
    alias = {a: k for k, al in rep.ROW_ALIASES.items() for a in al}
    rank = {m: (req.index(alias.get(m, m)) if alias.get(m, m) in req else len(req), m) for m in methods}
    return sorted(methods, key=lambda m: rank[m])


def table(df: pd.DataFrame, artifact: str, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for (ds, clf), g in df.groupby(["dataset", "classifier"]):
        clean = g[(g["condition_type"] == "clean") & (g["method"] == "none")]
        deg = g[g["condition_type"] != "clean"]
        if deg.empty:
            continue
        none_acc = deg.loc[deg["method"] == "none", "correct_top1"].mean()
        rec = recovery_summary(g, group_cols=("method", "classifier"), n_boot=n_boot, seed=seed) \
            .set_index("method") if len(clean) else pd.DataFrame()
        for m in method_order(artifact, sorted(set(deg["method"]))):
            gm = deg[deg["method"] == m]
            t1 = bootstrap_ci(gm["correct_top1"].values, gm["scene_id"].values, n_boot, 0.95, seed)
            r = {"artifact": artifact, "dataset": ds, "classifier": clf, "method": m,
                 "n_images": gm["image_id"].nunique(), "n_scenes": gm["scene_id"].nunique(),
                 "n_rows": len(gm), "clean_top1": clean["correct_top1"].mean() if len(clean) else float("nan"),
                 "top1": t1[0], "top1_ci_lo": t1[1], "top1_ci_hi": t1[2],
                 "delta_vs_none": t1[0] - none_acc,
                 "top1_lenient": gm["correct_top1_lenient"].mean() if "correct_top1_lenient" in gm
                 and gm["correct_top1_lenient"].notna().any() else float("nan")}
            if m in rec.index:
                for c in ("top1_rel_clean", "top1_rel_clean_ci_lo", "top1_rel_clean_ci_hi", "n_clean_correct",
                          "top1_on_clean_correct", "top1_on_clean_correct_ci_lo", "top1_on_clean_correct_ci_hi"):
                    r[c] = rec.loc[m, c]
            rows.append(r)
    return pd.DataFrame(rows)


def paired_table(df: pd.DataFrame, artifact: str, comparisons: list[list[str]], n_boot: int,
                 seed: int) -> pd.DataFrame:
    rows = []
    deg = df[df["condition_type"] != "clean"]
    for (ds, clf), g in deg.groupby(["dataset", "classifier"]):
        for a, b in comparisons:
            if not ((g["method"] == a).any() and (g["method"] == b).any()):
                continue
            r = paired_diff_ci(g, a, b, n_boot=n_boot, seed=seed)
            rows.append({"artifact": artifact, "dataset": ds, "classifier": clf, "method_a": a,
                         "method_b": b, **r})
    return pd.DataFrame(rows)


def paired_markdown(p: pd.DataFrame) -> str:
    if p.empty:
        return ""
    out = ["## Paired differences (A − B, same image / condition / classifier; degraded conditions)\n",
           "| A | B | Dataset | Classifier | pairs | Δ top-1 pp [95% CI] | A better / B better |",
           "|---|---|---|---|---|---|---|"]
    for _, r in p.iterrows():
        out.append(f"| {r.method_a} | {r.method_b} | {r.dataset} | {r.classifier} | {r.n_pairs} | "
                   f"{r['diff'] * 100:+.1f} [{r.ci_lo * 100:+.1f}, {r.ci_hi * 100:+.1f}] | "
                   f"{r.a_wins} / {r.b_wins} |")
    return "\n".join(out) + "\n"


def _pct(m, lo=None, hi=None) -> str:
    if pd.isna(m):
        return "n/a"
    return f"{m * 100:.1f}" + ("" if lo is None or pd.isna(lo) else f" [{lo * 100:.1f}, {hi * 100:.1f}]")


def to_markdown(t: pd.DataFrame, artifact: str, notes: list[str]) -> str:
    out = [f"# {artifact}: our own photos vs ImageNet (synthetic degradations, frozen classifiers)\n"]
    out += [f"- {n}" for n in notes] + [""]
    for clf, g in t.groupby("classifier"):
        out += [f"## {clf}\n",
                "| Method | Dataset | photos (scenes) | clean top-1 % | degraded top-1 % [95% CI] | Δ vs none (pp) "
                "| rel. to clean % | top-1 on clean-correct % [95% CI] | lenient top-1 % |",
                "|---|---|---|---|---|---|---|---|---|"]
        for m in method_order(artifact, list(dict.fromkeys(g["method"]))):
            for _, r in g[g["method"] == m].sort_values("dataset").iterrows():
                out.append(f"| {m} | {r.dataset} | {int(r.n_images)} ({int(r.n_scenes)}) | {_pct(r.clean_top1)} | "
                           f"{_pct(r.top1, r.top1_ci_lo, r.top1_ci_hi)} | {r.delta_vs_none * 100:+.1f} | "
                           f"{_pct(r.get('top1_rel_clean'))} | "
                           f"{_pct(r.get('top1_on_clean_correct'), r.get('top1_on_clean_correct_ci_lo'), r.get('top1_on_clean_correct_ci_hi'))} | "
                           f"{_pct(r.top1_lenient)} |")
        out.append("")
    return "\n".join(out) + "\n"


def plot(df: pd.DataFrame, artifact: str, out_dir: Path, methods: list[str] | None = None) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    deg = df[df["condition_type"] != "clean"]
    for clf, g in deg.groupby("classifier"):
        ctypes = sorted(set(g["condition_type"]))
        fig, axes = plt.subplots(1, len(ctypes), figsize=(5 * len(ctypes), 3.6), squeeze=False)
        ms = methods or method_order(artifact, sorted(set(g["method"])))[:6]
        colors = {m: f"C{i}" for i, m in enumerate(ms)}
        for ax, ct in zip(axes[0], ctypes):
            gc = g[g["condition_type"] == ct]
            for (ds, m), gm in gc[gc["method"].isin(ms)].groupby(["dataset", "method"]):
                s = gm.groupby("severity_value")["correct_top1"].mean()
                ax.plot(s.index, s.values, marker="o", color=colors[m], ls="-" if ds == "imagenet_val30" else "--",
                        label=f"{m} ({'ImageNet' if ds == 'imagenet_val30' else 'own'})")
            ax.set_title(f"{ct} (synthetic) - {clf}")
            ax.set_xlabel({"eq5": "blur length L (px)", "eq6": "kappa (light gain)",
                           "imagenet_c": "ImageNet-C severity", "composite": "composite level"}.get(ct, "severity"))
            if ct == "eq6":
                ax.invert_xaxis()
            ax.set_ylim(0, 1)
            ax.set_ylabel("top-1 accuracy")
        axes[0][-1].legend(fontsize=6, loc="upper right")
        fig.suptitle("solid = ImageNet val30, dashed = our photos", fontsize=8)
        fig.tight_layout()
        p = out_dir / f"{artifact}_{clf}_own_vs_imagenet.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/own_vs_imagenet.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = resolve_path(args.out or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    n_boot, seed = cfg.get("n_boot", 2000), cfg.get("seed", 253)
    wrote = 0
    for artifact, srcs in cfg["artifacts"].items():
        parts, notes = [], []
        for ds, key in (("imagenet_val30", "imagenet"), ("own_photos", "own")):
            df, missing = load_dataset(srcs.get(key, []), ds)
            notes += [f"{ds}: not run ({p} missing)" for p in missing]
            if len(df):
                parts.append(df)
                notes.append(f"{ds}: {df['image_id'].nunique()} images, {df['scene_id'].nunique()} scenes "
                             f"({', '.join(srcs[key])})")
        if not parts:
            print(f"{artifact}: no results yet")
            continue
        df = pd.concat(parts, ignore_index=True)
        t = table(df, artifact, n_boot, seed)
        t.to_csv(out / f"{artifact}_own_vs_imagenet.csv", index=False)
        md = to_markdown(t, artifact, notes)
        comps = (cfg.get("comparisons") or {}).get(artifact) or []
        if comps:
            pt = paired_table(df, artifact, comps, n_boot, seed)
            pt.to_csv(out / f"{artifact}_paired_differences.csv", index=False)
            md += "\n" + paired_markdown(pt)
        (out / f"{artifact}_own_vs_imagenet.md").write_text(md, encoding="utf-8")
        plot(df, artifact, out)
        wrote += 1
        print(f"{artifact}: {len(t)} table rows -> {out}")
    return 0 if wrote else 1


if __name__ == "__main__":
    sys.exit(main())
