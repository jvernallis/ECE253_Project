"""Experiment 05: build report tables from per-image result CSVs.

Reads   <results>/<experiment>/<synthetic|real>/per_image.csv  (and the
        classifier-side baseline under <results>/classifier_finetune/<artifact>/...)
Writes  <out>/<artifact>_comparison.{csv,md}   required comparison table
        <out>/<artifact>_by_severity.csv       per-severity breakdown
For each method: top-1 / top-5 mean with scene-bootstrap 95% CI, change in
top-1 vs. no preprocessing (negative values are kept and shown), PSNR/SSIM.
Methods in the required table that have no results appear as "not run"
(never filled with placeholder numbers).
Usage: python experiments/05_make_report_tables.py [--results results] [--out reports/tables]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from src.common.metrics import bootstrap_ci

EXPERIMENTS = {"blur": "02_blur", "lowlight": "03_lowlight", "composite": "04_composite"}
REQUIRED_ROWS = {
    "blur": [("none", "No preprocessing"), ("unsharp", "Simple baseline: unsharp masking"),
             ("wiener_unmodified", "Conventional (Wiener), unmodified"),
             ("rl_unmodified", "Conventional (RL), unmodified"),
             ("wiener_adapted", "Conventional (Wiener), adapted"),
             ("rl_adapted", "Conventional (RL), adapted"),
             ("nafnet_released", "Learned (NAFNet), before fine-tuning"),
             ("nafnet_finetuned", "Learned (NAFNet), after fine-tuning"),
             ("classifier_finetune", "Classifier-side fine-tuning (not frozen)")],
    "lowlight": [("none", "No preprocessing"), ("histeq", "Simple baseline: histogram equalization"),
                 ("gamma", "Simple baseline: fixed gamma"),
                 ("msrcr_unmodified", "Conventional (MSRCR), unmodified"),
                 ("msrcr_adapted", "Conventional (MSRCR), adapted"),
                 ("zerodce_released", "Learned (Zero-DCE), before fine-tuning"),
                 ("zerodce_finetuned", "Learned (Zero-DCE), after fine-tuning"),
                 ("classifier_finetune", "Classifier-side fine-tuning (not frozen)")],
    "composite": [("none", "No preprocessing"),
                  ("conv_A_enhance_then_deblur", "Conventional, order A (enhance -> deblur)"),
                  ("conv_B_deblur_then_enhance", "Conventional, order B (deblur -> enhance)"),
                  ("conv_A_gated", "Conventional, order A, gated"),
                  ("conv_B_gated", "Conventional, order B, gated"),
                  ("learned_A_zerodce_then_nafnet", "Learned, order A"),
                  ("learned_B_nafnet_then_zerodce", "Learned, order B"),
                  ("classifier_finetune", "Classifier-side fine-tuning (not frozen)")],
}

# A required row may be filled by another method label: on our own photos the fine-tuned
# learned methods are 5-fold cross-validated (`*_finetuned_cv`, see docs/decisions.md).
ROW_ALIASES = {"nafnet_finetuned": ("nafnet_finetuned", "nafnet_finetuned_cv"),
               "zerodce_finetuned": ("zerodce_finetuned", "zerodce_finetuned_cv")}


def load_results(results: Path, artifact: str, suffix: str = "", include_ft: bool = True) -> pd.DataFrame:
    frames = []
    bases = [results / (EXPERIMENTS[artifact] + suffix)]
    if include_ft:
        bases.append(results / ("classifier_finetune" + suffix) / artifact)
    for sub in ("synthetic", "real"):
        for base in bases:
            f = base / sub / "per_image.csv"
            if f.exists():
                frames.append(pd.read_csv(f))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fmt(m: float, lo: float, hi: float, pct: bool = True) -> str:
    if pd.isna(m):
        return "n/a"
    k = 100 if pct else 1
    return f"{m * k:.1f} [{lo * k:.1f}, {hi * k:.1f}]" if pct else f"{m:.2f}"


def comparison_table(df: pd.DataFrame, artifact: str, n_boot: int = 2000, seed: int = 0,
                     excluded: tuple[str, ...] = ()) -> pd.DataFrame:
    """One row per (required method) x (source, classifier); degraded conditions only."""
    deg = df[df["condition_type"] != "clean"] if len(df) else df
    rows = []
    groups = sorted(deg.groupby(["source", "classifier"]).groups) if len(deg) else []
    base_cls = {c.split("_ft_")[0] for _, c in groups}
    for key, title in REQUIRED_ROWS[artifact]:
        if key in excluded:
            rows.append({"artifact": artifact, "row": title, "method": key, "source": "-",
                         "classifier": "-", "status": "excluded"})
            continue
        any_found = False
        for src, clf in groups:
            g = deg[(deg["source"] == src) & (deg["classifier"] == clf)
                    & deg["method"].isin(ROW_ALIASES.get(key, (key,)))]
            if key == "classifier_finetune" and "_ft_" not in clf:
                continue
            if key != "classifier_finetune" and "_ft_" in clf:
                continue
            if g.empty:
                continue
            any_found = True
            t1 = bootstrap_ci(g["correct_top1"], g["scene_id"], n_boot, 0.95, seed)
            t5 = bootstrap_ci(g["correct_top5"], g["scene_id"], n_boot, 0.95, seed)
            ref_clf = clf.split("_ft_")[0]
            none = deg[(deg["source"] == src) & (deg["classifier"] == ref_clf) & (deg["method"] == "none")]
            delta = t1[0] - none["correct_top1"].mean() if len(none) else float("nan")
            rows.append({"artifact": artifact, "row": title, "method": ",".join(sorted(set(g["method"]))),
                         "source": src, "classifier": clf,
                         "n_images": len(g), "n_scenes": g["scene_id"].nunique(),
                         "top1": t1[0], "top1_ci_lo": t1[1], "top1_ci_hi": t1[2],
                         "top5": t5[0], "top5_ci_lo": t5[1], "top5_ci_hi": t5[2],
                         "delta_top1_vs_none": delta, "prob_true": g["prob_true"].mean(),
                         "psnr": g["psnr"].mean() if "psnr" in g else float("nan"),
                         "ssim": g["ssim"].mean() if "ssim" in g else float("nan")})
        if not any_found:
            rows.append({"artifact": artifact, "row": title, "method": key, "source": "-",
                         "classifier": ",".join(sorted(base_cls)) or "-", "status": "not run"})
    out = pd.DataFrame(rows)
    if "status" not in out:
        out["status"] = "ok"
    out["status"] = out["status"].fillna("ok")
    return out


def to_markdown(t: pd.DataFrame) -> str:
    lines = ["| Method | Source | Classifier | n | Top-1 % [95% CI] | Top-5 % [95% CI] | Δ top-1 vs none (pp) | PSNR | SSIM |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        if r.get("status") in ("not run", "excluded"):
            st = r["status"]
            lines.append(f"| {r['row']} | – | {r['classifier']} | – | {st} | {st} | – | – | – |")
            continue
        d = r["delta_top1_vs_none"]
        ds = "n/a" if pd.isna(d) else f"{d * 100:+.1f}"
        lines.append(f"| {r['row']} | {r['source']} | {r['classifier']} | {int(r['n_images'])} | "
                     f"{_fmt(r['top1'], r['top1_ci_lo'], r['top1_ci_hi'])} | "
                     f"{_fmt(r['top5'], r['top5_ci_lo'], r['top5_ci_hi'])} | {ds} | "
                     f"{'n/a' if pd.isna(r['psnr']) else f'{r.psnr:.2f}'} | "
                     f"{'n/a' if pd.isna(r['ssim']) else f'{r.ssim:.3f}'} |")
    return "\n".join(lines) + "\n"


def by_severity(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    from src.common.metrics import summarize
    return summarize(df, ["source", "condition_type", "severity", "severity_value", "method", "classifier"],
                     metrics=("correct_top1", "correct_top5", "prob_true", "psnr", "ssim"),
                     n_boot=n_boot, seed=seed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="reports/tables")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=253)
    ap.add_argument("--suffix", default="", help="experiment dir suffix, e.g. _mpc1 for sample runs")
    ap.add_argument("--exclude-classifier-finetune", action="store_true",
                    help="leave the classifier-side baseline out (rows marked 'excluded')")
    args = ap.parse_args(argv)
    excl = ("classifier_finetune",) if args.exclude_classifier_finetune else ()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wrote = 0
    for artifact in EXPERIMENTS:
        df = load_results(results, artifact, args.suffix, not excl)
        t = comparison_table(df, artifact, args.n_boot, args.seed, excl)
        t.to_csv(out / f"{artifact}_comparison.csv", index=False)
        header = (f"# {artifact}: comparison (degraded conditions; synthetic and real rows are labeled "
                  f"by the Source column)\n\n"
                  f"Results dir suffix: `{args.suffix or '(none)'}`; "
                  f"{df['scene_id'].nunique() if len(df) else 0} test scenes. "
                  f"Frozen classifiers unless the row says otherwise.\n\n")
        (out / f"{artifact}_comparison.md").write_text(header + to_markdown(t), encoding="utf-8")
        if len(df):
            by_severity(df, args.n_boot, args.seed).to_csv(out / f"{artifact}_by_severity.csv", index=False)
        wrote += 1
        print(f"{artifact}: {len(df)} result rows -> {out}/{artifact}_comparison.md")
    return 0 if wrote else 1


if __name__ == "__main__":
    sys.exit(main())
