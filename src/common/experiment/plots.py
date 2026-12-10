"""Accuracy-vs-severity plots written next to every summary.csv."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# x-axis label per degradation type (also used by experiments/07_own_vs_imagenet.py)
SEVERITY_AXIS_LABELS = {"eq5": "blur length L (px)", "eq6": "kappa (light gain)",
                        "imagenet_c": "ImageNet-C severity", "real": "capture level",
                        "composite": "composite level"}


def plot_accuracy_vs_severity(summ: pd.DataFrame, out_dir: Path) -> list[Path]:
    """One PNG per (source, degradation type, classifier): top-1 with CI band per method."""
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
        ax.set_xlabel(SEVERITY_AXIS_LABELS.get(ctype, "severity"))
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
