"""Qualitative figures for experiments 02-04: clean reference, degraded input, the
output of each method, and the frozen classifiers' predictions (green = correct,
red = wrong; number = probability of the true class). Examples are chosen from
per_image.csv in three groups comparing --method with no preprocessing: fixed,
broke and unrecovered (negative results are shown, Hard rule 4). Also writes one
severity strip per degradation type.

Restored images are regenerated (seeded, chosen_params.json); captions use the CSV
values and figures.json reports how many regenerated predictions disagree with it.

Usage:
  python experiments/06_make_figures.py --config configs/lowlight.yaml \
      --results results/03_lowlight_mpc1/synthetic --out reports/figures/03_lowlight
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from src.common.config import load_config, resolve_path
from src.common.figures import make_figures
from src.common.seeding import seed_everything


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", required=True, help="dir with per_image.csv (and chosen_params.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default=None, help="method compared with none (default: best on test)")
    ap.add_argument("--methods", nargs="*", default=None, help="methods to show (default: all active)")
    ap.add_argument("--classifier", default="resnet50")
    ap.add_argument("-k", type=int, default=2, help="examples per group")
    ap.add_argument("--max-per-class", type=int, default=None, help="must match the run that made --results")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.max_per_class:
        cfg["data"]["max_per_class"] = args.max_per_class
    seed_everything(cfg["seed"])
    rep = make_figures(cfg, resolve_path(args.results), resolve_path(args.out), args.method,
                       args.classifier, args.k, args.methods)
    print(f"{len(rep['figures'])} figures -> {args.out}; compared {rep['method_compared']} with none; "
          f"prediction mismatches vs CSV: {rep['prediction_mismatches_vs_csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
