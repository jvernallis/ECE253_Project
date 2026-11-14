"""Experiment 01: unprocessed accuracy vs severity for both frozen classifiers.

Conditions (configs/baseline.yaml): clean, ImageNet-C motion blur (5 levels),
Eq. 5 linear blur over an L grid, Eq. 6 low light (5 levels). Method: none.
Usage: python experiments/01_baseline_synthetic.py --config configs/baseline.yaml
"""
import sys

import _bootstrap  # noqa: F401

from src.common.experiment import main_for

if __name__ == "__main__":
    sys.exit(main_for("configs/baseline.yaml", doc=__doc__))
