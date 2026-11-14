"""Experiment 03 (member B): low-light enhancement before classification.

Rows: none, histogram equalization, fixed gamma, MSRCR unmodified (fixed
mapping, no denoising), MSRCR adapted (sigma-adaptive BM3D before Retinex +
median-luma auto exposure), order / denoising ablations, Zero-DCE released /
fine-tuned. Parameters under `tune:` are chosen on validation only.
Usage:
  python experiments/03_lowlight_methods.py --config configs/lowlight.yaml --mode all
"""
import sys

import _bootstrap  # noqa: F401

from src.common.experiment import main_for

if __name__ == "__main__":
    sys.exit(main_for("configs/lowlight.yaml", doc=__doc__))
