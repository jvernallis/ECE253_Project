"""Experiment 02 (member A): motion-blur restoration before classification.

Rows: none, unsharp masking, Wiener/RL with fixed parameters (unmodified),
Wiener/RL with entropy-chosen parameters (ours), PSNR-chosen variant
(synthetic/aligned only), oracle-PSF and crop ablations, NAFNet released /
fine-tuned. Parameters marked under `tune:` are chosen on validation only.
Usage:
  python experiments/02_blur_methods.py --config configs/blur.yaml --mode tune
  python experiments/02_blur_methods.py --config configs/blur.yaml --mode eval
  python experiments/02_blur_methods.py --config configs/blur.yaml --source raw --mode all
"""
import sys

import _bootstrap  # noqa: F401

from src.common.experiment import main_for

if __name__ == "__main__":
    sys.exit(main_for("configs/blur.yaml", doc=__doc__))
