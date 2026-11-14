"""Experiment 04: images with both artifacts.

Compares cascade order A (enhance/denoise, then deblur; the proposal's
hypothesis) with order B (deblur, then enhance), with and without stage gating,
for conventional and learned branches. Synthetic: Eq. 5 then Eq. 6 on ImageNet;
real: data/raw/composite.
Usage: python experiments/04_composite.py --config configs/composite.yaml --mode all
"""
import sys

import _bootstrap  # noqa: F401

from src.common.experiment import main_for

if __name__ == "__main__":
    sys.exit(main_for("configs/composite.yaml", doc=__doc__))
