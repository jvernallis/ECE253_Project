"""Shared fixtures. Tests marked `weights` are skipped when the weights are missing."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from skimage import data

from src.common.io import to_float

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "experiments", ROOT / "tests"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))


def load_script(rel_path: str):
    """Import an experiment script (e.g. 'experiments/01_baseline_synthetic.py') as a module."""
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _weights_available(model: str) -> bool:
    if model == "nafnet":
        from src.blur.nafnet_wrapper import nafnet_weights_available
        return nafnet_weights_available()
    if model == "zerodce":
        from src.lowlight.zerodce_wrapper import zerodce_weights_available
        return zerodce_weights_available()
    from src.classify.models import weights_available
    return weights_available(model)


def pytest_collection_modifyitems(config, items):
    """`@pytest.mark.weights(model=...)` tests are skipped when weights are missing
    (default model: resnet50)."""
    for item in items:
        marker = item.get_closest_marker("weights")
        if marker is not None:
            model = marker.kwargs.get("model", "resnet50")
            if not _weights_available(model):
                item.add_marker(pytest.mark.skip(reason=f"{model} weights not downloaded"))


@pytest.fixture(scope="session")
def sharp_rgb() -> np.ndarray:
    """skimage 'coffee' as float RGB in [0, 1] (400x600)."""
    return to_float(data.coffee())


@pytest.fixture(scope="session")
def cat_rgb() -> np.ndarray:
    return to_float(data.chelsea())


@pytest.fixture(scope="session")
def gray_textured() -> np.ndarray:
    """Edge-rich grayscale image (camera, 512x512) in [0, 1]."""
    return to_float(data.camera())
