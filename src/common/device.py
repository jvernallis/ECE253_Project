"""Torch device selection: CUDA, then Apple MPS, then CPU."""
from __future__ import annotations

import torch


def get_device(preference: str = "auto") -> torch.device:
    """`preference` is 'auto', 'cpu', 'cuda' or 'mps'."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
