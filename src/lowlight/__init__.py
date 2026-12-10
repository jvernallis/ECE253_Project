"""Member B (Jesse): low-light enhancement.

  baselines.py        simple baselines: histogram equalization, fixed gamma
  retinex.py          multi-scale Retinex with color restoration (MSRCR, Eq. 3)
  auto_exposure.py    our modification: gain chosen so the median luma hits a target
  denoise.py          BM3D (default) / non-local means; sigma-adaptive strength
  pipeline.py         conventional pipeline: denoise -> MSRCR (order and mapping configurable)
  zerodce_wrapper.py  Zero-DCE inference (released weights or our fine-tuned ones)
  finetune_zerodce.py Zero-DCE fine-tuning with its non-reference losses
"""
