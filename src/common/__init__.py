"""Shared code used by both members and every experiment.

Infrastructure:
  config.py         YAML configs with `include`, repo-relative paths, config hash
  io.py             image loading (EXIF orientation, RGB float in [0, 1]), resizing, luma
  seeding.py        global seeding and per-image deterministic RNGs
  logging_utils.py  logger setup
  runmeta.py        package versions / git commit / config written next to each results CSV
  device.py         torch device choice (CUDA, then Apple MPS, then CPU)

Data:
  classes.py        class lists (configs/classes.yaml, configs/own_classes.yaml)
  imagenet_subset.py  build and list the 30-class ImageNet validation subset
  own_photos.py     import our photos from the spreadsheet, scenes, cross-validation folds
  splits.py         scene-level adapt / val / test splits
  rawdata.py, registration.py  real degraded captures (original plan, not collected)

Evaluation:
  methods.py        config entry -> restoration function (the method registry)
  experiment/       runner shared by experiments 01-04 (see its __init__)
  metrics.py        top-1/top-5, PSNR/SSIM, scene-bootstrap CIs, paired differences
  report_tables.py  rows of the required comparison tables (experiments 05 and 07)
  figures.py        example figures (experiment 06)
"""
