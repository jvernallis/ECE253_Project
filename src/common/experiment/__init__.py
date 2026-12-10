"""Shared experiment runner used by experiments/01-04.

Flow:  items (ImageNet subset or our photos)  ->  conditions (synthetic degradations,
or real captures)  ->  methods (restoration)  ->  every classifier  ->  one CSV row per
(image, condition, method, classifier).

Modules:
  items       which images to run (`Item`, `load_items`, sample / shard helpers)
  conditions  degraded versions of each image (`Condition`, `synthetic_conditions`)
  runner      `run_rows`, `tune` (validation only), `evaluate`, shard merging
  plots       accuracy-vs-severity plots
  cli         `main_for`, the command line of experiments 01-04

Data sources (data.source):
  imagenet : ImageNet val30 subset, synthetic degradations; dataset=imagenet_val30
  own      : our own photos as clean inputs with the same synthetic degradations;
             dataset=own_photos. Test-only: parameters come from `chosen_params_from`
             (ImageNet validation). Each row carries the photo's CV fold.
  raw      : real degraded captures in data/raw/<artifact>/ (original plan, unused)
Rows from synthetic degradations (ImageNet or our photos) have source="synthetic";
real captures have source="real".
"""
from .cli import main_for
from .conditions import Condition, quality, real_condition, resolve_conditions, synthetic_conditions
from .items import Item, load_items, output_subdir, shard_items, thin_scenes
from .plots import SEVERITY_AXIS_LABELS, plot_accuracy_vs_severity
from .runner import (active_methods, apply_params, chosen_from_files, evaluate,
                     finalize_eval, load_chosen, merge_shards, run_rows, selection_classifier_name,
                     shard_csv, tune)

__all__ = [
    "Item", "load_items", "output_subdir", "shard_items", "thin_scenes",
    "Condition", "quality", "real_condition", "resolve_conditions", "synthetic_conditions",
    "active_methods", "apply_params", "chosen_from_files", "evaluate", "finalize_eval",
    "load_chosen", "merge_shards", "run_rows", "selection_classifier_name", "shard_csv", "tune",
    "SEVERITY_AXIS_LABELS", "plot_accuracy_vs_severity", "main_for",
]
