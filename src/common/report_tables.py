"""Rows of the required comparison table per artifact, shared by
experiments/05_make_report_tables.py and experiments/07_own_vs_imagenet.py."""
from __future__ import annotations

# artifact -> results folder of its experiment (under results/, plus an optional suffix)
EXPERIMENTS = {"blur": "02_blur", "lowlight": "03_lowlight", "composite": "04_composite"}

# artifact -> [(method label, row title)], in table order
REQUIRED_ROWS = {
    "blur": [("none", "No preprocessing"), ("unsharp", "Simple baseline: unsharp masking"),
             ("wiener_unmodified", "Conventional (Wiener), unmodified"),
             ("rl_unmodified", "Conventional (RL), unmodified"),
             ("wiener_adapted", "Conventional (Wiener), adapted"),
             ("rl_adapted", "Conventional (RL), adapted"),
             ("nafnet_released", "Learned (NAFNet), before fine-tuning"),
             ("nafnet_finetuned", "Learned (NAFNet), after fine-tuning"),
             ("classifier_finetune", "Classifier-side fine-tuning (not frozen)")],
    "lowlight": [("none", "No preprocessing"), ("histeq", "Simple baseline: histogram equalization"),
                 ("gamma", "Simple baseline: fixed gamma"),
                 ("msrcr_unmodified", "Conventional (MSRCR), unmodified"),
                 ("msrcr_adapted", "Conventional (MSRCR), adapted"),
                 ("zerodce_released", "Learned (Zero-DCE), before fine-tuning"),
                 ("zerodce_finetuned", "Learned (Zero-DCE), after fine-tuning"),
                 ("classifier_finetune", "Classifier-side fine-tuning (not frozen)")],
    "composite": [("none", "No preprocessing"),
                  ("conv_A_enhance_then_deblur", "Conventional, order A (enhance -> deblur)"),
                  ("conv_B_deblur_then_enhance", "Conventional, order B (deblur -> enhance)"),
                  ("conv_A_gated", "Conventional, order A, gated"),
                  ("conv_B_gated", "Conventional, order B, gated"),
                  ("learned_A_zerodce_then_nafnet", "Learned, order A"),
                  ("learned_B_nafnet_then_zerodce", "Learned, order B"),
                  ("classifier_finetune", "Classifier-side fine-tuning (not frozen)")],
}

# A required row may be filled by another method label: on our own photos the fine-tuned
# learned methods are 5-fold cross-validated (`*_finetuned_cv`, see docs/decisions.md).
ROW_ALIASES = {"nafnet_finetuned": ("nafnet_finetuned", "nafnet_finetuned_cv"),
               "zerodce_finetuned": ("zerodce_finetuned", "zerodce_finetuned_cv")}


def method_order(artifact: str, methods: list[str]) -> list[str]:
    """Sort method labels in required-table order; other methods (ablations) follow by name."""
    req = [k for k, _ in REQUIRED_ROWS.get(artifact, [])]
    alias = {a: k for k, al in ROW_ALIASES.items() for a in al}
    rank = {m: (req.index(alias.get(m, m)) if alias.get(m, m) in req else len(req), m) for m in methods}
    return sorted(methods, key=lambda m: rank[m])
